#!/usr/bin/env python3
import argparse
import json
import os
import numpy as np
import mlx.core as mx
import mlx_lm
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask, create_ssm_mask, scaled_dot_product_attention
from eval_runner import patch_mlx_lfm2_moe
from eval_datasets import build_split


def forward_collect(model, token_ids_list, pos_slices):
    n_layers = len(model.layers)
    hidden_sum = [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)]
    op_sum = [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)]
    op_in_sum = [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)]
    ff_sum = [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)]
    router_prob_sum = {}
    router_freq_sum = {}
    expert_out_sum = {}
    expert_act_sum = {}
    for l in range(n_layers):
        if l >= 2:
            router_prob_sum[l] = np.zeros(32, dtype=np.float64)
            router_freq_sum[l] = np.zeros(32, dtype=np.float64)
            expert_out_sum[l] = np.zeros((32, 2048), dtype=np.float64)
            expert_act_sum[l] = np.zeros((32, 1792), dtype=np.float64)
    total_toks = 0
    for ids, (p0, p1) in zip(token_ids_list, pos_slices):
        if p1 <= p0:
            continue
        x = mx.array([ids])
        h = model.model.embed_tokens(x)
        attn_mask = create_attention_mask(h, None)
        conv_mask = create_ssm_mask(h, None)
        cnt = p1 - p0
        total_toks += cnt
        for l, layer in enumerate(model.layers):
            mask = attn_mask if layer.is_attention_layer else conv_mask
            x_op = layer.operator_norm(h)
            if layer.is_attention_layer:
                at = layer.self_attn
                B, L, D = x_op.shape
                q, k_t, v = at.q_proj(x_op), at.k_proj(x_op), at.v_proj(x_op)
                q = at.q_layernorm(q.reshape(B, L, at.n_heads, -1)).transpose(0, 2, 1, 3)
                k_t = at.k_layernorm(k_t.reshape(B, L, at.n_kv_heads, -1)).transpose(0, 2, 1, 3)
                v = v.reshape(B, L, at.n_kv_heads, -1).transpose(0, 2, 1, 3)
                q = at.rope(q)
                k_t = at.rope(k_t)
                o_in = scaled_dot_product_attention(q, k_t, v, cache=None, mask=mask, scale=at.scale)
                o_in = o_in.transpose(0, 2, 1, 3).reshape(B, L, -1)
                r = at.out_proj(o_in)
            else:
                cv = layer.conv
                BCx = cv.in_proj(x_op)
                B_g, C_g, x_g = mx.split(BCx, 3, axis=-1)
                Bx = B_g * x_g
                if mask is not None:
                    Bx = mx.where(mask[..., None], Bx, 0)
                pad = mx.zeros((Bx.shape[0], cv.L_cache - 1, cv.args.hidden_size), dtype=Bx.dtype)
                Bx_pad = mx.concatenate([pad, Bx], axis=1)
                c_out = cv.conv(Bx_pad)
                o_in = C_g * c_out
                r = cv.out_proj(o_in)
            h_mid = h + r
            ff_in = layer.ffn_norm(h_mid)
            if l < 2:
                f = layer.feed_forward(ff_in)
            else:
                blk = layer.feed_forward
                logits = blk.gate(ff_in).astype(mx.float32)
                probs = mx.sigmoid(logits)
                scores_r = probs + blk.expert_bias if blk.use_expert_bias else probs
                k = blk.top_k
                inds = mx.argpartition(scores_r, kth=-k, axis=-1)[..., -k:]
                scores = mx.take_along_axis(probs, inds, axis=-1)
                if blk.norm_topk_prob:
                    scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-6)
                scores_cast = scores.astype(ff_in.dtype)
                sm = blk.switch_mlp
                x_exp = mx.expand_dims(ff_in, (-2, -3))
                g_out = sm.gate_proj(x_exp, inds, sorted_indices=False)
                u_out = sm.up_proj(x_exp, inds, sorted_indices=False)
                act_exp = swiglu(g_out, u_out)
                y_exp = sm.down_proj(act_exp, inds, sorted_indices=False).squeeze(-2)
                act_sq = act_exp.squeeze(-2)
                f = (y_exp * scores_cast[..., None]).sum(axis=-2)
                p_slice = np.array(probs[0, p0:p1].astype(mx.float32))
                i_slice = np.array(inds[0, p0:p1])
                s_slice = np.array(scores[0, p0:p1].astype(mx.float32))
                y_slice = np.array(y_exp[0, p0:p1].astype(mx.float32))
                a_slice = np.array(act_sq[0, p0:p1].astype(mx.float32))
                router_prob_sum[l] += p_slice.sum(axis=0)
                for e_idx in range(32):
                    m_e = (i_slice == e_idx)
                    if m_e.any():
                        router_freq_sum[l][e_idx] += m_e.sum()
                        w_e = np.where(m_e, s_slice, 0.0)[..., None]
                        expert_out_sum[l][e_idx] += (y_slice * w_e).sum(axis=(0, 1))
                        expert_act_sum[l][e_idx] += (a_slice * w_e).sum(axis=(0, 1))
            h = h_mid + f
            mx.eval(h, r, o_in, f)
            hidden_sum[l] += np.array(h[0, p0:p1].astype(mx.float32)).sum(axis=0)
            op_sum[l] += np.array(r[0, p0:p1].astype(mx.float32)).sum(axis=0)
            op_in_sum[l] += np.array(o_in[0, p0:p1].astype(mx.float32)).sum(axis=0)
            ff_sum[l] += np.array(f[0, p0:p1].astype(mx.float32)).sum(axis=0)
    return {
        "n_toks": total_toks,
        "hidden_mean": np.stack([v / max(total_toks, 1) for v in hidden_sum]),
        "op_mean": np.stack([v / max(total_toks, 1) for v in op_sum]),
        "op_in_mean": np.stack([v / max(total_toks, 1) for v in op_in_sum]),
        "ff_mean": np.stack([v / max(total_toks, 1) for v in ff_sum]),
        "router_prob": {l: router_prob_sum[l] / max(total_toks, 1) for l in router_prob_sum},
        "router_freq": {l: router_freq_sum[l] / max(total_toks, 1) for l in router_freq_sum},
        "expert_out": {l: expert_out_sum[l] / max(total_toks, 1) for l in expert_out_sum},
        "expert_act": {l: expert_act_sum[l] / max(total_toks, 1) for l in expert_act_sum},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev-results", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args()
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(args.model)
    dev_items = {it["id"]: it for it in build_split("dev")}
    dev_res = json.load(open(args.dev_results))["records"]
    over_ids, over_slices = [], []
    close_ids, close_slices = [], []
    early_ids, early_slices = [], []
    end_think_id = tok.encode("</think>", add_special_tokens=False)[0]
    for rec in dev_res:
        it = dev_items[rec["id"]]
        p_txt = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        p_toks = tok.encode(p_txt, add_special_tokens=False)
        r_toks = tok.encode(rec["response"], add_special_tokens=False)
        if not rec["closed_think"] and rec["hit_max_tokens"]:
            full = p_toks + r_toks[:800]
            start = len(p_toks) + min(420, max(0, len(r_toks) - 200))
            end = len(full)
            if end - start >= 32:
                over_ids.append(full)
                over_slices.append((start, end))
        elif rec["correct"] and rec["closed_think"] and end_think_id in r_toks:
            idx = r_toks.index(end_think_id)
            if idx >= 24:
                full = p_toks + r_toks[: idx + 1]
                close_ids.append(full)
                close_slices.append((len(p_toks) + max(0, idx - 24), len(p_toks) + idx + 1))
                early_end = min(idx, 96)
                if early_end >= 24:
                    early_ids.append(p_toks + r_toks[:early_end])
                    early_slices.append((len(p_toks) + 8, len(p_toks) + early_end))
    over_ids, over_slices = over_ids[:20], over_slices[:20]
    close_ids, close_slices = close_ids[:28], close_slices[:28]
    early_ids, early_slices = early_ids[:24], early_slices[:24]
    st_over = forward_collect(model, over_ids, over_slices)
    st_close = forward_collect(model, close_ids, close_slices)
    st_early = forward_collect(model, early_ids, early_slices)
    diff = st_over["hidden_mean"] - st_close["hidden_mean"]
    norms = np.linalg.norm(diff, axis=1)
    u = diff / (norms[:, None] + 1e-8)
    embed = np.array(model.model.embed_tokens.weight.astype(mx.float32))
    think_id = tok.encode("<think>", add_special_tokens=False)[0]
    v_think_delta = embed[think_id] - embed[end_think_id]
    v_think_delta = v_think_delta / (np.linalg.norm(v_think_delta) + 1e-8)
    layer_stats = []
    moe_expert_deltas = []
    op_act_diff = (st_over["op_in_mean"] - st_close["op_in_mean"]).astype(np.float32)
    moe_act_diff = np.zeros((24, 32, 1792), dtype=np.float32)
    for l in range(len(model.layers)):
        op_delta = float(np.dot(st_over["op_mean"][l] - st_close["op_mean"][l], u[l]))
        ff_delta = float(np.dot(st_over["ff_mean"][l] - st_close["ff_mean"][l], u[l]))
        op_early = float(np.dot(st_early["op_mean"][l] - st_close["op_mean"][l], u[l]))
        ff_early = float(np.dot(st_early["ff_mean"][l] - st_close["ff_mean"][l], u[l]))
        sim_think = float(np.dot(u[l], v_think_delta))
        ltype = "attn" if model.layers[l].is_attention_layer else "conv"
        layer_stats.append({
            "layer": l,
            "type": ltype,
            "sep_norm": round(float(norms[l]), 4),
            "op_delta": round(op_delta, 4),
            "ff_delta": round(ff_delta, 4),
            "op_early": round(op_early, 4),
            "ff_early": round(ff_early, 4),
            "sim_think_minus_close": round(sim_think, 4),
        })
        if l >= 2:
            df = st_over["router_freq"][l] - st_close["router_freq"][l]
            dp = st_over["router_prob"][l] - st_close["router_prob"][l]
            df_early = st_over["router_freq"][l] - st_early["router_freq"][l]
            ew = np.dot(st_over["expert_out"][l] - st_close["expert_out"][l], u[l])
            moe_act_diff[l] = (st_over["expert_act"][l] - st_close["expert_act"][l]).astype(np.float32)
            for e in range(32):
                moe_expert_deltas.append({
                    "layer": l,
                    "expert": e,
                    "delta_freq": round(float(df[e]), 4),
                    "delta_freq_vs_early": round(float(df_early[e]), 4),
                    "delta_prob": round(float(dp[e]), 4),
                    "over_freq": round(float(st_over["router_freq"][l][e]), 4),
                    "close_freq": round(float(st_close["router_freq"][l][e]), 4),
                    "write_u": round(float(ew[e]), 4),
                })
    moe_by_write = sorted(moe_expert_deltas, key=lambda x: -x["write_u"])
    moe_by_freq = sorted(moe_expert_deltas, key=lambda x: -x["delta_freq"])
    moe_close_experts = sorted(moe_expert_deltas, key=lambda x: x["delta_freq"])
    report = {
        "counts": {
            "over_seqs": len(over_ids),
            "over_toks": st_over["n_toks"],
            "close_seqs": len(close_ids),
            "close_toks": st_close["n_toks"],
            "early_seqs": len(early_ids),
            "early_toks": st_early["n_toks"],
        },
        "layers": layer_stats,
        "top_over_write_experts": moe_by_write[:24],
        "top_over_freq_experts": moe_by_freq[:24],
        "top_close_freq_experts": moe_close_experts[:24],
        "all_moe_deltas": moe_expert_deltas,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    np.savez(
        args.out_npz,
        u=u.astype(np.float32),
        diff=diff.astype(np.float32),
        norms=norms.astype(np.float32),
        v_think_delta=v_think_delta.astype(np.float32),
        op_act_diff=op_act_diff,
        moe_act_diff=moe_act_diff,
        over_mean=st_over["hidden_mean"].astype(np.float32),
        close_mean=st_close["hidden_mean"].astype(np.float32),
        early_mean=st_early["hidden_mean"].astype(np.float32),
    )
    print(json.dumps({
        "counts": report["counts"],
        "layers": layer_stats,
        "top10_write_experts": moe_by_write[:10],
        "top10_over_freq": moe_by_freq[:10],
        "top10_close_freq": moe_close_experts[:10],
    }, indent=2))


if __name__ == "__main__":
    main()
