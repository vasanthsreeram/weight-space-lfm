#!/usr/bin/env python3
import argparse
import json
import os
import numpy as np
import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask, create_ssm_mask, scaled_dot_product_attention
from eval_runner import patch_mlx_lfm2_moe
from eval_datasets import build_split


def collect_deep(model, seqs, pos_lists):
    n_layers = len(model.layers)
    h_sum = [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)]
    op_in_sum = [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)]
    attn_head_out = {}
    router_freq = {}
    router_prob = {}
    for l, layer in enumerate(model.layers):
        if layer.is_attention_layer:
            attn_head_out[l] = np.zeros((32, 2048), dtype=np.float64)
        if l >= 2:
            router_freq[l] = np.zeros(32, dtype=np.float64)
            router_prob[l] = np.zeros(32, dtype=np.float64)
    total = 0
    for ids, plist in zip(seqs, pos_lists):
        if not plist:
            continue
        pidx = np.array(plist, dtype=np.int32)
        total += len(pidx)
        x = mx.array([ids])
        h = model.model.embed_tokens(x)
        attn_mask = create_attention_mask(h, None)
        conv_mask = create_ssm_mask(h, None)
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
                o_h = scaled_dot_product_attention(q, k_t, v, cache=None, mask=mask, scale=at.scale)
                o_in = o_h.transpose(0, 2, 1, 3).reshape(B, L, -1)
                r = at.out_proj(o_in)
                o_sub = np.array(o_in[0].astype(mx.float32))[pidx]
                w_o = np.array(at.out_proj.weight.astype(mx.float32))
                for hd in range(32):
                    sl = o_sub[:, hd * 64 : (hd + 1) * 64]
                    attn_head_out[l][hd] += (sl @ w_o[:, hd * 64 : (hd + 1) * 64].T).sum(axis=0)
            else:
                cv = layer.conv
                BCx = cv.in_proj(x_op)
                B_g, C_g, x_g = mx.split(BCx, 3, axis=-1)
                Bx = B_g * x_g
                if mask is not None:
                    Bx = mx.where(mask[..., None], Bx, 0)
                pad = mx.zeros((Bx.shape[0], cv.L_cache - 1, cv.args.hidden_size), dtype=Bx.dtype)
                c_out = cv.conv(mx.concatenate([pad, Bx], axis=1))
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
                y_exp = blk.switch_mlp(ff_in, inds)
                f = (y_exp * scores.astype(ff_in.dtype)[..., None]).sum(axis=-2)
                p_arr = np.array(probs[0].astype(mx.float32))[pidx]
                i_arr = np.array(inds[0])[pidx]
                router_prob[l] += p_arr.sum(axis=0)
                for e_idx in range(32):
                    router_freq[l][e_idx] += (i_arr == e_idx).sum()
            h = h_mid + f
            mx.eval(h, o_in)
            h_sum[l] += np.array(h[0].astype(mx.float32))[pidx].sum(axis=0)
            op_in_sum[l] += np.array(o_in[0].astype(mx.float32))[pidx].sum(axis=0)
    n = max(total, 1)
    return {
        "n": total,
        "h_mean": np.stack([v / n for v in h_sum]),
        "op_in_mean": np.stack([v / n for v in op_in_sum]),
        "attn_head_out": {l: v / n for l, v in attn_head_out.items()},
        "router_freq": {l: v / n for l, v in router_freq.items()},
        "router_prob": {l: v / n for l, v in router_prob.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev-results", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(args.model)
    dev_items = {it["id"]: it for it in build_split("dev")}
    dev_res = json.load(open(args.dev_results))["records"]
    end_think_id = tok.encode("</think>", add_special_tokens=False)[0]
    verb_seqs, verb_pos = [], []
    conc_seqs, conc_pos = [], []
    for rec in dev_res:
        it = dev_items[rec["id"]]
        p_txt = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        p_toks = tok.encode(p_txt, add_special_tokens=False)
        r_toks = tok.encode(rec["response"], add_special_tokens=False)
        if (not rec["closed_think"] or rec["output_tokens"] >= 700) and len(r_toks) > 200:
            full = p_toks + r_toks[:800]
            pts = list(range(len(p_toks) + 120, len(full), 8))
            verb_seqs.append(full)
            verb_pos.append(pts)
        elif rec["correct"] and rec["closed_think"] and end_think_id in r_toks:
            idx = r_toks.index(end_think_id)
            if 24 <= idx <= 360:
                full = p_toks + r_toks[: max(16, idx - 6)]
                pts = list(range(len(p_toks) + 8, len(full), 3))
                if pts:
                    conc_seqs.append(full)
                    conc_pos.append(pts)
    st_v = collect_deep(model, verb_seqs[:24], verb_pos[:24])
    st_c = collect_deep(model, conc_seqs[:28], conc_pos[:28])
    diff = st_v["h_mean"] - st_c["h_mean"]
    u_verb = diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-8)
    head_scores = []
    for l in sorted(st_v["attn_head_out"].keys()):
        for hd in range(32):
            dv = st_v["attn_head_out"][l][hd] - st_c["attn_head_out"][l][hd]
            w_u = float(np.dot(dv, u_verb[l]))
            n_v = float(np.linalg.norm(st_v["attn_head_out"][l][hd]))
            n_c = float(np.linalg.norm(st_c["attn_head_out"][l][hd]))
            head_scores.append({"layer": l, "head": hd, "write_u": round(w_u, 4), "norm_v": round(n_v, 4), "norm_c": round(n_c, 4)})
    head_scores.sort(key=lambda x: -x["write_u"])
    router_deltas = []
    for l in sorted(st_v["router_freq"].keys()):
        df = st_v["router_freq"][l] - st_c["router_freq"][l]
        dp = st_v["router_prob"][l] - st_c["router_prob"][l]
        for e in range(32):
            router_deltas.append({"layer": l, "expert": e, "df": round(float(df[e]), 4), "dp": round(float(dp[e]), 4), "fv": round(float(st_v["router_freq"][l][e]), 4), "fc": round(float(st_c["router_freq"][l][e]), 4)})
    top_verb_exp = sorted(router_deltas, key=lambda x: -x["df"])[:20]
    top_conc_exp = sorted(router_deltas, key=lambda x: x["df"])[:20]
    E = np.array(model.model.embed_tokens.weight.astype(mx.float32))
    lens = {}
    for l in [14, 18, 20, 21, 22, 23]:
        sims = E @ u_verb[l]
        lens[str(l)] = {
            "sep": round(float(np.linalg.norm(diff[l])), 4),
            "sup": [(tok.decode([int(i)]), round(float(sims[i]), 3)) for i in np.argsort(sims)[-6:][::-1]],
            "bst": [(tok.decode([int(i)]), round(float(sims[i]), 3)) for i in np.argsort(sims)[:6]],
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez(
        args.out_npz,
        u_verb=u_verb.astype(np.float32),
        h_verb=st_v["h_mean"].astype(np.float32),
        h_conc=st_c["h_mean"].astype(np.float32),
        op_in_verb=st_v["op_in_mean"].astype(np.float32),
        op_in_conc=st_c["op_in_mean"].astype(np.float32),
    )
    rep = {
        "n_verb_toks": st_v["n"],
        "n_conc_toks": st_c["n"],
        "logit_lens": lens,
        "top15_heads": head_scores[:15],
        "top15_verb_experts": top_verb_exp[:15],
        "top15_conc_experts": top_conc_exp[:15],
        "all_router_deltas": router_deltas,
    }
    with open(args.out_json, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({
        "n_verb": st_v["n"],
        "n_conc": st_c["n"],
        "logit_lens": lens,
        "top10_heads": head_scores[:10],
        "top10_verb_experts": top_verb_exp[:10],
        "top10_conc_experts": top_conc_exp[:10],
    }, indent=2))


if __name__ == "__main__":
    main()
