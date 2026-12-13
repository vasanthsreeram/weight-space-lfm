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


DOUBT_WORDS = {
    "wait", "but", "however", "actually", "alternatively", "maybe",
    "perhaps", "possibly", "recompute", "recheck", "careful", "double",
    "instead", "might", "unsure", "check", "verify", "another",
}


def collect_positions(model, seqs, pos_lists):
    n_layers = len(model.layers)
    h_sum = [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)]
    op_in_sum = [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)]
    op_in_sq = [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)]
    moe_act_sum = {l: np.zeros((32, 1792), dtype=np.float64) for l in range(2, n_layers)}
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
                scores_cast = scores.astype(ff_in.dtype)
                sm = blk.switch_mlp
                x_exp = mx.expand_dims(ff_in, (-2, -3))
                act_exp = swiglu(sm.gate_proj(x_exp, inds, sorted_indices=False), sm.up_proj(x_exp, inds, sorted_indices=False))
                y_exp = sm.down_proj(act_exp, inds, sorted_indices=False).squeeze(-2)
                f = (y_exp * scores_cast[..., None]).sum(axis=-2)
                if l >= 18:
                    i_arr = np.array(inds[0])[pidx]
                    s_arr = np.array(scores[0].astype(mx.float32))[pidx]
                    a_arr = np.array(act_exp.squeeze(-2)[0].astype(mx.float32))[pidx]
                    for e_idx in range(32):
                        m_e = (i_arr == e_idx)
                        if m_e.any():
                            w_e = np.where(m_e, s_arr, 0.0)[..., None]
                            moe_act_sum[l][e_idx] += (a_arr * w_e).sum(axis=(0, 1))
            h = h_mid + f
            mx.eval(h, o_in)
            h_arr = np.array(h[0].astype(mx.float32))[pidx]
            oi_arr = np.array(o_in[0].astype(mx.float32))[pidx]
            h_sum[l] += h_arr.sum(axis=0)
            op_in_sum[l] += oi_arr.sum(axis=0)
            op_in_sq[l] += (oi_arr * oi_arr).sum(axis=0)
    n = max(total, 1)
    return {
        "n": total,
        "h_mean": np.stack([v / n for v in h_sum]),
        "op_in_mean": np.stack([v / n for v in op_in_sum]),
        "op_in_std": np.stack([np.sqrt(np.maximum(sq / n - (m / n) ** 2, 1e-8)) for m, sq in zip(op_in_sum, op_in_sq)]),
        "moe_act_mean": np.stack([moe_act_sum[l] / n if l >= 2 else np.zeros((32, 1792)) for l in range(n_layers)]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev-results", required=True)
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args()
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(args.model)
    dev_items = {it["id"]: it for it in build_split("dev")}
    dev_res = json.load(open(args.dev_results))["records"]
    end_think_id = tok.encode("</think>", add_special_tokens=False)[0]
    doubt_seqs, doubt_pos = [], []
    close_seqs, close_pos = [], []
    early_seqs, early_pos = [], []
    ans_seqs, ans_pos = [], []
    for rec in dev_res:
        it = dev_items[rec["id"]]
        p_txt = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        p_toks = tok.encode(p_txt, add_special_tokens=False)
        r_toks = tok.encode(rec["response"], add_special_tokens=False)
        if not rec["closed_think"] and rec["hit_max_tokens"]:
            full = p_toks + r_toks[:860]
            pts = []
            for j in range(180, min(len(r_toks), 860)):
                w = tok.decode([r_toks[j]]).strip().lower().strip(".,:;!?()\"'")
                if w in DOUBT_WORDS:
                    pts.append(len(p_toks) + j - 1)
            for j in range(420, min(len(r_toks), 860), 18):
                pts.append(len(p_toks) + j)
            pts = sorted(set(pts))
            if pts:
                doubt_seqs.append(full)
                doubt_pos.append(pts)
        elif rec["correct"] and rec["closed_think"] and end_think_id in r_toks:
            idx = r_toks.index(end_think_id)
            if idx >= 12:
                full_all = p_toks + r_toks[: min(len(r_toks), idx + 160)]
                close_seqs.append(full_all)
                close_pos.append([len(p_toks) + idx - 1, len(p_toks) + idx - 2])
                e_pts = list(range(len(p_toks) + 12, len(p_toks) + min(idx - 4, 110), 4))
                if e_pts:
                    early_seqs.append(full_all)
                    early_pos.append(e_pts)
                a_pts = list(range(len(p_toks) + idx, len(full_all), 3))
                if a_pts:
                    ans_seqs.append(full_all)
                    ans_pos.append(a_pts)
    st_doubt = collect_positions(model, doubt_seqs, doubt_pos)
    st_close = collect_positions(model, close_seqs, close_pos)
    st_early = collect_positions(model, early_seqs, early_pos)
    st_ans = collect_positions(model, ans_seqs, ans_pos)
    diff_dc = st_doubt["h_mean"] - st_close["h_mean"]
    u_pivot = diff_dc / (np.linalg.norm(diff_dc, axis=1, keepdims=True) + 1e-8)
    op_in_doubt_vs_early = (st_doubt["op_in_mean"] - st_early["op_in_mean"]) / (st_early["op_in_std"] + 1e-4)
    op_in_doubt_vs_close = st_doubt["op_in_mean"] - st_close["op_in_mean"]
    moe_act_doubt_vs_early = st_doubt["moe_act_mean"] - st_early["moe_act_mean"]
    E = np.array(model.model.embed_tokens.weight.astype(mx.float32))
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez(
        args.out_npz,
        u_pivot=u_pivot.astype(np.float32),
        doubt_h=st_doubt["h_mean"].astype(np.float32),
        close_h=st_close["h_mean"].astype(np.float32),
        early_h=st_early["h_mean"].astype(np.float32),
        op_in_doubt=st_doubt["op_in_mean"].astype(np.float32),
        op_in_close=st_close["op_in_mean"].astype(np.float32),
        op_in_early=st_early["op_in_mean"].astype(np.float32),
        op_in_ans=st_ans["op_in_mean"].astype(np.float32),
        ans_h=st_ans["h_mean"].astype(np.float32),
        op_in_doubt_vs_early=op_in_doubt_vs_early.astype(np.float32),
        op_in_doubt_vs_close=op_in_doubt_vs_close.astype(np.float32),
        moe_act_doubt_vs_early=moe_act_doubt_vs_early.astype(np.float32),
    )
    print(f"n_doubt={st_doubt['n']} n_close={st_close['n']} n_early={st_early['n']} n_ans={st_ans['n']}")
    for l in [19, 20, 21, 22, 23]:
        u = u_pivot[l]
        sims = E @ u
        c_end = float(sims[end_think_id])
        sup = [(tok.decode([int(i)]), round(float(sims[i]), 3)) for i in np.argsort(sims)[-6:][::-1]]
        bst = [(tok.decode([int(i)]), round(float(sims[i]), 3)) for i in np.argsort(sims)[:6]]
        print(f"L{l} sep={np.linalg.norm(diff_dc[l]):.3f} dot(</think>)={c_end:.4f} SUP={sup} BST={bst}")


if __name__ == "__main__":
    main()
