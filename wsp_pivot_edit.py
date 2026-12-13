#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import numpy as np
import mlx.core as mx
import mlx_lm
from eval_runner import patch_mlx_lfm2_moe


TOTAL_PARAMS = 8467856832


def orthogonal_unit(u, seed):
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(u.shape).astype(np.float32)
    r = r - float(np.dot(r, u)) * u
    return r / (np.linalg.norm(r) + 1e-8)


def sparse_orth_subspace(diff_vec, orth_vecs, topk):
    d = diff_vec.astype(np.float64)
    mat = np.stack([v.astype(np.float64) for v in orth_vecs], axis=1)
    q, _ = np.linalg.qr(mat)
    d_orth = d - q @ (q.T @ d)
    if topk > 0 and topk < len(d_orth):
        idx = np.argsort(np.abs(d_orth))[-topk:]
        v = np.zeros_like(d_orth)
        q_sub, _ = np.linalg.qr(mat[idx])
        d_sub = d[idx]
        v[idx] = d_sub - q_sub @ (q_sub.T @ d_sub)
        cols = [int(i) for i in sorted(idx)]
    else:
        v = d_orth
        cols = None
    norm = np.linalg.norm(v)
    if norm > 1e-8:
        v = v / norm
    if np.dot(v, d) < 0:
        v = -v
    return v.astype(np.float32), cols


def build_pivot_patch(model, pdata, mode, layers, strength, topk, moe_layers=None, moe_strength=None, n_experts=4, random_seed=None):
    u_all = pdata["u_pivot"]
    op_doubt = pdata["op_in_doubt"]
    op_close = pdata["op_in_close"]
    op_early = pdata["op_in_early"]
    op_ans = pdata["op_in_ans"] if "op_in_ans" in pdata else None
    op_dve = pdata["op_in_doubt_vs_early"]
    moe_dve = pdata["moe_act_doubt_vs_early"]
    edits = {}
    manifest_tensors = []
    total_changed = 0

    def get_u(l):
        u_l = u_all[l].astype(np.float32)
        if random_seed is not None:
            u_l = orthogonal_unit(u_l, random_seed + l)
        return u_l

    for l in layers:
        layer = model.layers[l]
        if layer.is_attention_layer:
            continue
        u_l = get_u(l)
        key = f"model.layers.{l}.conv.out_proj.weight"
        w0 = np.array(layer.conv.out_proj.weight.astype(mx.float32))
        if mode == "ablate":
            proj = u_l @ w0
            scores = proj * (op_doubt[l] - op_close[l])
            idx = np.argsort(scores)[-topk:] if topk < w0.shape[1] else np.arange(w0.shape[1])
            mask = np.zeros_like(proj)
            mask[idx] = 1.0
            delta = strength * np.outer(u_l, mask * proj)
            w_new = w0 - delta
            n_ch = int(w0.shape[0] * len(idx))
            cols = [int(i) for i in sorted(idx)]
        elif mode == "redirect":
            v_in, cols = sparse_orth_subspace(op_doubt[l] - op_early[l], [op_early[l]], topk)
            delta = strength * np.outer(u_l, v_in)
            w_new = w0 - delta
            n_ch = int(w0.shape[0] * (len(cols) if cols is not None else w0.shape[1]))
        elif mode == "redirect3":
            orth_list = [op_early[l], op_close[l]]
            if op_ans is not None:
                orth_list.append(op_ans[l])
            v_in, cols = sparse_orth_subspace(op_doubt[l] - op_early[l], orth_list, topk)
            delta = strength * np.outer(u_l, v_in)
            w_new = w0 - delta
            n_ch = int(w0.shape[0] * (len(cols) if cols is not None else w0.shape[1]))
        elif mode == "redirect2_ans":
            orth_list = [op_early[l]]
            if op_ans is not None:
                orth_list.append(op_ans[l])
            v_in, cols = sparse_orth_subspace(op_doubt[l] - op_early[l], orth_list, topk)
            delta = strength * np.outer(u_l, v_in)
            w_new = w0 - delta
            n_ch = int(w0.shape[0] * (len(cols) if cols is not None else w0.shape[1]))
        elif mode == "ablate_redirect":
            proj = u_l @ w0
            scores = proj * (op_doubt[l] - op_close[l])
            idx = np.argsort(scores)[-topk:] if topk < w0.shape[1] else np.arange(w0.shape[1])
            mask = np.zeros_like(proj)
            mask[idx] = 1.0
            orth_list = [op_early[l]] + ([op_ans[l]] if op_ans is not None else [])
            v_in, cols_r = sparse_orth_subspace(op_doubt[l] - op_early[l], orth_list, topk)
            delta = strength * np.outer(u_l, mask * proj) + (0.5 * strength) * np.outer(u_l, v_in)
            w_new = w0 - delta
            union_cols = sorted(set(idx.tolist()) | set(cols_r or []))
            n_ch = int(w0.shape[0] * len(union_cols))
            cols = union_cols
        rel = float(np.linalg.norm(w_new - w0) / (np.linalg.norm(w0) + 1e-8))
        edits[key] = mx.array(w_new).astype(mx.bfloat16)
        total_changed += n_ch
        manifest_tensors.append({
            "name": key,
            "shape": list(w0.shape),
            "changed_weights": n_ch,
            "rel_frobenius_delta": round(rel, 6),
            "topk_cols": topk,
            "col_indices_sample": cols[:16] if cols else None,
        })

    if moe_layers and moe_strength and n_experts > 0:
        for l in moe_layers:
            u_l = get_u(l)
            key_m = f"model.layers.{l}.feed_forward.switch_mlp.down_proj.weight"
            w_all = np.array(model.layers[l].feed_forward.switch_mlp.down_proj.weight.astype(mx.float32))
            wm_new = w_all.copy()
            exp_scores = []
            for e in range(32):
                proj_e = u_l @ w_all[e]
                s_e = float(np.dot(proj_e, moe_dve[l, e]))
                exp_scores.append((s_e, e))
            exp_scores.sort(reverse=True)
            chosen = [e for _, e in exp_scores[:n_experts]]
            l_ch = 0
            for e in chosen:
                proj_e = u_l @ w_all[e]
                sc_col = proj_e * moe_dve[l, e]
                idx = np.argsort(sc_col)[-topk:] if topk < w_all[e].shape[1] else np.arange(w_all[e].shape[1])
                mask = np.zeros_like(proj_e)
                mask[idx] = 1.0
                wm_new[e] = w_all[e] - moe_strength * np.outer(u_l, mask * proj_e)
                l_ch += int(w_all[e].shape[0] * len(idx))
            rel_m = float(np.linalg.norm(wm_new - w_all) / (np.linalg.norm(w_all) + 1e-8))
            edits[key_m] = mx.array(wm_new).astype(mx.bfloat16)
            total_changed += l_ch
            manifest_tensors.append({
                "name": key_m,
                "shape": list(w_all.shape),
                "experts": chosen,
                "changed_weights": l_ch,
                "rel_frobenius_delta": round(rel_m, 6),
                "topk_cols_per_expert": topk,
            })

    manifest = {
        "mode": f"pivot_{mode}",
        "layers": layers,
        "moe_layers": moe_layers,
        "strength": strength,
        "moe_strength": moe_strength,
        "topk": topk,
        "n_experts": n_experts,
        "random_control_seed": random_seed,
        "total_model_params": TOTAL_PARAMS,
        "total_changed_weights": total_changed,
        "pct_weights_changed": round(100.0 * total_changed / TOTAL_PARAMS, 6),
        "embed_or_norm_touched": False,
        "tensors": manifest_tensors,
    }
    return edits, manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pivot-npz", required=True)
    ap.add_argument("--mode", choices=["ablate", "redirect", "redirect3", "redirect2_ans", "ablate_redirect"], required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--strength", type=float, required=True)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--moe-layers", default=None)
    ap.add_argument("--moe-strength", type=float, default=None)
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--random-seed", type=int, default=None)
    ap.add_argument("--out-patch", required=True)
    ap.add_argument("--out-manifest", required=True)
    args = ap.parse_args()
    patch_mlx_lfm2_moe()
    model, _ = mlx_lm.load(args.model)
    pdata = np.load(args.pivot_npz)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    ml = [int(x) for x in args.moe_layers.split(",") if x.strip()] if args.moe_layers else None
    edits, man = build_pivot_patch(
        model, pdata, args.mode, layers, args.strength, args.topk,
        moe_layers=ml, moe_strength=args.moe_strength, n_experts=args.n_experts, random_seed=args.random_seed,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_patch)), exist_ok=True)
    mx.save_safetensors(args.out_patch, edits)
    man["patch_sha256"] = hashlib.sha256(open(args.out_patch, "rb").read()).hexdigest()
    with open(args.out_manifest, "w") as f:
        json.dump(man, f, indent=2)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
