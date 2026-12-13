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


def clean_direction(u_vec, embed_np, tok):
    sims = embed_np @ u_vec
    top_bst = np.argsort(sims)[:40]
    bad_ids = set()
    for s in ["\\boxed", "boxed", " boxed", " \\", "\\", "{", "}", "\\[", "\\]", "\\text", "。\\", "袋", "盒", "箱"]:
        for tid in tok.encode(s, add_special_tokens=False):
            bad_ids.add(int(tid))
    for tid in top_bst:
        txt = tok.decode([int(tid)])
        if "\\" in txt or "box" in txt.lower() or "{" in txt or "}" in txt:
            bad_ids.add(int(tid))
    if not bad_ids:
        return u_vec
    vecs = embed_np[sorted(bad_ids)].T
    q, _ = np.linalg.qr(vecs)
    u_c = u_vec - q @ (q.T @ u_vec)
    return (u_c / (np.linalg.norm(u_c) + 1e-8)).astype(np.float32)


def ablate_matrix_cols(w_np, u_vec, alpha, topk, act_diff=None):
    proj = u_vec @ w_np
    scores = proj * act_diff if act_diff is not None else np.abs(proj)
    if topk > 0 and topk < w_np.shape[1]:
        idx = np.argsort(scores)[-topk:]
        mask = np.zeros_like(proj)
        mask[idx] = 1.0
        n_changed = int(w_np.shape[0] * topk)
        changed_cols = [int(i) for i in sorted(idx)]
    else:
        mask = np.ones_like(proj)
        n_changed = int(w_np.size)
        changed_cols = None
    delta = alpha * np.outer(u_vec, mask * proj)
    w_new = w_np - delta
    rel = float(np.linalg.norm(delta) / (np.linalg.norm(w_np) + 1e-8))
    return w_new, n_changed, rel, changed_cols


def build_patch(model, diag, dirs, mode, layers, alpha, topk, n_experts, random_seed=None, embed_np=None, tok=None, clean_syntax=False, moe_layers=None, moe_alpha=None, moe_topk=None):
    u_all = dirs["u"]
    op_act_diff = dirs["op_act_diff"] if "op_act_diff" in dirs else None
    moe_act_diff = dirs["moe_act_diff"] if "moe_act_diff" in dirs else None
    edits = {}
    manifest_tensors = []
    total_changed = 0
    moe_all = diag["all_moe_deltas"]

    def get_u(l):
        u_l = u_all[l].astype(np.float32)
        if clean_syntax and embed_np is not None and tok is not None:
            u_l = clean_direction(u_l, embed_np, tok)
        if random_seed is not None:
            u_l = orthogonal_unit(u_l, random_seed + l)
        return u_l

    if mode in ("conv_out", "attn_out", "op_out"):
        for l in layers:
            layer = model.layers[l]
            u_l = get_u(l)
            if layer.is_attention_layer:
                key = f"model.layers.{l}.self_attn.out_proj.weight"
                w0 = np.array(layer.self_attn.out_proj.weight.astype(mx.float32))
            else:
                key = f"model.layers.{l}.conv.out_proj.weight"
                w0 = np.array(layer.conv.out_proj.weight.astype(mx.float32))
            ad = op_act_diff[l] if (op_act_diff is not None and random_seed is None) else None
            w_new, n_ch, rel, cols = ablate_matrix_cols(w0, u_l, alpha, topk, act_diff=ad)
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
    elif mode == "moe_down":
        for l in layers:
            u_l = get_u(l)
            key = f"model.layers.{l}.feed_forward.switch_mlp.down_proj.weight"
            w_all = np.array(model.layers[l].feed_forward.switch_mlp.down_proj.weight.astype(mx.float32))
            w_new = w_all.copy()
            cand = [x for x in moe_all if x["layer"] == l]
            cand.sort(key=lambda x: -x["write_u"])
            chosen = [x["expert"] for x in cand[:n_experts]]
            layer_changed = 0
            for e in chosen:
                ad = moe_act_diff[l, e] if (moe_act_diff is not None and random_seed is None) else None
                we_new, n_ch, _, _ = ablate_matrix_cols(w_all[e], u_l, alpha, topk, act_diff=ad)
                w_new[e] = we_new
                layer_changed += n_ch
            rel = float(np.linalg.norm(w_new - w_all) / (np.linalg.norm(w_all) + 1e-8))
            edits[key] = mx.array(w_new).astype(mx.bfloat16)
            total_changed += layer_changed
            manifest_tensors.append({
                "name": key,
                "shape": list(w_all.shape),
                "experts": chosen,
                "changed_weights": layer_changed,
                "rel_frobenius_delta": round(rel, 6),
                "topk_cols_per_expert": topk,
            })
    elif mode == "moe_bias":
        for l in layers:
            key = f"model.layers.{l}.feed_forward.expert_bias"
            b0 = np.array(model.layers[l].feed_forward.expert_bias.astype(mx.float32))
            b_new = b0.copy()
            cand = [x for x in moe_all if x["layer"] == l]
            over_sorted = sorted(cand, key=lambda x: -x["delta_freq"])[:n_experts]
            close_sorted = sorted(cand, key=lambda x: x["delta_freq"])[:n_experts]
            touched = set()
            if random_seed is not None:
                rng = np.random.default_rng(random_seed + l)
                rand_e = rng.choice(32, size=min(32, 2 * n_experts), replace=False)
                for i, e in enumerate(rand_e):
                    sign = -1.0 if i < n_experts else 1.0
                    b_new[e] = b0[e] + sign * alpha
                    touched.add(int(e))
            else:
                for x in over_sorted:
                    if x["delta_freq"] > 0.01:
                        b_new[x["expert"]] -= alpha
                        touched.add(x["expert"])
                for x in close_sorted:
                    if x["delta_freq"] < -0.01:
                        b_new[x["expert"]] += alpha
                        touched.add(x["expert"])
            n_ch = len(touched)
            rel = float(np.linalg.norm(b_new - b0) / (np.linalg.norm(b0) + 1e-8))
            edits[key] = mx.array(b_new).astype(mx.float32)
            total_changed += n_ch
            manifest_tensors.append({
                "name": key,
                "shape": list(b0.shape),
                "experts_touched": sorted(touched),
                "changed_weights": n_ch,
                "rel_frobenius_delta": round(rel, 6),
            })
    elif mode == "conv_moe":
        for l in layers:
            layer = model.layers[l]
            u_l = get_u(l)
            if not layer.is_attention_layer:
                key = f"model.layers.{l}.conv.out_proj.weight"
                w0 = np.array(layer.conv.out_proj.weight.astype(mx.float32))
                ad = op_act_diff[l] if (op_act_diff is not None and random_seed is None) else None
                w_new, n_ch, rel, cols = ablate_matrix_cols(w0, u_l, alpha, topk, act_diff=ad)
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
        mlist = moe_layers if moe_layers is not None else layers
        ma = moe_alpha if moe_alpha is not None else alpha
        mk = moe_topk if moe_topk is not None else topk
        for l in mlist:
            if l < 2 or n_experts <= 0:
                continue
            u_l = get_u(l)
            key_m = f"model.layers.{l}.feed_forward.switch_mlp.down_proj.weight"
            w_all = np.array(model.layers[l].feed_forward.switch_mlp.down_proj.weight.astype(mx.float32))
            wm_new = w_all.copy()
            cand = [x for x in moe_all if x["layer"] == l]
            cand.sort(key=lambda x: -x["write_u"])
            chosen = [x["expert"] for x in cand[:n_experts]]
            l_ch = 0
            for e in chosen:
                ad_e = moe_act_diff[l, e] if (moe_act_diff is not None and random_seed is None) else None
                we_new, nc, _, _ = ablate_matrix_cols(w_all[e], u_l, ma, mk, act_diff=ad_e)
                wm_new[e] = we_new
                l_ch += nc
            rel_m = float(np.linalg.norm(wm_new - w_all) / (np.linalg.norm(w_all) + 1e-8))
            edits[key_m] = mx.array(wm_new).astype(mx.bfloat16)
            total_changed += l_ch
            manifest_tensors.append({
                "name": key_m,
                "shape": list(w_all.shape),
                "experts": chosen,
                "changed_weights": l_ch,
                "rel_frobenius_delta": round(rel_m, 6),
                "topk_cols_per_expert": mk,
            })
    manifest = {
        "mode": mode,
        "layers": layers,
        "moe_layers": moe_layers,
        "alpha": alpha,
        "moe_alpha": moe_alpha,
        "topk": topk,
        "moe_topk": moe_topk,
        "n_experts": n_experts,
        "clean_syntax": clean_syntax,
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
    ap.add_argument("--diag-json", required=True)
    ap.add_argument("--dirs-npz", required=True)
    ap.add_argument("--mode", choices=["conv_out", "attn_out", "op_out", "moe_down", "moe_bias", "conv_moe"], required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--moe-layers", default=None)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--moe-alpha", type=float, default=None)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--moe-topk", type=int, default=None)
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--clean-syntax", action="store_true")
    ap.add_argument("--random-seed", type=int, default=None)
    ap.add_argument("--out-patch", required=True)
    ap.add_argument("--out-manifest", required=True)
    args = ap.parse_args()
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(args.model)
    embed_np = np.array(model.model.embed_tokens.weight.astype(mx.float32)) if args.clean_syntax else None
    diag = json.load(open(args.diag_json))
    dirs = np.load(args.dirs_npz)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    moe_layers = [int(x) for x in args.moe_layers.split(",") if x.strip()] if args.moe_layers else None
    edits, manifest = build_patch(
        model, diag, dirs, args.mode, layers, args.alpha, args.topk, args.n_experts,
        random_seed=args.random_seed, embed_np=embed_np, tok=tok, clean_syntax=args.clean_syntax,
        moe_layers=moe_layers, moe_alpha=args.moe_alpha, moe_topk=args.moe_topk,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_patch)), exist_ok=True)
    mx.save_safetensors(args.out_patch, edits)
    h = hashlib.sha256(open(args.out_patch, "rb").read()).hexdigest()
    manifest["patch_sha256"] = h
    with open(args.out_manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
