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


def build_gate_patch(model, deep_json, deep_npz, layers, gamma, top_e=2):
    u_verb = deep_npz["u_verb"]
    h_conc = deep_npz["h_conc"]
    deltas = deep_json["all_router_deltas"]
    edits = {}
    tensor_stats = []
    tot_changed = 0
    for l in layers:
        u = u_verb[l].astype(np.float64)
        c = h_conc[l].astype(np.float64)
        u_orth = u - (np.dot(u, c) / (np.dot(c, c) + 1e-8)) * c
        u_orth = (u_orth / (np.linalg.norm(u_orth) + 1e-8)).astype(np.float32)
        if np.dot(u_orth, u) < 0:
            u_orth = -u_orth
        key = f"model.layers.{l}.feed_forward.gate.weight"
        w0 = np.array(model.layers[l].feed_forward.gate.weight.astype(mx.float32))
        w_new = w0.copy()
        row_norm = float(np.mean(np.linalg.norm(w0, axis=1)))
        cand = [x for x in deltas if x["layer"] == l]
        v_top = sorted(cand, key=lambda x: -x["df"])[:top_e]
        c_top = sorted(cand, key=lambda x: x["df"])[:top_e]
        touched = []
        for x in v_top:
            if x["df"] > 0.05:
                w_new[x["expert"]] -= (gamma * row_norm) * u_orth
                touched.append(-x["expert"] - 1)
        for x in c_top:
            if x["df"] < -0.05:
                w_new[x["expert"]] += (gamma * row_norm) * u_orth
                touched.append(x["expert"])
        w_bf16 = mx.array(w_new).astype(mx.bfloat16)
        w0_bf16 = model.layers[l].feed_forward.gate.weight.astype(mx.bfloat16)
        nd = int(np.count_nonzero(np.array(w_bf16.astype(mx.float32)) != np.array(w0_bf16.astype(mx.float32))))
        rel = float(np.linalg.norm(w_new - w0) / (np.linalg.norm(w0) + 1e-8))
        edits[key] = w_bf16
        tot_changed += nd
        tensor_stats.append({
            "name": key,
            "shape": list(w0.shape),
            "touched_experts": touched,
            "exact_changed_weights": nd,
            "rel_frobenius_delta": round(rel, 6),
        })
    return edits, tensor_stats, tot_changed


def merge_patches(base_model, patch_dicts):
    merged = {}
    for pd in patch_dicts:
        for k, v in pd.items():
            merged[k] = v
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--deep-json", required=True)
    ap.add_argument("--deep-npz", required=True)
    ap.add_argument("--base-patch", default=None)
    ap.add_argument("--extra-patch", default=None)
    ap.add_argument("--layers", default="6,10,11,14,16,20,21,22")
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--top-e", type=int, default=2)
    ap.add_argument("--out-patch", required=True)
    ap.add_argument("--out-manifest", required=True)
    args = ap.parse_args()
    patch_mlx_lfm2_moe()
    model, _ = mlx_lm.load(args.model)
    dj = json.load(open(args.deep_json))
    dn = np.load(args.deep_npz)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    g_edits, g_stats, g_ch = build_gate_patch(model, dj, dn, layers, args.gamma, args.top_e)
    parts = [g_edits]
    extra_ch = 0
    if args.base_patch:
        parts.insert(0, mx.load(args.base_patch))
    if args.extra_patch:
        parts.append(mx.load(args.extra_patch))
    merged = merge_patches(model, parts)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_patch)), exist_ok=True)
    mx.save_safetensors(args.out_patch, merged)
    h = hashlib.sha256(open(args.out_patch, "rb").read()).hexdigest()
    man = {
        "mode": "state_dependent_moe_router",
        "layers": layers,
        "gamma": args.gamma,
        "top_e": args.top_e,
        "base_patch": args.base_patch,
        "extra_patch": args.extra_patch,
        "gate_changed_weights": g_ch,
        "gate_tensors": g_stats,
        "total_model_params": TOTAL_PARAMS,
        "patch_sha256": h,
    }
    with open(args.out_manifest, "w") as f:
        json.dump(man, f, indent=2)
    print(json.dumps({"out": args.out_patch, "gate_changed": g_ch, "n_tensors": len(merged), "sha256": h[:16]}))


if __name__ == "__main__":
    main()
