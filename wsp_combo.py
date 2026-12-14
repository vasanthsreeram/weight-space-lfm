#!/usr/bin/env python3
import argparse
import gc
import json
import os
import time
import numpy as np
import torch
import mlx.core as mx
import mlx_lm
from mlx.utils import tree_flatten
from safetensors import safe_open
from eval_runner import patch_mlx_lfm2_moe
from eval_datasets import build_split
from wsp_battery import eval_in_memory
from wsp_expo import read_mlx_tensor_from_st


def apply_combo(model, post_st, base_st, dtypes, all_keys, lam_wise, patch_deltas, lam_router_qk=0.0):
    touched = set()
    with safe_open(post_st, framework="pt", device="cpu") as fp, safe_open(base_st, framework="pt", device="cpu") as fb:
        for k in all_keys:
            if "embed_tokens" in k:
                continue
            lam = lam_wise
            if lam_router_qk != 0.0 and (".gate." in k or "expert_bias" in k or "q_layernorm" in k or "k_layernorm" in k):
                lam = lam_router_qk
            p_delta = patch_deltas.get(k, None)
            if abs(lam) < 1e-9 and p_delta is None:
                continue
            wp = read_mlx_tensor_from_st(fp, k)
            w_new = wp.copy()
            if abs(lam) >= 1e-9:
                wb = read_mlx_tensor_from_st(fb, k)
                w_new = w_new + lam * (wp - wb)
                del wb
            if p_delta is not None:
                w_new = w_new + p_delta
            model.load_weights([(k, mx.array(w_new).astype(dtypes[k]))], strict=False)
            mx.eval(model.parameters())
            touched.add(k)
            del wp, w_new
    gc.collect()
    mx.clear_cache()
    return sorted(touched)


def restore_from_post(model, post_st, dtypes, keys):
    with safe_open(post_st, framework="pt", device="cpu") as fp:
        for k in keys:
            wp = read_mlx_tensor_from_st(fp, k)
            model.load_weights([(k, mx.array(wp).astype(dtypes[k]))], strict=False)
            mx.eval(model.parameters())
            del wp
    gc.collect()
    mx.clear_cache()


def load_patch_delta(post_st, patch_path, scale):
    if not patch_path or abs(scale) < 1e-9:
        return {}
    p_map = mx.load(patch_path)
    out = {}
    with safe_open(post_st, framework="pt", device="cpu") as fp:
        for k, v in p_map.items():
            wp = read_mlx_tensor_from_st(fp, k)
            vp = np.array(v.astype(mx.float32))
            out[k] = scale * (vp - wp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-model", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--r2a-patch", required=True)
    ap.add_argument("--r6b-patch", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(args.post_model)
    dtypes = {k: v.dtype for k, v in tree_flatten(model.parameters())}
    all_keys = sorted(dtypes.keys())
    post_st = os.path.join(args.post_model, "model.safetensors")
    base_st = os.path.join(args.base_model, "model.safetensors")

    items = build_split(args.split)
    prompts_ids = [
        tok.encode(
            tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )
        for it in items
    ]

    specs = {
        "wise_m05_only": (-0.05, None, 0.0, 0.0),
        "wise_m03_only": (-0.03, None, 0.0, 0.0),
        "wise_m06_only": (-0.06, None, 0.0, 0.0),
        "combo_m05_r2a100": (-0.05, args.r2a_patch, 1.00, 0.0),
        "combo_m05_r2a065": (-0.05, args.r2a_patch, 0.65, 0.0),
        "combo_m05_r2a040": (-0.05, args.r2a_patch, 0.40, 0.0),
        "combo_m03_r2a080": (-0.03, args.r2a_patch, 0.80, 0.0),
        "combo_m04_r2a075": (-0.04, args.r2a_patch, 0.75, 0.0),
        "combo_m05_r6b060": (-0.05, args.r6b_patch, 0.60, 0.0),
        "combo_m05_r6b100": (-0.05, args.r6b_patch, 1.00, 0.0),
        "combo_m05_r2a065_rqk15": (-0.05, args.r2a_patch, 0.65, 0.15),
        "combo_m03_r2a100": (-0.03, args.r2a_patch, 1.00, 0.0),
        "combo_m04_r2a100": (-0.04, args.r2a_patch, 1.00, 0.0),
        "combo_m06_r2a065": (-0.06, args.r2a_patch, 0.65, 0.0),
        "combo_m05_r2a080": (-0.05, args.r2a_patch, 0.80, 0.0),
    }

    rows = []
    for name in args.candidates:
        lam_w, ppath, pscale, lam_rqk = specs[name]
        t0 = time.time()
        pdeltas = load_patch_delta(post_st, ppath, pscale)
        touched = apply_combo(model, post_st, base_st, dtypes, all_keys, lam_w, pdeltas, lam_rqk)
        bt = time.time() - t0

        summary, records = eval_in_memory(model, tok, items, prompts_ids, args.max_tokens, args.batch_size)
        restore_from_post(model, post_st, dtypes, touched)

        cw = sum(1 for r in records if r["closed_think"] and not r["correct"])
        uc = sum(1 for r in records if not r["closed_think"])
        row = {
            "name": name,
            "split": args.split,
            "build_s": round(bt, 1),
            "eval_s": summary["elapsed_s"],
            "overall": summary["overall"],
            "tasks": {t: s["acc"] for t, s in summary["tasks"].items()},
            "closed_wrong": cw,
            "unclosed": uc,
        }
        rows.append(row)
        with open(os.path.join(args.out_dir, f"{name}_{args.split}.json"), "w") as f:
            json.dump({"candidate": name, "split": args.split, "spec": [lam_w, pscale, lam_rqk], "summary": summary, "records": records}, f, indent=2)
        print(json.dumps(row), flush=True)

    with open(os.path.join(args.out_dir, f"combo_{args.split}_summary.json"), "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
