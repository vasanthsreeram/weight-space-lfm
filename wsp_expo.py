#!/usr/bin/env python3
import argparse
import gc
import json
import os
import time
from collections import defaultdict
import numpy as np
import torch
from safetensors import safe_open


def read_mlx_tensor_from_st(f, mlx_key):
    if ".switch_mlp." in mlx_key:
        parts = mlx_key.split(".")
        l = int(parts[2])
        proj = parts[5]
        wmap = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
        wn = wmap[proj]
        arrs = [f.get_tensor(f"model.layers.{l}.feed_forward.experts.{e}.{wn}.weight").float().numpy() for e in range(32)]
        return np.stack(arrs, axis=0)
    hf_k = mlx_key
    if ".feed_forward.gate_proj." in mlx_key:
        hf_k = mlx_key.replace(".feed_forward.gate_proj.", ".feed_forward.w1.")
    elif ".feed_forward.down_proj." in mlx_key:
        hf_k = mlx_key.replace(".feed_forward.down_proj.", ".feed_forward.w2.")
    elif ".feed_forward.up_proj." in mlx_key:
        hf_k = mlx_key.replace(".feed_forward.up_proj.", ".feed_forward.w3.")
    arr = f.get_tensor(hf_k).float().numpy()
    if mlx_key.endswith(".conv.conv.weight"):
        arr = np.transpose(arr, (0, 2, 1))
    return arr


def svd_filter_2d(d_np, keep_ratio):
    dt = torch.from_numpy(d_np.astype(np.float32))
    u, s, vh = torch.linalg.svd(dt, full_matrices=False)
    k = max(1, int(round(len(s) * keep_ratio)))
    return ((u[:, :k] * s[:k]) @ vh[:k, :]).numpy()


def candidate_spec(name):
    def fn(k):
        if "embed_tokens" in k:
            return 0.0, None
        if name == "expo_all_p04":
            return 0.04, None
        if name == "expo_all_p08":
            return 0.08, None
        if name == "expo_all_m05":
            return -0.05, None
        if name == "expo_attn_p15":
            return (0.15, None) if ".self_attn." in k else (0.0, None)
        if name == "expo_attn_p30":
            return (0.30, None) if ".self_attn." in k else (0.0, None)
        if name == "expo_attn_m15":
            return (-0.15, None) if ".self_attn." in k else (0.0, None)
        if name == "expo_moe_p06":
            return (0.06, None) if (".switch_mlp." in k or ".gate." in k) else (0.0, None)
        if name == "expo_moe_late_p10":
            is_late = any(f"layers.{l}." in k for l in range(14, 24))
            return (0.10, None) if (is_late and (".switch_mlp." in k or ".gate." in k)) else (0.0, None)
        if name == "expo_conv_late_m15":
            is_late = any(f"layers.{l}." in k for l in [19, 20, 22, 23])
            return (-0.15, None) if (is_late and ".conv." in k) else (0.0, None)
        if name == "expo_attn_p20_conv_late_m12":
            if ".self_attn." in k:
                return 0.20, None
            if ".conv." in k and any(f"layers.{l}." in k for l in [19, 20, 22, 23]):
                return -0.12, None
            return 0.0, None
        if name == "expo_router_qknorm_p35":
            if ".gate." in k or "expert_bias" in k or "q_layernorm" in k or "k_layernorm" in k:
                return 0.35, None
            return 0.0, None
        if name == "expo_svd_attn_p25":
            if ".self_attn." in k and "layernorm" not in k:
                return 0.25, 0.25
            return 0.0, None
        if name == "expo_dense_p20":
            if any(f"layers.{l}.feed_forward." in k for l in [0, 1]):
                return 0.20, None
            return 0.0, None
        if name == "wise_m03":
            return -0.03, None
        if name == "wise_m08":
            return -0.08, None
        if name == "wise_m10":
            return -0.10, None
        if name == "wise_m15":
            return -0.15, None
        if name == "wise_m20":
            return -0.20, None
        if name == "wise_moe_conv_m10_attn_0":
            if ".self_attn." in k:
                return 0.0, None
            return -0.10, None
        if name == "wise_moe_m10_only":
            if ".switch_mlp." in k:
                return -0.10, None
            return 0.0, None
        if name == "wise_conv_m10_only":
            if ".conv." in k:
                return -0.10, None
            return 0.0, None
        if name == "wise_m08_router_p20":
            if ".gate." in k or "expert_bias" in k or "q_layernorm" in k or "k_layernorm" in k:
                return 0.20, None
            return -0.08, None
        if name == "wise_m10_norm_0":
            if "norm" in k or ".gate." in k or "expert_bias" in k:
                return 0.0, None
            return -0.10, None
        raise ValueError(f"Unknown expo candidate {name}")

    return fn


def run_sweep(post_dir, base_dir, candidates, out_dir, base_patch=None, max_tokens=1024, batch_size=32):
    import mlx.core as mx
    import mlx_lm
    from mlx.utils import tree_flatten
    from eval_runner import patch_mlx_lfm2_moe
    from eval_datasets import build_split
    from wsp_battery import eval_in_memory

    os.makedirs(out_dir, exist_ok=True)
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(post_dir)
    dtypes = {k: v.dtype for k, v in tree_flatten(model.parameters())}
    all_keys = sorted(dtypes.keys())
    extra_base = mx.load(base_patch) if base_patch else {}

    post_st = os.path.join(post_dir, "model.safetensors")
    base_st = os.path.join(base_dir, "model.safetensors")

    items = build_split("dev")
    prompts_ids = [
        tok.encode(
            tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )
        for it in items
    ]

    rows = []
    for name in candidates:
        spec_fn = candidate_spec(name)
        t0 = time.time()
        touched = []
        with safe_open(post_st, framework="pt", device="cpu") as fp, safe_open(base_st, framework="pt", device="cpu") as fb:
            if extra_base:
                model.load_weights(list(extra_base.items()), strict=False)
                mx.eval(model.parameters())
            for k in all_keys:
                lam, svd_r = spec_fn(k)
                if abs(lam) < 1e-9:
                    continue
                wp = read_mlx_tensor_from_st(fp, k)
                wb = read_mlx_tensor_from_st(fb, k)
                delta = wp - wb
                if svd_r is not None and delta.ndim == 2:
                    delta = svd_filter_2d(delta, svd_r)
                if k in extra_base:
                    cur = np.array(extra_base[k].astype(mx.float32))
                else:
                    cur = wp
                w_new = mx.array(cur + lam * delta).astype(dtypes[k])
                model.load_weights([(k, w_new)], strict=False)
                mx.eval(model.parameters())
                touched.append(k)
                del wp, wb, delta, cur, w_new
        gc.collect()
        mx.clear_cache()
        bt = time.time() - t0

        summary, records = eval_in_memory(model, tok, items, prompts_ids, max_tokens, batch_size)

        with safe_open(post_st, framework="pt", device="cpu") as fp:
            restore_keys = sorted(set(touched) | set(extra_base.keys()))
            for k in restore_keys:
                wp = read_mlx_tensor_from_st(fp, k)
                model.load_weights([(k, mx.array(wp).astype(dtypes[k]))], strict=False)
                mx.eval(model.parameters())
                del wp
        gc.collect()
        mx.clear_cache()

        cw = sum(1 for r in records if r["closed_think"] and not r["correct"])
        uc = sum(1 for r in records if not r["closed_think"])
        row = {
            "name": name,
            "n_tensors": len(touched),
            "build_s": round(bt, 1),
            "eval_s": summary["elapsed_s"],
            "overall": summary["overall"],
            "tasks": {t: s["acc"] for t, s in summary["tasks"].items()},
            "closed_wrong": cw,
            "unclosed": uc,
        }
        rows.append(row)
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump({"candidate": name, "base_patch": base_patch, "summary": summary, "records": records}, f, indent=2)
        print(json.dumps(row), flush=True)

    with open(os.path.join(out_dir, "expo_summary.json"), "w") as f:
        json.dump(rows, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-model", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--base-patch", default=None)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    run_sweep(args.post_model, args.base_model, args.candidates, args.out, args.base_patch, args.max_tokens, args.batch_size)


if __name__ == "__main__":
    main()
