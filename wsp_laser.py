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
from eval_runner import patch_mlx_lfm2_moe
from eval_datasets import build_split
from wsp_battery import eval_in_memory


def gavish_donoho_omega(beta):
    return 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43


def svd_denoise_2d(w_np, mode="hard_ratio", param=0.7):
    wt = torch.from_numpy(w_np.astype(np.float32))
    u, s, vh = torch.linalg.svd(wt, full_matrices=False)
    m, n = wt.shape
    beta = min(m, n) / max(m, n)
    if mode == "hard_ratio":
        k = max(1, int(round(len(s) * param)))
        s_new = s.clone()
        s_new[k:] = 0.0
    elif mode == "gd_hard":
        tau = float(param) * gavish_donoho_omega(beta) * float(torch.median(s).item())
        mask = s >= tau
        if not mask.any():
            mask[0] = True
        s_new = torch.where(mask, s, torch.zeros_like(s))
    elif mode == "gd_soft":
        tau = float(param) * float(torch.median(s).item())
        s_new = torch.clamp(s - tau, min=0.0)
        if float(s_new.norm().item()) < 1e-8:
            s_new = s
        else:
            s_new = s_new * (s.norm() / s_new.norm())
    elif mode == "tail_damp":
        k = max(1, int(round(len(s) * param)))
        s_new = s.clone()
        s_new[k:] *= 0.25
    else:
        raise ValueError(f"Unknown mode {mode}")
    return ((u * s_new) @ vh).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-patch", default=None)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(args.model)
    base_params = dict(tree_flatten(model.parameters()))
    extra_base = mx.load(args.base_patch) if args.base_patch else {}

    items = build_split("dev")
    prompts_ids = [
        tok.encode(
            tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )
        for it in items
    ]

    def build_laser(name):
        edits = dict(extra_base)

        def get_np(k):
            return np.array((edits[k] if k in edits else base_params[k]).astype(mx.float32))

        def set_arr(k, arr):
            edits[k] = mx.array(arr).astype(base_params[k].dtype)

        if name == "laser_moe_l20_23_r70":
            for l in [20, 21, 22, 23]:
                k = f"model.layers.{l}.feed_forward.switch_mlp.down_proj.weight"
                w = get_np(k).copy()
                for e in range(32):
                    w[e] = svd_denoise_2d(w[e], "hard_ratio", 0.70)
                set_arr(k, w)
        elif name == "laser_moe_l22_23_r50":
            for l in [22, 23]:
                for p in ["down_proj", "up_proj"]:
                    k = f"model.layers.{l}.feed_forward.switch_mlp.{p}.weight"
                    w = get_np(k).copy()
                    for e in range(32):
                        w[e] = svd_denoise_2d(w[e], "hard_ratio", 0.50)
                    set_arr(k, w)
        elif name == "laser_moe_l18_23_gdsoft":
            for l in [18, 19, 20, 21, 22, 23]:
                k = f"model.layers.{l}.feed_forward.switch_mlp.down_proj.weight"
                w = get_np(k).copy()
                for e in range(32):
                    w[e] = svd_denoise_2d(w[e], "gd_soft", 0.35)
                set_arr(k, w)
        elif name == "laser_moe_l20_23_gdhard":
            for l in [20, 21, 22, 23]:
                k = f"model.layers.{l}.feed_forward.switch_mlp.down_proj.weight"
                w = get_np(k).copy()
                for e in range(32):
                    w[e] = svd_denoise_2d(w[e], "gd_hard", 0.65)
                set_arr(k, w)
        elif name == "laser_dense_l0_l1_r60":
            for l in [0, 1]:
                for p in ["down_proj", "up_proj"]:
                    k = f"model.layers.{l}.feed_forward.{p}.weight"
                    set_arr(k, svd_denoise_2d(get_np(k), "hard_ratio", 0.60))
        elif name == "laser_gqa_l14_18_21_r75":
            for l in [14, 18, 21]:
                for p in ["v_proj", "out_proj"]:
                    k = f"model.layers.{l}.self_attn.{p}.weight"
                    set_arr(k, svd_denoise_2d(get_np(k), "hard_ratio", 0.75))
        elif name == "laser_conv_l19_23_r70":
            for l in [19, 20, 22, 23]:
                for p in ["in_proj", "out_proj"]:
                    k = f"model.layers.{l}.conv.{p}.weight"
                    set_arr(k, svd_denoise_2d(get_np(k), "hard_ratio", 0.70))
        elif name == "laser_moe_l14_19_taildamp":
            for l in [14, 15, 16, 17, 18, 19]:
                k = f"model.layers.{l}.feed_forward.switch_mlp.down_proj.weight"
                w = get_np(k).copy()
                for e in range(32):
                    w[e] = svd_denoise_2d(w[e], "tail_damp", 0.55)
                set_arr(k, w)
        else:
            raise ValueError(f"Unknown laser candidate {name}")
        return edits

    rows = []
    for name in args.candidates:
        t0 = time.time()
        edits = build_laser(name)
        bt = time.time() - t0
        restore = [(k, base_params[k]) for k in edits.keys()]
        model.load_weights(list(edits.items()), strict=False)
        mx.eval(model.parameters())
        summary, records = eval_in_memory(model, tok, items, prompts_ids, args.max_tokens, args.batch_size)
        model.load_weights(restore, strict=False)
        mx.eval(model.parameters())
        del edits, restore
        gc.collect()
        mx.clear_cache()
        cw = sum(1 for r in records if r["closed_think"] and not r["correct"])
        uc = sum(1 for r in records if not r["closed_think"])
        row = {
            "name": name,
            "build_s": round(bt, 1),
            "eval_s": summary["elapsed_s"],
            "overall": summary["overall"],
            "tasks": {t: s["acc"] for t, s in summary["tasks"].items()},
            "closed_wrong": cw,
            "unclosed": uc,
        }
        rows.append(row)
        with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f:
            json.dump({"candidate": name, "base_patch": args.base_patch, "summary": summary, "records": records}, f, indent=2)
        print(json.dumps(row), flush=True)

    with open(os.path.join(args.out_dir, "laser_summary.json"), "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
