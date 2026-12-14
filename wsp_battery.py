#!/usr/bin/env python3
import argparse
import json
import os
import time
import numpy as np
import torch
import mlx.core as mx
import mlx_lm
from mlx.utils import tree_flatten
from mlx_lm.sample_utils import make_sampler
from eval_runner import patch_mlx_lfm2_moe, summarize
from eval_datasets import build_split


def eval_in_memory(model, tok, items, prompts_ids, max_tokens=1024, batch_size=32):
    sampler = make_sampler(temp=0.0)
    t0 = time.time()
    res = mlx_lm.batch_generate(
        model, tok, prompts_ids, max_tokens=max_tokens, sampler=sampler, completion_batch_size=batch_size
    )
    outputs = list(res.texts)
    out_lens = [len(tok.encode(txt, add_special_tokens=False)) for txt in outputs]
    elapsed = time.time() - t0
    mx.clear_cache()
    return summarize(items, outputs, out_lens, max_tokens, elapsed)


def svd_truncate_2d(w_np, keep_ratio):
    wt = torch.from_numpy(w_np.astype(np.float32))
    u, s, vh = torch.linalg.svd(wt, full_matrices=False)
    k = max(1, int(round(len(s) * keep_ratio)))
    rec = (u[:, :k] * s[:k]) @ vh[:k, :]
    return rec.numpy()


def svd_sharpen_2d(w_np, gamma):
    wt = torch.from_numpy(w_np.astype(np.float32))
    u, s, vh = torch.linalg.svd(wt, full_matrices=False)
    s_new = torch.pow(torch.clamp(s, min=1e-12), gamma)
    s_new = s_new * (torch.linalg.norm(s) / (torch.linalg.norm(s_new) + 1e-12))
    rec = (u * s_new) @ vh
    return rec.numpy()


def make_candidate_edits(base_params, name, r2a_edits=None):
    edits = {}
    if r2a_edits:
        edits.update(r2a_edits)

    def get_np(k):
        src = edits[k] if k in edits else base_params[k]
        return np.array(src.astype(mx.float32))

    def set_arr(k, arr):
        dt = base_params[k].dtype
        edits[k] = mx.array(arr).astype(dt)

    if name == "r8_router_sharp_135":
        for l in range(16, 24):
            k = f"model.layers.{l}.feed_forward.gate.weight"
            set_arr(k, get_np(k) * 1.35)
    elif name == "r8_router_sharp_180":
        for l in range(14, 24):
            k = f"model.layers.{l}.feed_forward.gate.weight"
            set_arr(k, get_np(k) * 1.80)
    elif name == "r8_router_soft_075":
        for l in range(14, 24):
            k = f"model.layers.{l}.feed_forward.gate.weight"
            set_arr(k, get_np(k) * 0.75)
    elif name == "r8_qk_sharp_115":
        for l in [10, 14, 18, 21]:
            for sub in ["q_layernorm", "k_layernorm"]:
                k = f"model.layers.{l}.self_attn.{sub}.weight"
                set_arr(k, get_np(k) * 1.15)
    elif name == "r8_qk_sharp_all_110":
        for l in [2, 6, 10, 14, 18, 21]:
            for sub in ["q_layernorm", "k_layernorm"]:
                k = f"model.layers.{l}.self_attn.{sub}.weight"
                set_arr(k, get_np(k) * 1.10)
    elif name == "r8_gqa_gain_108":
        for l in [6, 10, 14, 18, 21]:
            k = f"model.layers.{l}.self_attn.out_proj.weight"
            set_arr(k, get_np(k) * 1.08)
    elif name == "r8_ffn_gain_106":
        for l in range(12, 24):
            k = f"model.layers.{l}.ffn_norm.weight"
            set_arr(k, get_np(k) * 1.06)
    elif name == "r8_conv_taps_damp":
        for l in [19, 20, 22, 23]:
            k = f"model.layers.{l}.conv.conv.weight"
            w = get_np(k).copy()
            w[:, :2, :] *= 0.70
            set_arr(k, w)
    elif name == "r8_conv_taps_boost_mid":
        for l in [7, 8, 9, 11, 12, 13, 15, 16, 17]:
            k = f"model.layers.{l}.conv.conv.weight"
            w = get_np(k).copy()
            w[:, :2, :] *= 1.15
            set_arr(k, w)
    elif name == "r8_laser_moe_l20_23_r60":
        for l in [20, 21, 22, 23]:
            k = f"model.layers.{l}.feed_forward.switch_mlp.down_proj.weight"
            w = get_np(k).copy()
            for e in range(w.shape[0]):
                w[e] = svd_truncate_2d(w[e], 0.60)
            set_arr(k, w)
    elif name == "r8_laser_moe_l22_23_r40":
        for l in [22, 23]:
            for proj in ["down_proj", "up_proj"]:
                k = f"model.layers.{l}.feed_forward.switch_mlp.{proj}.weight"
                w = get_np(k).copy()
                for e in range(w.shape[0]):
                    w[e] = svd_truncate_2d(w[e], 0.40)
                set_arr(k, w)
    elif name == "r8_svd_sharp_gqa_110":
        for l in [2, 6, 10, 14, 18, 21]:
            for proj in ["out_proj", "v_proj"]:
                k = f"model.layers.{l}.self_attn.{proj}.weight"
                set_arr(k, svd_sharpen_2d(get_np(k), 1.10))
    else:
        raise ValueError(f"Unknown candidate {name}")
    return edits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--base-patch", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(args.model)
    base_params = dict(tree_flatten(model.parameters()))
    r2a_edits = mx.load(args.base_patch) if args.base_patch else None
    items = build_split("dev")
    prompts_ids = [
        tok.encode(
            tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )
        for it in items
    ]

    summary_rows = []
    for name in args.candidates:
        t_build = time.time()
        edits = make_candidate_edits(base_params, name, r2a_edits=r2a_edits)
        bt = time.time() - t_build
        restore = [(k, base_params[k]) for k in edits.keys()]
        model.load_weights(list(edits.items()), strict=False)
        mx.eval(model.parameters())

        summary, records = eval_in_memory(model, tok, items, prompts_ids, args.max_tokens, args.batch_size)
        model.load_weights(restore, strict=False)
        mx.eval(model.parameters())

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
        summary_rows.append(row)
        out_path = os.path.join(args.out_dir, f"{name}.json")
        with open(out_path, "w") as f:
            json.dump({"candidate": name, "base_patch": args.base_patch, "summary": summary, "records": records}, f, indent=2)
        print(json.dumps(row), flush=True)

    with open(os.path.join(args.out_dir, "battery_summary.json"), "w") as f:
        json.dump(summary_rows, f, indent=2)


if __name__ == "__main__":
    main()
