#!/usr/bin/env python3
import argparse
import gc
import json
import os
import time
import numpy as np
import mlx.core as mx
import mlx_lm
from mlx.utils import tree_flatten
from mlx_lm.models.lfm2_moe import Lfm2DecoderLayer
from eval_runner import patch_mlx_lfm2_moe
from eval_datasets import build_split
from wsp_battery import eval_in_memory


def clone_layer_scaled(model, src_idx, alpha=1.0):
    dup = Lfm2DecoderLayer(model.args, layer_idx=src_idx)
    src = model.model.layers[src_idx]
    weights = []
    for k, v in tree_flatten(src.parameters()):
        if alpha != 1.0 and (
            k.endswith("out_proj.weight")
            or k.endswith("down_proj.weight")
        ):
            weights.append((k, (v.astype(mx.float32) * alpha).astype(v.dtype)))
        else:
            weights.append((k, mx.array(v)))
    dup.load_weights(weights, strict=True)
    mx.eval(dup.parameters())
    return dup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-patch", default=None)
    ap.add_argument("--specs", nargs="+", required=True, help="start:end:alpha e.g. 11:15:1.0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(args.model)
    if args.base_patch:
        edits = mx.load(args.base_patch)
        model.load_weights(list(edits.items()), strict=False)
        mx.eval(model.parameters())

    orig_layers = list(model.model.layers)
    items = build_split("dev")
    prompts_ids = [
        tok.encode(
            tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )
        for it in items
    ]

    rows = []
    for spec in args.specs:
        a_s, b_s, al_s = spec.split(":")
        a, b, alpha = int(a_s), int(b_s), float(al_s)
        name = f"rys_{a}_{b}_a{int(round(alpha * 100)):03d}"
        t0 = time.time()
        dups = [clone_layer_scaled(model, i, alpha=alpha) for i in range(a, b)]
        model.model.layers = orig_layers[:b] + dups + orig_layers[b:]
        bt = time.time() - t0
        summary, records = eval_in_memory(model, tok, items, prompts_ids, args.max_tokens, args.batch_size)
        model.model.layers = orig_layers
        del dups
        gc.collect()
        mx.clear_cache()

        cw = sum(1 for r in records if r["closed_think"] and not r["correct"])
        uc = sum(1 for r in records if not r["closed_think"])
        row = {
            "name": name,
            "n_layers": len(orig_layers) + (b - a),
            "build_s": round(bt, 1),
            "eval_s": summary["elapsed_s"],
            "overall": summary["overall"],
            "tasks": {t: s["acc"] for t, s in summary["tasks"].items()},
            "closed_wrong": cw,
            "unclosed": uc,
        }
        rows.append(row)
        with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f:
            json.dump({"candidate": name, "spec": spec, "base_patch": args.base_patch, "summary": summary, "records": records}, f, indent=2)
        print(json.dumps(row), flush=True)

    with open(os.path.join(args.out_dir, "rys_summary.json"), "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
