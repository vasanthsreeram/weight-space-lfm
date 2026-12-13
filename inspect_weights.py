#!/usr/bin/env python3
import argparse
import json
import os
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    special = {}
    for s in ["<think>", "</think>", "<|im_end|>", "<|im_start|>", "Wait", "But", "However", "Alternatively", "\\boxed"]:
        ids = tok.encode(s, add_special_tokens=False)
        special[s] = ids
    st_path = f"{args.model}/model.safetensors"
    summary = {
        "special_tokens": special,
        "total_params": 0,
        "group_params": {},
        "expert_bias": {},
        "conv_taps": {},
        "attn_heads": {},
        "gate_norms": {},
        "think_token_sims": {},
    }
    with safe_open(st_path, framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        summary["num_tensors"] = len(keys)
        embed = f.get_tensor("model.embed_tokens.weight").float()
        think_id = special["<think>"][0] if special["<think>"] else None
        end_think_id = special["</think>"][0] if special["</think>"] else None
        if think_id is not None and end_think_id is not None:
            v_close = embed[end_think_id] - embed[think_id]
            v_close = v_close / (v_close.norm() + 1e-8)
            v_end = embed[end_think_id] / (embed[end_think_id].norm() + 1e-8)
        else:
            v_close = None
            v_end = None
        for k in keys:
            t = f.get_tensor(k)
            n = t.numel()
            summary["total_params"] += n
            if "embed_tokens" in k:
                g = "embed"
            elif ".conv." in k:
                g = "conv"
            elif ".self_attn." in k:
                g = "attn"
            elif ".experts." in k:
                g = "moe_experts"
            elif ".gate." in k or "expert_bias" in k:
                g = "moe_router"
            elif ".feed_forward." in k:
                g = "dense_mlp"
            else:
                g = "norm_other"
            summary["group_params"][g] = summary["group_params"].get(g, 0) + n
            if k.endswith("expert_bias"):
                tf = t.float()
                layer = int(k.split(".")[2])
                summary["expert_bias"][str(layer)] = {
                    "min": round(tf.min().item(), 4),
                    "max": round(tf.max().item(), 4),
                    "std": round(tf.std().item(), 4),
                    "top3": [int(i) for i in torch.topk(tf, 3).indices.tolist()],
                    "bot3": [int(i) for i in torch.topk(-tf, 3).indices.tolist()],
                }
            elif k.endswith(".conv.conv.weight"):
                tf = t.float().squeeze(1)
                layer = int(k.split(".")[2])
                mean_abs = tf.abs().mean(dim=0).tolist()
                summary["conv_taps"][str(layer)] = [round(x, 4) for x in mean_abs]
            elif k.endswith(".self_attn.out_proj.weight"):
                tf = t.float()
                layer = int(k.split(".")[2])
                h = tf.view(2048, 32, 64)
                norms = h.norm(dim=(0, 2)).tolist()
                summary["attn_heads"][str(layer)] = {
                    "min_norm": round(min(norms), 3),
                    "max_norm": round(max(norms), 3),
                    "top3_heads": [int(i) for i in np.argsort(norms)[-3:][::-1]],
                }
            elif k.endswith(".feed_forward.gate.weight"):
                tf = t.float()
                layer = int(k.split(".")[2])
                norms = tf.norm(dim=1)
                summary["gate_norms"][str(layer)] = {
                    "min": round(norms.min().item(), 4),
                    "max": round(norms.max().item(), 4),
                    "mean": round(norms.mean().item(), 4),
                }
            if v_close is not None and (k.endswith(".w2.weight") or k.endswith(".out_proj.weight")):
                tf = t.float()
                if tf.shape[0] == 2048:
                    proj = (v_close @ tf).abs()
                    top_val = proj.max().item()
                    if top_val > 0.35:
                        summary["think_token_sims"][k] = round(top_val, 4)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as out_f:
        json.dump(summary, out_f, indent=2)
    print(json.dumps({
        "total_params": summary["total_params"],
        "num_tensors": summary["num_tensors"],
        "group_params": summary["group_params"],
        "special_tokens": summary["special_tokens"],
        "num_high_think_sim_tensors": len(summary["think_token_sims"]),
        "top_think_sim": sorted(summary["think_token_sims"].items(), key=lambda x: -x[1])[:12],
    }, indent=2))


if __name__ == "__main__":
    main()
