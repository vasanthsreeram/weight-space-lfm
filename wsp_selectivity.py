#!/usr/bin/env python3
import argparse
import json
import numpy as np
import mlx.core as mx
import mlx_lm
from mlx.utils import tree_flatten
from eval_runner import patch_mlx_lfm2_moe
from eval_datasets import build_split


def eval_teacher_forced(model, seqs, slices, target_id=None):
    lp_cont = []
    lp_target = []
    for ids, (p0, p1) in zip(seqs, slices):
        if p1 <= p0 + 1:
            continue
        x = mx.array([ids])
        logits = model(x)[0].astype(mx.float32)
        lsm = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        sl = np.array(lsm[p0 - 1 : p1 - 1])
        nxt = np.array(ids[p0:p1])
        lp_cont.append(float(np.mean(sl[np.arange(len(nxt)), nxt])))
        if target_id is not None:
            lp_target.append(float(np.mean(sl[:, target_id])))
        mx.eval(lsm)
    return float(np.mean(lp_cont)) if lp_cont else 0.0, float(np.mean(lp_target)) if lp_target else 0.0


def build_probe_sets(tok, dev_results_path):
    dev_items = {it["id"]: it for it in build_split("dev")}
    dev_res = json.load(open(dev_results_path))["records"]
    end_think_id = tok.encode("</think>", add_special_tokens=False)[0]
    over_seqs, over_slices = [], []
    early_seqs, early_slices = [], []
    for rec in dev_res:
        it = dev_items[rec["id"]]
        p_txt = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        p_toks = tok.encode(p_txt, add_special_tokens=False)
        r_toks = tok.encode(rec["response"], add_special_tokens=False)
        if not rec["closed_think"] and rec["hit_max_tokens"] and len(over_seqs) < 12:
            full = p_toks + r_toks[:760]
            s0 = len(p_toks) + min(420, max(10, len(r_toks) - 200))
            if len(full) - s0 >= 32:
                over_seqs.append(full)
                over_slices.append((s0, len(full)))
        elif rec["correct"] and rec["closed_think"] and end_think_id in r_toks and len(early_seqs) < 12:
            idx = r_toks.index(end_think_id)
            if idx >= 48:
                full = p_toks + r_toks[: min(idx, 120)]
                early_seqs.append(full)
                early_slices.append((len(p_toks) + 12, len(full)))
    return over_seqs, over_slices, early_seqs, early_slices, end_think_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev-results", required=True)
    ap.add_argument("--patches", nargs="+", required=True)
    args = ap.parse_args()
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(args.model)
    base_weights = dict(tree_flatten(model.parameters()))
    over_seqs, over_slices, early_seqs, early_slices, end_think_id = build_probe_sets(tok, args.dev_results)
    base_over_lp, base_over_close = eval_teacher_forced(model, over_seqs, over_slices, end_think_id)
    base_early_lp, base_early_close = eval_teacher_forced(model, early_seqs, early_slices, end_think_id)
    out = [{
        "patch": "BASE",
        "over_cont_lp": round(base_over_lp, 4),
        "over_close_lp": round(base_over_close, 4),
        "early_cont_lp": round(base_early_lp, 4),
        "early_close_lp": round(base_early_close, 4),
        "d_over_cont": 0.0,
        "d_over_close": 0.0,
        "d_early_cont": 0.0,
        "d_early_close": 0.0,
    }]
    for pp in args.patches:
        edits = mx.load(pp)
        restore = [(k, base_weights[k]) for k in edits.keys() if k in base_weights]
        model.load_weights(list(edits.items()), strict=False)
        mx.eval(model.parameters())
        o_lp, o_cl = eval_teacher_forced(model, over_seqs, over_slices, end_think_id)
        e_lp, e_cl = eval_teacher_forced(model, early_seqs, early_slices, end_think_id)
        out.append({
            "patch": pp,
            "over_cont_lp": round(o_lp, 4),
            "over_close_lp": round(o_cl, 4),
            "early_cont_lp": round(e_lp, 4),
            "early_close_lp": round(e_cl, 4),
            "d_over_cont": round(o_lp - base_over_lp, 4),
            "d_over_close": round(o_cl - base_over_close, 4),
            "d_early_cont": round(e_lp - base_early_lp, 4),
            "d_early_close": round(e_cl - base_early_close, 4),
        })
        model.load_weights(restore, strict=False)
        mx.eval(model.parameters())
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
