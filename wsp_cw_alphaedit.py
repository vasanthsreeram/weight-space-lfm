#!/usr/bin/env python3
import argparse
import json
import os
import time
from collections import defaultdict
import numpy as np
import mlx.core as mx
import mlx_lm
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_attention_mask, create_ssm_mask, scaled_dot_product_attention
from eval_runner import patch_mlx_lfm2_moe
from eval_datasets import build_split
from wsp_battery import eval_in_memory


def forward_stats(model, seqs, pos_lists, tasks, collect_cov=False):
    n_layers = len(model.layers)
    by_task_h = defaultdict(lambda: [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)])
    by_task_opin = defaultdict(lambda: [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)])
    by_task_ffin = defaultdict(lambda: [np.zeros(2048, dtype=np.float64) for _ in range(n_layers)])
    by_task_cnt = defaultdict(int)
    by_task_head = defaultdict(lambda: {l: np.zeros((32, 2048), dtype=np.float64) for l, ly in enumerate(model.layers) if ly.is_attention_layer})
    by_task_rfreq = defaultdict(lambda: {l: np.zeros(32, dtype=np.float64) for l in range(2, n_layers)})
    by_task_rprob = defaultdict(lambda: {l: np.zeros(32, dtype=np.float64) for l in range(2, n_layers)})

    cov_opin = [np.zeros((2048, 2048), dtype=np.float64) for _ in range(n_layers)] if collect_cov else None
    cov_ffin = [np.zeros((2048, 2048), dtype=np.float64) for _ in range(n_layers)] if collect_cov else None
    tot_cov = 0

    for ids, plist, task in zip(seqs, pos_lists, tasks):
        if not plist:
            continue
        pidx = np.array(plist, dtype=np.int32)
        by_task_cnt[task] += len(pidx)
        if collect_cov:
            tot_cov += len(pidx)
        x = mx.array([ids])
        h = model.model.embed_tokens(x)
        attn_mask = create_attention_mask(h, None)
        conv_mask = create_ssm_mask(h, None)
        for l, layer in enumerate(model.layers):
            mask = attn_mask if layer.is_attention_layer else conv_mask
            x_op = layer.operator_norm(h)
            if layer.is_attention_layer:
                at = layer.self_attn
                B, L, D = x_op.shape
                q, k_t, v = at.q_proj(x_op), at.k_proj(x_op), at.v_proj(x_op)
                q = at.q_layernorm(q.reshape(B, L, at.n_heads, -1)).transpose(0, 2, 1, 3)
                k_t = at.k_layernorm(k_t.reshape(B, L, at.n_kv_heads, -1)).transpose(0, 2, 1, 3)
                v = v.reshape(B, L, at.n_kv_heads, -1).transpose(0, 2, 1, 3)
                q = at.rope(q)
                k_t = at.rope(k_t)
                o_h = scaled_dot_product_attention(q, k_t, v, cache=None, mask=mask, scale=at.scale)
                o_in = o_h.transpose(0, 2, 1, 3).reshape(B, L, -1)
                r = at.out_proj(o_in)
                o_sub = np.array(o_in[0].astype(mx.float32))[pidx]
                w_o = np.array(at.out_proj.weight.astype(mx.float32))
                for hd in range(32):
                    sl = o_sub[:, hd * 64 : (hd + 1) * 64]
                    by_task_head[task][l][hd] += (sl @ w_o[:, hd * 64 : (hd + 1) * 64].T).sum(axis=0)
            else:
                cv = layer.conv
                BCx = cv.in_proj(x_op)
                B_g, C_g, x_g = mx.split(BCx, 3, axis=-1)
                Bx = B_g * x_g
                if mask is not None:
                    Bx = mx.where(mask[..., None], Bx, 0)
                pad = mx.zeros((Bx.shape[0], cv.L_cache - 1, cv.args.hidden_size), dtype=Bx.dtype)
                c_out = cv.conv(mx.concatenate([pad, Bx], axis=1))
                o_in = C_g * c_out
                r = cv.out_proj(o_in)
            h_mid = h + r
            ff_in = layer.ffn_norm(h_mid)
            if l < 2:
                f = layer.feed_forward(ff_in)
            else:
                blk = layer.feed_forward
                logits = blk.gate(ff_in).astype(mx.float32)
                probs = mx.sigmoid(logits)
                scores_r = probs + blk.expert_bias if blk.use_expert_bias else probs
                k = blk.top_k
                inds = mx.argpartition(scores_r, kth=-k, axis=-1)[..., -k:]
                scores = mx.take_along_axis(probs, inds, axis=-1)
                if blk.norm_topk_prob:
                    scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-6)
                y_exp = blk.switch_mlp(ff_in, inds)
                f = (y_exp * scores.astype(ff_in.dtype)[..., None]).sum(axis=-2)
                p_arr = np.array(probs[0].astype(mx.float32))[pidx]
                i_arr = np.array(inds[0])[pidx]
                by_task_rprob[task][l] += p_arr.sum(axis=0)
                for e_idx in range(32):
                    by_task_rfreq[task][l][e_idx] += (i_arr == e_idx).sum()
            h = h_mid + f
            mx.eval(h, o_in, ff_in)
            h_sub = np.array(h[0].astype(mx.float32))[pidx]
            oi_sub = np.array(o_in[0].astype(mx.float32))[pidx]
            fi_sub = np.array(ff_in[0].astype(mx.float32))[pidx]
            by_task_h[task][l] += h_sub.sum(axis=0)
            by_task_opin[task][l] += oi_sub.sum(axis=0)
            by_task_ffin[task][l] += fi_sub.sum(axis=0)
            if collect_cov:
                cov_opin[l] += oi_sub.T @ oi_sub
                cov_ffin[l] += fi_sub.T @ fi_sub

    out = {
        "counts": dict(by_task_cnt),
        "h_mean": {t: np.stack([v / max(by_task_cnt[t], 1) for v in by_task_h[t]]) for t in by_task_cnt},
        "opin_mean": {t: np.stack([v / max(by_task_cnt[t], 1) for v in by_task_opin[t]]) for t in by_task_cnt},
        "ffin_mean": {t: np.stack([v / max(by_task_cnt[t], 1) for v in by_task_ffin[t]]) for t in by_task_cnt},
        "head_mean": {t: {l: v / max(by_task_cnt[t], 1) for l, v in by_task_head[t].items()} for t in by_task_cnt},
        "rfreq_mean": {t: {l: v / max(by_task_cnt[t], 1) for l, v in by_task_rfreq[t].items()} for t in by_task_cnt},
        "rprob_mean": {t: {l: v / max(by_task_cnt[t], 1) for l, v in by_task_rprob[t].items()} for t in by_task_cnt},
    }
    if collect_cov:
        out["cov_opin"] = np.stack([c / max(tot_cov, 1) for c in cov_opin]).astype(np.float32)
        out["cov_ffin"] = np.stack([c / max(tot_cov, 1) for c in cov_ffin]).astype(np.float32)
    return out


def run_probe(model_path, dev_jsons, out_npz, out_json):
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(model_path)
    dev_items = {it["id"]: it for it in build_split("dev")}
    end_think_id = tok.encode("</think>", add_special_tokens=False)[0]

    seen_good, seen_bad = set(), set()
    good_seqs, good_pos, good_tasks = [], [], []
    bad_seqs, bad_pos, bad_tasks = [], [], []
    pres_seqs, pres_pos, pres_tasks = [], [], []

    for jp in dev_jsons:
        recs = json.load(open(jp))["records"]
        for rec in recs:
            it = dev_items[rec["id"]]
            p_txt = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
            p_toks = tok.encode(p_txt, add_special_tokens=False)
            r_toks = tok.encode(rec["response"], add_special_tokens=False)
            key = (rec["id"], rec["response"][:120])
            if rec["closed_think"] and rec["correct"]:
                if key in seen_good:
                    continue
                seen_good.add(key)
                full = p_toks + r_toks[: min(len(r_toks), 520)]
                pts = list(range(len(p_toks) + 8, len(full), 6))
                if pts:
                    good_seqs.append(full)
                    good_pos.append(pts)
                    good_tasks.append(rec["task"])
                    if len(pres_seqs) < 56:
                        pres_seqs.append(full)
                        pres_pos.append(list(range(len(p_toks) + 4, len(full), 4)))
                        pres_tasks.append(rec["task"])
            elif rec["closed_think"] and not rec["correct"]:
                if key in seen_bad:
                    continue
                seen_bad.add(key)
                full = p_toks + r_toks[: min(len(r_toks), 520)]
                pts = list(range(len(p_toks) + 8, len(full), 4))
                if pts:
                    bad_seqs.append(full)
                    bad_pos.append(pts)
                    bad_tasks.append(rec["task"])

    print(f"Probing good={len(good_seqs)} bad={len(bad_seqs)} pres={len(pres_seqs)}", flush=True)
    st_good = forward_stats(model, good_seqs[:64], good_pos[:64], good_tasks[:64], collect_cov=True)
    st_bad = forward_stats(model, bad_seqs[:48], bad_pos[:48], bad_tasks[:48], collect_cov=False)

    shared_tasks = sorted(set(st_good["counts"].keys()) & set(st_bad["counts"].keys()))
    h_diff = np.mean([st_good["h_mean"][t] - st_bad["h_mean"][t] for t in shared_tasks], axis=0)
    opin_diff = np.mean([st_good["opin_mean"][t] - st_bad["opin_mean"][t] for t in shared_tasks], axis=0)
    ffin_diff = np.mean([st_good["ffin_mean"][t] - st_bad["ffin_mean"][t] for t in shared_tasks], axis=0)
    u_good = h_diff / (np.linalg.norm(h_diff, axis=1, keepdims=True) + 1e-8)

    head_scores = []
    attn_layers = sorted(st_good["head_mean"][shared_tasks[0]].keys())
    for l in attn_layers:
        for hd in range(32):
            dv = np.mean([st_good["head_mean"][t][l][hd] - st_bad["head_mean"][t][l][hd] for t in shared_tasks], axis=0)
            score = float(np.dot(dv, u_good[l]))
            head_scores.append({"layer": l, "head": hd, "good_write": round(score, 5), "dv_norm": round(float(np.linalg.norm(dv)), 5)})
    head_scores.sort(key=lambda x: -x["good_write"])

    exp_scores = []
    for l in range(2, 24):
        df = np.mean([st_good["rfreq_mean"][t][l] - st_bad["rfreq_mean"][t][l] for t in shared_tasks], axis=0)
        dp = np.mean([st_good["rprob_mean"][t][l] - st_bad["rprob_mean"][t][l] for t in shared_tasks], axis=0)
        for e in range(32):
            exp_scores.append({"layer": l, "expert": e, "df_good": round(float(df[e]), 4), "dp_good": round(float(dp[e]), 4)})
    exp_scores.sort(key=lambda x: -x["df_good"])

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez(
        out_npz,
        u_good=u_good.astype(np.float32),
        h_diff=h_diff.astype(np.float32),
        opin_diff=opin_diff.astype(np.float32),
        ffin_diff=ffin_diff.astype(np.float32),
        cov_opin=st_good["cov_opin"],
        cov_ffin=st_good["cov_ffin"],
    )
    rep = {
        "shared_tasks": shared_tasks,
        "good_counts": st_good["counts"],
        "bad_counts": st_bad["counts"],
        "layer_sep_norm": [round(float(np.linalg.norm(h_diff[l])), 4) for l in range(24)],
        "top20_good_heads": head_scores[:20],
        "top20_bad_heads": head_scores[-20:][::-1],
        "all_heads": head_scores,
        "top20_good_experts": exp_scores[:20],
        "top20_bad_experts": exp_scores[-20:][::-1],
        "all_experts": exp_scores,
    }
    with open(out_json, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({
        "shared_tasks": shared_tasks,
        "good_counts": st_good["counts"],
        "bad_counts": st_bad["counts"],
        "top10_good_heads": head_scores[:10],
        "top10_bad_heads": head_scores[-10:][::-1],
        "top10_good_experts": exp_scores[:10],
        "top10_bad_experts": exp_scores[-10:][::-1],
    }, indent=2))


def alphaedit_project(cov, vec, lam_rel=0.05):
    c = cov.astype(np.float64)
    v = vec.astype(np.float64)
    tr = float(np.trace(c)) / c.shape[0]
    reg = lam_rel * max(tr, 1e-6)
    sol = np.linalg.solve(c + reg * np.eye(c.shape[0]), v)
    n = np.linalg.norm(sol)
    if n > 1e-12:
        sol = sol / n
    if np.dot(sol, v) < 0:
        sol = -sol
    return sol.astype(np.float32)


def run_sweep(model_path, probe_npz, probe_json, pivot_npz, base_patch, out_dir, candidates, max_tokens=1024, batch_size=32):
    os.makedirs(out_dir, exist_ok=True)
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(model_path)
    base_params = dict(tree_flatten(model.parameters()))
    extra_base = mx.load(base_patch) if base_patch else {}
    pd = np.load(probe_npz)
    pj = json.load(open(probe_json))
    pv = np.load(pivot_npz) if pivot_npz else None

    items = build_split("dev")
    prompts_ids = [
        tok.encode(
            tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )
        for it in items
    ]

    def build_edits(name):
        edits = dict(extra_base)

        def get_np(k):
            return np.array((edits[k] if k in edits else base_params[k]).astype(mx.float32))

        def set_arr(k, arr):
            edits[k] = mx.array(arr).astype(base_params[k].dtype)

        if name.startswith("ae_gqa_heads_"):
            eps = float(name.split("_")[-1]) / 100.0
            good_h = pj["top20_good_heads"][:12]
            bad_h = pj["top20_bad_heads"][:12]
            by_l = defaultdict(list)
            for h in good_h:
                by_l[h["layer"]].append((h["head"], 1.0 + eps))
            for h in bad_h:
                by_l[h["layer"]].append((h["head"], 1.0 - eps))
            for l, specs in by_l.items():
                k = f"model.layers.{l}.self_attn.out_proj.weight"
                w = get_np(k).copy()
                for hd, sc in specs:
                    w[:, hd * 64 : (hd + 1) * 64] *= sc
                set_arr(k, w)
        elif name.startswith("ae_cw_conv_"):
            beta = float(name.split("_")[-1]) / 10.0
            for l in [17, 19, 20, 22, 23]:
                k = f"model.layers.{l}.conv.out_proj.weight"
                w = get_np(k).copy()
                u = pd["u_good"][l]
                v_proj = alphaedit_project(pd["cov_opin"][l], pd["opin_diff"][l], lam_rel=0.05)
                w += beta * np.outer(u, v_proj)
                set_arr(k, w)
        elif name.startswith("ae_pivot_ns_"):
            beta = float(name.split("_")[-1]) / 10.0
            for l in [19, 20, 22]:
                k = f"model.layers.{l}.conv.out_proj.weight"
                w = get_np(k).copy()
                u = pv["u_pivot"][l]
                d_in = pv["op_in_doubt"][l] - pv["op_in_early"][l]
                v_ns = alphaedit_project(pd["cov_opin"][l], d_in, lam_rel=0.02)
                w -= beta * np.outer(u, v_ns)
                set_arr(k, w)
        elif name.startswith("ae_moe_cw_"):
            gamma = float(name.split("_")[-1]) / 10.0
            by_l_g = defaultdict(list)
            by_l_b = defaultdict(list)
            for ex in pj["all_experts"]:
                if ex["df_good"] > 0.04:
                    by_l_g[ex["layer"]].append(ex)
                elif ex["df_good"] < -0.04:
                    by_l_b[ex["layer"]].append(ex)
            for l in range(14, 24):
                k = f"model.layers.{l}.feed_forward.gate.weight"
                w = get_np(k).copy()
                v_ns = alphaedit_project(pd["cov_ffin"][l], -pd["ffin_diff"][l], lam_rel=0.05)
                rn = float(np.mean(np.linalg.norm(w, axis=1)))
                for ex in sorted(by_l_g[l], key=lambda x: -x["df_good"])[:2]:
                    w[ex["expert"]] += (gamma * rn) * v_ns
                for ex in sorted(by_l_b[l], key=lambda x: x["df_good"])[:2]:
                    w[ex["expert"]] -= (gamma * rn) * v_ns
                set_arr(k, w)
        else:
            raise ValueError(f"Unknown candidate {name}")
        return edits

    rows = []
    for name in candidates:
        t0 = time.time()
        edits = build_edits(name)
        bt = time.time() - t0
        restore = [(k, base_params[k]) for k in edits.keys()]
        model.load_weights(list(edits.items()), strict=False)
        mx.eval(model.parameters())
        summary, records = eval_in_memory(model, tok, items, prompts_ids, max_tokens, batch_size)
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
        rows.append(row)
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump({"candidate": name, "base_patch": base_patch, "summary": summary, "records": records}, f, indent=2)
        print(json.dumps(row), flush=True)

    with open(os.path.join(out_dir, "ae_summary.json"), "w") as f:
        json.dump(rows, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "sweep"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev-jsons", nargs="+", default=[])
    ap.add_argument("--probe-npz", required=True)
    ap.add_argument("--probe-json", required=True)
    ap.add_argument("--pivot-npz", default=None)
    ap.add_argument("--base-patch", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--candidates", nargs="+", default=[])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    if args.mode == "probe":
        run_probe(args.model, args.dev_jsons, args.probe_npz, args.probe_json)
    else:
        run_sweep(args.model, args.probe_npz, args.probe_json, args.pivot_npz, args.base_patch, args.out_dir, args.candidates, args.max_tokens, args.batch_size)


if __name__ == "__main__":
    main()
