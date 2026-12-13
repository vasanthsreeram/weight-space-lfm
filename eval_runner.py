#!/usr/bin/env python3
import argparse
import json
import os
import time
from collections import defaultdict
from eval_datasets import build_split, grade_item, strip_thinking


def patch_mlx_lfm2_moe():
    import mlx.core as mx
    from mlx_lm.models import lfm2_moe

    def fixed_moe_call(self, x):
        logits = self.gate(x).astype(mx.float32)
        probs = mx.sigmoid(logits)
        scores_for_routing = probs + self.expert_bias if self.use_expert_bias else probs
        k = self.top_k
        inds = mx.argpartition(scores_for_routing, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(probs, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-6)
        scores = scores.astype(x.dtype)
        y = self.switch_mlp(x, inds)
        return (y * scores[..., None]).sum(axis=-2)

    lfm2_moe.Lfm2MoeSparseMoeBlock.__call__ = fixed_moe_call


def apply_mlx_patch(model, patch_path):
    import mlx.core as mx
    if not patch_path:
        return
    edits = mx.load(patch_path)
    flat = dict(model.parameters())
    updates = []
    for k, v in edits.items():
        updates.append((k, v))
    model.load_weights(updates, strict=False)
    mx.eval(model.parameters())


def run_lfm25_mlx(model_path, items, max_tokens, batch_size, patch_path=None):
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler
    patch_mlx_lfm2_moe()
    model, tok = mlx_lm.load(model_path)
    if patch_path:
        apply_mlx_patch(model, patch_path)
    prompts_ids = []
    for it in items:
        p = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        prompts_ids.append(tok.encode(p, add_special_tokens=False))
    sampler = make_sampler(temp=0.0)
    t0 = time.time()
    res = mlx_lm.batch_generate(model, tok, prompts_ids, max_tokens=max_tokens, sampler=sampler, completion_batch_size=batch_size)
    outputs = list(res.texts)
    out_lens = [len(tok.encode(txt, add_special_tokens=False)) for txt in outputs]
    elapsed = time.time() - t0
    del model
    mx.clear_cache()
    return outputs, out_lens, elapsed


def run_lfm3_torch(model_path, items, max_tokens, batch_size, enable_thinking=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, trust_remote_code=True).to("mps").eval()
    orig_fwd = model.forward

    def wrapped_fwd(*args, **kwargs):
        if kwargs.get("past_key_values") is None and "cache" in kwargs:
            kwargs["past_key_values"] = kwargs.pop("cache")
        return orig_fwd(*args, **kwargs)

    model.forward = wrapped_fwd
    prompts = []
    for it in items:
        p = tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompts.append(p)
    outputs = []
    out_lens = []
    t0 = time.time()
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        inp = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("mps")
        in_len = inp["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=max_tokens, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
        for j in range(gen.shape[0]):
            toks = gen[j, in_len:].tolist()
            if tok.eos_token_id in toks:
                toks = toks[: toks.index(tok.eos_token_id)]
            raw = tok.decode(toks, skip_special_tokens=False)
            if enable_thinking:
                raw = "<think>" + raw
            outputs.append(raw)
            out_lens.append(len(toks))
    elapsed = time.time() - t0
    del model
    torch.mps.empty_cache()
    return outputs, out_lens, elapsed


def summarize(items, outputs, out_lens, max_tokens, elapsed):
    by_task = defaultdict(lambda: {"n": 0, "correct": 0, "closed": 0, "hit_max": 0, "toks": 0})
    records = []
    for it, resp, ntok in zip(items, outputs, out_lens):
        ok = grade_item(it, resp)
        final, closed = strip_thinking(resp)
        hit_max = ntok >= max_tokens - 2
        st = by_task[it["task"]]
        st["n"] += 1
        st["correct"] += int(ok)
        st["closed"] += int(closed)
        st["hit_max"] += int(hit_max)
        st["toks"] += ntok
        records.append({
            "id": it["id"],
            "task": it["task"],
            "correct": ok,
            "closed_think": closed,
            "hit_max_tokens": hit_max,
            "output_tokens": ntok,
            "response": resp,
            "final": final[:500],
        })
    summary = {"elapsed_s": round(elapsed, 2), "tasks": {}}
    tot_n = tot_c = tot_closed = tot_hit = tot_toks = 0
    for t, st in sorted(by_task.items()):
        summary["tasks"][t] = {
            "n": st["n"],
            "correct": st["correct"],
            "acc": round(100.0 * st["correct"] / st["n"], 2),
            "closed_pct": round(100.0 * st["closed"] / st["n"], 2),
            "hit_max_pct": round(100.0 * st["hit_max"] / st["n"], 2),
            "mean_tokens": round(st["toks"] / st["n"], 1),
        }
        tot_n += st["n"]
        tot_c += st["correct"]
        tot_closed += st["closed"]
        tot_hit += st["hit_max"]
        tot_toks += st["toks"]
    summary["overall"] = {
        "n": tot_n,
        "correct": tot_c,
        "acc": round(100.0 * tot_c / tot_n, 2),
        "closed_pct": round(100.0 * tot_closed / tot_n, 2),
        "hit_max_pct": round(100.0 * tot_hit / tot_n, 2),
        "mean_tokens": round(tot_toks / tot_n, 1),
    }
    return summary, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["lfm25_mlx", "lfm3_torch"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patch", default=None)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = build_split(args.split)
    if args.backend == "lfm25_mlx":
        outputs, out_lens, elapsed = run_lfm25_mlx(args.model, items, args.max_tokens, args.batch_size, args.patch)
    else:
        outputs, out_lens, elapsed = run_lfm3_torch(args.model, items, args.max_tokens, args.batch_size, enable_thinking=not args.no_think)
    summary, records = summarize(items, outputs, out_lens, args.max_tokens, elapsed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": vars(args), "summary": summary, "records": records}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
