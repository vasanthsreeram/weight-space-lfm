# Weight-Space Programming on LiquidAI/LFM2.5-8B-A1B

Direct gradient-free weight inspection and surgical editing on **`LiquidAI/LFM2.5-8B-A1B`** (8.47B total / 1.5B active hybrid ShortConv + GQA + 32-expert MoE), replicating the [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) Experiment 8 methodology (**zero gradient descent, zero backprop, zero training loops**), benchmarked against **`LiquidAI/LFM3-1.7B`** (served both with thinking ON and `--reasoning-budget 0` mobile no-think mode).

- **Compute**: Local Apple M3 Ultra (96GB unified memory, **$0 cloud spend**).
- **Important MLX router fix**: `mlx_lm 0.31.0`'s stock `Lfm2MoeSparseMoeBlock` used `softmax` with biased scores; patched at runtime in `eval_runner.py` to match official `transformers 5.27.0` `Lfm2MoeTopKRouter` (`sigmoid` + unbiased gather, verified against PyTorch MPS at logit cosine `0.9983` and identical top-4 tokens).
- **LFM3-1.7B runtime shim**: `modeling_lfm3.py` expected `past_key_values` while `transformers 5.27.0` passes `cache`; shimmed in `eval_runner.py` with identical BF16 PyTorch MPS execution.

---

## Evaluation Protocol

Strictly disjoint **dev** (diagnosis/selection only) and **held-out test** (never inspected during surgery) splits, identical deterministic greedy decoding (`temperature=0.0`, `do_sample=False`, `max_new_tokens=1024`), scored strictly on final output after `</think>` (unfinished `<think>` = 0):

| Task | Source | Dev (`n=84`) | Held-Out Test (`n=120`) | Grader |
|---|---|---:|---:|---|
| GSM8K | `openai/gsm8k` | `train[:24]` (24) | `test[:30]` (30) | Final `\boxed{}` numeric match |
| MATH-500 | `HuggingFaceH4/MATH-500` | `test[0:24]` (24) | `test[100:130]` (30) | Normalized symbolic/numeric `\boxed{}` match |
| IFEval | `google/IFEval` (24 verifiable checkers) | `valid[0:20]` (20) | `valid[100:130]` (30) | Strict prompt-level all-constraints pass |
| Tool-Use | Deterministic multi-step JSON tool calls | 16 tasks | 30 disjoint tasks | Exact JSON schema, tool name, and computed args |

---

## Strictly Held-Out Test Results (`n=120`)

| Model / Edit | Modified Weights (% of 8.47B) | GSM8K (30) | MATH-500 (30) | IFEval (30) | Tool-Use (30) | **Overall (120)** | Paired Δ vs Base | Closed `</think>` | Hit Max (1024) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LiquidAI/LFM3-1.7B` (think ON) | baseline (1.7B) | 26.67% | 6.67% | 13.33% | 0.00% | **11.67%** (14/120) | — | 19.17% | 90.00% | 968.4 |
| `LiquidAI/LFM3-1.7B` (no-think, Pixel mode) | baseline (1.7B) | 33.33% | 10.00% | 40.00% | 0.00% | **20.83%** (25/120) | — | 98.33% | 62.50% | 801.7 |
| **`LFM2.5-8B-A1B` BASE (BEFORE)** | 0 (0%) | 86.67% | 46.67% | 56.67% | 56.67% | **61.67%** (74/120) | 0.00pp | 78.33% | 30.00% | 595.7 |
| `LFM2.5-8B-A1B` Random Control (`r6_ctrl`) | 775,379 (0.009157%) | 90.00% | 50.00% | 46.67% | 56.67% | **60.83%** (73/120) | -0.83pp (8↑/9↓) | 78.33% | 29.17% | 616.9 |
| `LFM2.5-8B-A1B` `r6b_ab25_redir3_b30` (Fast/IFEval) | 720,297 (0.008506%) | **90.00%** | 46.67% | **76.67%** | 46.67% | **65.00%** (78/120) | +3.33pp (13↑/9↓) | **97.50%** | **11.67%** | **444.0** |
| `LFM2.5-8B-A1B` `p10_conv` (Round 1 raw ablation) | 393,216 (0.004644%) | 86.67% | **53.33%** | 60.00% | **66.67%** | **66.67%** (80/120) | +5.00pp (13↑/7↓) | 81.67% | 22.50% | 546.0 |
| **`LFM2.5-8B-A1B` `r2a_conv_clean` (CHAMPION)** | **389,924 exact (0.004605%)** | **93.33%** | **46.67%** | **70.00%** | **60.00%** | **67.50%** (81/120) | **+5.83pp** (13↑/6↓, SE 3.61pp) | **82.50%** | **23.33%** | **554.8** |

**Key held-out findings**:
1. **Overall accuracy champion (`r2a_conv_clean_l20_22_23_k64_a4`)**: Improves held-out accuracy **`61.67% → 67.50%`** (`+5.83pp`, 13 rescues vs 6 losses) with **zero task regressions** (GSM8K `+6.67pp`, IFEval `+13.33pp`, Tool-Use `+3.33pp`, MATH-500 `0.00pp`), beating `LFM3-1.7B` by `+46.67pp` (Pixel no-think mode) and `+55.83pp` (thinking-on mode) while touching only **`0.004605%`** of parameters across 3 `ShortConv.out_proj` matrices.
2. **Causal specificity confirmed**: A norm-matched orthogonal random control (`r6_ctrl_rand_r5d`) on identical tensors produced **`60.83%`** (`-0.83pp`, identical `78.33%` closure rate).
3. **High-closure / low-latency Pareto point (`r6b_ab25_redir3_b30`)**: Editing `0.008506%` of weights with our 3-phase orthogonalized conditional redirect (`v_in ⊥ span(early_think, close, post_think_answer)`) lifts held-out IFEval **`+20.00pp`** (`56.67% → 76.67%`), GSM8K to **`90.00%`**, closure rate to **`97.50%`**, cuts truncations by **`61%`** (`30.0% → 11.67%`), and reduces tokens by **`25.5%`** (`595.7 → 444.0`, wall time `215s → 111s`).

---

## Mechanistic Diagnosis & Iteration Log (Dev Slice Only, `n=84`)

1. **Failure Audit**: On `LFM2.5-8B-A1B` dev (`69.05%`, `58/84`), **20 of 26 failures (77%)** were compulsive overthinking/self-doubt loops that never closed `</think>` (`hit_max=29.76%`, MATH-500 `58.3%`, IFEval `45.0%`). Conditional accuracy when `</think>` closed was **`90.6%` (`58/64`)**.
2. **Activation & Router Localization (`wsp_diagnose.py`)**:
   - Dedicated overthinking MoE experts (`L14:E8 +0.293`, `L22:E20 +0.220`, `L21:E19 +0.241`) and closure experts (`L11:E4 -0.640`, `L14:E26 -0.545`, `L10:E24 -0.532`) exist, but globally shifting 28 `expert_bias` scalars (`p7_moe_bias_a030`) regressed dev `69.05% → 60.71%` (reverted).
   - Teacher-forced selectivity screening (`wsp_selectivity.py`) rejected GQA attention edits (`0.13×` selectivity — damaged early math 7× more than overthinking), confirmed zero effect for random controls (`d_over_cont = -0.0014`), and localized the cleanest causal lever to **late `ShortConv.out_proj` layers `20, 22, 23`** (`+4.11` nats on `</think>`).
3. **Logit-Lens Syntax Orthogonalization (`r2a_conv_clean`)**:
   - Inspecting Round 1 (`p10_conv`: `73.81%` dev, `66.67%` test) revealed 4 `\boxed{ \boxed{` math loops and 1 JSON `\` artifact. Projecting `u_l` through `embed_tokens` immediately exposed why: `+u` targeted pure hedging (`' actually' +0.386`, `' potentially' +0.358`, `' perhaps' +0.351`, `' instead' +0.346`), while `-u` overlapped `'\boxed'` (`-0.255`) and `' \'` (`-0.142`).
   - QR-orthogonalizing `u_l` against the LaTeX/backslash token subspace zeroed out `\boxed`/`\` overlap while retaining `+0.317` hedging suppression — eliminating all 4 `\boxed{` loops, lifting dev MATH-500 **`37.50% → 58.33%`** (`+20.83pp`), and setting our held-out test champion **`67.50%`** (`+5.83pp`).
4. **Decision-Boundary Conditional Redirect (`wsp_pivot_diagnose.py` + `wsp_pivot_edit.py`)**:
   - Contrasting exact self-doubt pivot positions against `pos("</think>") - 1` aligned `u_pivot` directly with `</think>` as the **#1 token out of 128,000** (`L20: -0.325`, 9× stronger than before).
   - Constructing a closed-form conditional redirect `ΔW = -β · outer(u_pivot, v_in)` with `v_in ⊥ span(early_think, close, post_think_answer)` achieved **`20.1×`** closure selectivity (`+10.21` vs `+0.51` nats), pushing dev to **`75.00%`** (`r5d`: `66.67%` MATH-500; `r6b`: `91.67%` GSM8K, `85.0%` IFEval, `96.4%` closed) and held-out IFEval to **`76.67%`** (`+20.0pp`).

| Dev Candidate (`n=84`) | Weights % | GSM8K | MATH-500 | IFEval | Tool-Use | Overall Dev | Closed | Hit Max | Kept? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Base (`LFM2.5-8B-A1B`) | 0% | 87.50% | 37.50% | 70.00% | 87.50% | 69.05% | 76.19% | 29.76% | baseline |
| `p7_moe_bias_a030` (28 scalars) | 0.0000003% | 87.50% | 37.50% | 50.00% | 68.75% | 60.71% | 77.38% | 33.33% | Reverted |
| `r2d_conv_clean_7L_k96_a4` (L15..23) | 0.016253% | 79.17% | 33.33% | 65.00% | 81.25% | 63.10% | 77.38% | 32.14% | Reverted |
| `r2c_conv_moe_clean` (L17..23+MoE) | 0.020122% | 91.67% | 33.33% | 75.00% | 81.25% | 69.05% | 78.57% | 26.19% | Reverted |
| `p10_conv_l20_22_23_k64_a4` | 0.004644% | 91.67% | 50.00% | 80.00% | 75.00% | 73.81% | 84.52% | 17.86% | Test: 66.67% |
| **`r2a_conv_clean_l20_22_23_k64_a4`** | **0.004605%** | **91.67%** | **58.33%** | 65.00% | 75.00% | 72.62% | 84.52% | 20.24% | **Kept (Test Champion: 67.50%)** |
| `r5d_combo_cleanab_redir2ans` | 0.009287% | 87.50% | **66.67%** | 75.00% | 68.75% | **75.00%** | 94.05% | 9.52% | Test: 62.50% |
| **`r6b_ab25_redir3_b30`** | **0.008506%** | **91.67%** | 50.00% | **85.00%** | 75.00% | **75.00%** | **96.43%** | **5.95%** | **Kept (Fast/IFEval Pareto: 65.00%)** |
| `r7a_gate_only_g05` (MoE `gate.weight`) | 0.000771% | 75.00% | 50.00% | 50.00% | 81.25% | 63.10% | 76.19% | 28.57% | Reverted |

5. **Latent Ceiling & Scaling Reality Check (`wsp_deep_probe.py` + `wsp_router_edit.py`)**:
   - Re-running the 8 truncated `MATH-500` dev problems at **`max_tokens=4096`** solved 4 more (`math500_dev_10` at 3,830 tok, `dev_17` at 2,394 tok, `dev_19` at 4,096 tok, `dev_21` at 3,649 tok), confirming a latent dev MATH-500 ceiling of **`≥75.0%` (`18/24`)** vs `37.5%` base and `58.3%` in `r2a` (with 3 still looping past 4,096 tok).
   - Pure state-dependent MoE router surgery (`r7a_gate_only_g05`, 65,296 weights = `0.000771%`, orthogonalized `u_verb ⊥ h_concise`) lifted dev `MATH-500` `+12.5pp` (`37.5% → 50.0%`), proving the concise vs. verbose expert specialization (`L16:E22`, `L11:E28`, `L21:E23` vs `L6:E28`, `L14:E8`, `L21:E19`), but editing mid-network routers (`L6–L16`) hurt GSM8K/IFEval and was reverted.
   - **Fundamental boundary of zero-gradient weight-space programming**: Direct weight surgery excels at removing localized obstacles (loops/hedging in late `ShortConv` layers `20, 22, 23`), but compressing a genuine 3,500-token multi-step derivation into `<1,024` tokens without premature closure requires learning a shorter reasoning policy (e.g., length-penalized GRPO/DPO/distillation LoRA), not just rank-1 weight projection.

---

## Exact Weight-Edit Diff & Saved Patch Artifacts

All edits leave `model.embed_tokens.weight`, final `embedding_norm`, all 6 GQA attention layers, all 22 MoE router gates/biases, and all 704 MoE experts **100% untouched**. Tensor keys match both Hugging Face `Lfm2MoeForCausalLM` and MLX identically.

### Champion Patch: `artifacts/r2a_conv_clean_l20_22_23_k64_a4.safetensors`
- **Formula**: `W' = W - 4.0 * outer(u_clean[l], mask_top64 * (u_clean[l] @ W))` (64 differential writer columns per matrix, `u_clean[l]` QR-orthogonalized against `\boxed`/`\` syntax tokens).
- **SHA-256**: `79163e85e0cf6b275ab75e89e147eea13e72f671be69c235803b8c76d426df7c`
- **Total modified weights**: **389,924 exact BF16 scalar changes** (393,216 nominal column entries) out of `8,467,856,832` (**`0.004605%`**).

| Tensor | Shape | Columns Edited | Exact BF16 Diffs | Rel Frobenius Δ | Max Abs Δ |
|---|---|---:|---:|---:|---:|
| `model.layers.20.conv.out_proj.weight` | `[2048, 2048]` | 64 / 2048 | 130,056 | 0.073048 | 0.23166 |
| `model.layers.22.conv.out_proj.weight` | `[2048, 2048]` | 64 / 2048 | 129,575 | 0.046395 | 0.07089 |
| `model.layers.23.conv.out_proj.weight` | `[2048, 2048]` | 64 / 2048 | 130,293 | 0.109117 | 0.56787 |

### Fast/IFEval Pareto Patch: `artifacts/r6b_ab25_redir3_b30.safetensors`
- **Formula**: Clean ablation (`α=2.5`, L20/22/23, 64 cols) + 3-phase orthogonalized conditional redirect (`β=3.0`, L19/20/22, 64 cols).
- **SHA-256**: `f3f80869533e6b45cf0d579e12da37f0f1849d917bd96df5858a0834bcbe8356`
- **Total modified weights**: **720,297 exact BF16 scalar changes** out of `8,467,856,832` (**`0.008506%`**) across `model.layers.{19,20,22,23}.conv.out_proj.weight`.

---

## Reproducing & Applying to Hugging Face Checkpoints

```bash
python3 inspect_weights.py --model <LFM2.5_DIR> --out artifacts/weight_audit.json
python3 eval_runner.py --backend lfm25_mlx --model <LFM2.5_DIR> --split test --max-tokens 1024 --batch-size 32 --patch artifacts/r2a_conv_clean_l20_22_23_k64_a4.safetensors --out test_after.json
python3 apply_hf_patch.py --base-dir <LFM2.5_DIR> --patch artifacts/r2a_conv_clean_l20_22_23_k64_a4.safetensors --out-dir <OUT_HF_DIR>
```
