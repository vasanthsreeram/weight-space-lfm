# Weight-Space Surgery on LiquidAI/LFM2.5-8B-A1B

![Weight-space surgery illustration](artifacts/brain_surgery_hero.jpg)

Direct gradient-free weight inspection and surgical editing on **`LiquidAI/LFM2.5-8B-A1B`** (8.47B total / 1.5B active hybrid ShortConv + GQA + 32-expert MoE) — **zero gradient descent, zero backpropagation, zero fine-tuning loops** — inspired by Takehi, Teoh, Zhang & Khattab's [*Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (MIT CSAIL), then stress-tested against **6 alternative global/structural weight-space strategies** across 14 experimental rounds (35+ evaluated weight edits) on a single Apple M3 Ultra (**$0 cloud spend**).

- **Research Write-Up:** [vas.sh/research/weight-space-surgery](https://vas.sh/research/weight-space-surgery)
- **Drop-In Hugging Face Weights + Patches:** [vasanth009/LFM2.5-8B-A1B-weight-surgery](https://huggingface.co/vasanth009/LFM2.5-8B-A1B-weight-surgery)
- **Important MLX router fix:** `mlx_lm 0.31.0`'s stock `Lfm2MoeSparseMoeBlock` used `softmax` with biased scores; patched at runtime in [eval_runner.py](eval_runner.py) to match official `transformers 5.27.0` `Lfm2MoeTopKRouter` (`sigmoid` + unbiased gather, verified against PyTorch MPS at logit cosine `0.9983` and identical top-4 tokens).
- **LFM3-1.7B runtime shim:** `modeling_lfm3.py` expected `past_key_values` while `transformers 5.27.0` passes `cache`; shimmed in [eval_runner.py](eval_runner.py) with identical BF16 PyTorch MPS execution.

---

## Evaluation Protocol

Strictly disjoint **dev** (diagnosis & selection only, `n = 84`) and **held-out test** (never inspected during surgery, `n = 120`) splits, identical deterministic greedy decoding (`temperature = 0.0`, `do_sample = False`, `max_new_tokens = 1024`), scored strictly on final output after `</think>` (unfinished `<think>` = 0):

| Task | Source | Dev (`n=84`) | Held-Out Test (`n=120`) | Grader |
|---|---|---:|---:|---|
| GSM8K | `openai/gsm8k` | `train[:24]` (24) | `test[:30]` (30) | Final `\boxed{}` numeric match |
| MATH-500 | `HuggingFaceH4/MATH-500` | `test[0:24]` (24) | `test[100:130]` (30) | Normalized symbolic/numeric `\boxed{}` match |
| IFEval | `google/IFEval` (24 verifiable checkers) | `valid[0:20]` (20) | `valid[100:130]` (30) | Strict prompt-level all-constraints pass |
| Tool-Use | Deterministic multi-step JSON tool calls | 16 tasks | 30 disjoint tasks | Exact JSON schema, tool name, and computed args |

---

## Strictly Held-Out Test Results (`n = 120`)

| Model / Edit | Modified Weights (% of 8.47B) | GSM8K (30) | MATH-500 (30) | IFEval (30) | Tool-Use (30) | **Overall (120)** | Δ vs Base | Closed `</think>` | Hit Max (1024) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LiquidAI/LFM3-1.7B` (think ON) | baseline (1.7B) | 26.67% | 6.67% | 13.33% | 0.00% | **11.67%** (14/120) | — | 19.17% | 90.00% | 968.4 |
| `LiquidAI/LFM3-1.7B` (no-think, Pixel mode) | baseline (1.7B) | 33.33% | 10.00% | 40.00% | 0.00% | **20.83%** (25/120) | — | 98.33% | 62.50% | 801.7 |
| **`LFM2.5-8B-A1B` BASE (BEFORE)** | 0 (0%) | 86.67% | 46.67% | 56.67% | 56.67% | **61.67%** (74/120) | 0.00pp | 78.33% | 30.00% | 595.7 |
| Norm-Matched Random Control (`r6_ctrl`) | 775,379 (0.009157%) | 90.00% | 50.00% | 46.67% | 56.67% | **60.83%** (73/120) | -0.83pp | 78.33% | 29.17% | 616.9 |
| `wise_m05_only` (`0.95·Post + 0.05·Base`, 0 dev data) | ~96.9% (non-embed) | 90.00% | 43.33% | 50.00% | **66.67%** | **62.50%** (75/120) | +0.83pp | 79.17% | 29.17% | 587.7 |
| `combo_m05_r2a100` (`WiSE-FT 95/5 + 1.0× r2a`) | ~96.9% | 86.67% | 43.33% | 63.33% | 56.67% | **62.50%** (75/120) | +0.83pp | 83.33% | 24.17% | 524.5 |
| `r6b_ab25_redir3_b30` (Fast / High-IFEval) | 720,297 (0.008506%) | 90.00% | 46.67% | **76.67%** | 46.67% | **65.00%** (78/120) | +3.33pp | **97.50%** | **11.67%** | **444.0** |
| `p10_conv` (Round 1 raw ablation) | 393,216 (0.004644%) | 86.67% | **53.33%** | 60.00% | **66.67%** | **66.67%** (80/120) | +5.00pp | 81.67% | 22.50% | 546.0 |
| `combo_m05_r6b060` (`WiSE-FT 95/5 + 0.6× r6b`) | ~96.9% | 90.00% | **50.00%** | **76.67%** | 53.33% | **67.50%** (81/120) | **+5.83pp** | 85.00% | 20.00% | 524.7 |
| **`r2a_conv_clean` (CHAMPION — 3 matrices)** | **389,924 exact (0.004605%)** | **93.33%** | **46.67%** | **70.00%** | **60.00%** | **67.50%** (81/120) | **+5.83pp** (13↑/6↓, SE 3.61pp) | **82.50%** | **23.33%** | **554.8** |

**Key held-out findings:**
1. **Surgical champion (`r2a_conv_clean_l20_22_23_k64_a4`)**: Improves held-out accuracy **`61.67% → 67.50%`** (`+5.83pp`, 13 rescues vs 6 losses) with **zero task regressions** (GSM8K `+6.67pp`, IFEval `+13.33pp`, Tool-Use `+3.33pp`, MATH-500 `0.00pp`), beating `LFM3-1.7B` by `3.2×–5.8×` while editing just **`0.004605%`** of parameters across 3 `ShortConv.out_proj` matrices.
2. **Causal specificity confirmed**: A norm-matched orthogonal random control (`r6_ctrl_rand_r5d`) on the same tensors scored **`60.83%`** (`-0.83pp`, identical `78.33%` closure rate).
3. **High-IFEval / Balanced Pareto (`combo_m05_r6b060` & `r6b`)**:
   - Pure surgical `r6b` (`0.0085%` weights) lifts held-out IFEval **`+20.0pp`** (`56.67% → 76.67%`), hits **`97.50%`** closure, cuts truncations **`61%`**, and cuts tokens **`25.5%`** (`595.7 → 444.0`).
   - Stacking `WiSE-FT` (`0.95·Post + 0.05·Base`) with `0.6× r6b` (`combo_m05_r6b060`) **ties the `67.50%` (`81/120`) held-out record** while preserving **`76.67%` (+20pp) IFEval**, lifting MATH-500 to **`50.0%`**, and rescuing `r6b`'s Tool-Use gap (`46.67% → 53.33%`).
4. **Why strict held-out testing matters**: `combo_m05_r2a100` hit a new dev record (`76.19%`, `64/84`, MATH-500 `62.5%`) yet fell back to `62.50%` on held-out test (`n = 120`), whereas the minimal 3-matrix `r2a` edit transferred cleanly.

---

## Rounds 1–7: Mechanistic Diagnosis & Surgical Editing (Dev Split, `n = 84`)

1. **Failure Audit**: On `LFM2.5-8B-A1B` dev (`69.05%`, `58/84`), **20 of 26 failures (77%)** were compulsive overthinking/self-doubt loops that never closed `</think>` (`hit_max = 29.76%`). Conditional accuracy when `</think>` closed was **`90.6%` (`58/64`)**.
2. **Activation & Router Localization ([wsp_diagnose.py](wsp_diagnose.py), [wsp_selectivity.py](wsp_selectivity.py))**:
   - Teacher-forced selectivity screening rejected blunt GQA attention ablation (`0.13×` selectivity — damaged early math 7× more than overthinking), confirmed zero effect for random controls (`d_over_cont = -0.0014`), and localized the cleanest causal lever to **late `ShortConv.out_proj` layers `20, 22, 23`** (`+4.11` nats on `</think>`).
3. **Logit-Lens Syntax Orthogonalization (`r2a_conv_clean`)**:
   - Raw ablation (`p10_conv`) triggered 4 `\boxed{ \boxed{` loops because `-u` overlapped `'\boxed'` (`-0.255`) and `' \'` (`-0.142`). QR-orthogonalizing `u_l` against LaTeX/backslash tokens eliminated all 4 loops, lifting dev MATH-500 **`37.50% → 58.33%`** (`+20.83pp`).
4. **Decision-Boundary Conditional Redirect ([wsp_pivot_diagnose.py](wsp_pivot_diagnose.py), [wsp_pivot_edit.py](wsp_pivot_edit.py))**:
   - Contrasting exact self-doubt pivot positions against `pos("</think>") - 1` aligned `u_pivot` directly with `</think>` as the **#1 token out of 128,000**. Orthogonalizing `v_in ⊥ span(early_think, close, post_think_answer)` yielded `20.1×` closure selectivity (`r6b`: `75.0%` dev, `96.4%` closed, `76.67%` held-out IFEval).
5. **Latent Ceiling & Mid-Layer Router Probe ([wsp_deep_probe.py](wsp_deep_probe.py), [wsp_router_edit.py](wsp_router_edit.py))**:
   - Extending the 8 truncated dev MATH-500 items to `max_tokens = 4096` solved 4 more (`≥75.0%` latent ceiling). State-dependent `gate.weight` surgery (`r7a_gate_only_g05`, `0.00077%` weights) lifted dev MATH-500 `+12.5pp` (`37.5% → 50.0%`), proving expert specialization, but regressed GSM8K/IFEval and was reverted.

---

## Rounds 8–14: Testing 6 Alternative Weight-Space Strategies (Dev Split, `n = 84`)

To test whether other untouched weight places (`99.995%` of the 8.47B model) can make `LFM2.5-8B-A1B` even smarter without gradients, we systematically benchmarked **6 additional weight-space mechanisms** on the exact same frozen dev harness (`n = 84`):

| Round & Strategy | Target Tensors | Best / Notable Candidate | Dev Overall | GSM8K | MATH-500 | IFEval | Tool-Use | Closed | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline** | none | `LFM2.5-8B-A1B` BASE | **69.05%** | 87.50% | 37.50% | 70.00% | 87.50% | 76.19% | reference |
| **R8: Router Temp / Norms / Conv Taps** ([wsp_battery.py](wsp_battery.py)) | `gate.weight`, `q/k_layernorm`, `self_attn.out_proj`, `ffn_norm`, `conv.conv.weight` (8 runs) | `r8_router_sharp_135` (`L16..23 ×1.35`) / `r8_conv_taps_boost_mid` | 69.05% / 66.67% | 83.3% / 79.2% | 41.7% / 33.3% | 70.0% / **85.0%** | 87.5% / 75.0% | 77.4% / 79.8% | Reverted — uniform scalars trade math vs. IFEval |
| **R9: Positive `ExPO` Extrapolation** ([wsp_expo.py](wsp_expo.py)) | `W_post + λ·(W_post − W_base)` vs `LFM2.5-8B-A1B-Base` (7 runs) | `expo_router_qknorm_p35` (`+35%` router + `q/k_layernorm`) | 65.48% | 83.33% | **50.00%** (+12.5pp) | 55.00% | 75.00% | 76.19% | Reverted — lengthened CoT (`604 → 655–672` tok) |
| **R9–10: `WiSE-FT` Base Interpolation** ([wsp_expo.py](wsp_expo.py)) | `0.95·Post + 0.05·Base` (1 scalar, 0 dev data, 9 runs) | **`expo_all_m05`** (`λ = -0.05`) / `wise_m15` (`λ = -0.15`) | **72.62%** / 71.43% | 87.5% / **95.8%** | 45.8% / 37.5% | **75.0%** / 70.0% | **87.5%** / **87.5%** | **84.5%** / 82.1% | **Kept** — matches `r2a` on dev w/ 0 regressions; `+10pp` Tool-Use on test (`62.5%` overall) |
| **R11: Zero-Shot `RYS` Depth Duplication** ([wsp_rys.py](wsp_rys.py)) | Duplicate middle `[Conv×3, GQA]` cycle (24 → 28 layers, `α ∈ {1.0, 0.5, 0.25}`, 4 runs) | `rys_11_15_a025` / `rys_11_15_a100` | 66.67% / 63.10% | 83.3% / 87.5% | 45.8% / 45.8% | 65.0% / 55.0% | 75.0% / 62.5% | 77.4% / 78.6% | Reverted — disrupts ShortConv phase + +17% compute |
| **R12: `WiSE-FT` + Surgical Stack** ([wsp_combo.py](wsp_combo.py)) | `WiSE-FT` + scaled `r2a` / `r6b` (6 runs) | `combo_m05_r2a100` / **`combo_m05_r6b060`** | **76.19%** / **73.81%** | 87.5% / **95.8%** | **62.5%** / 50.0% | **80.0%** / 75.0% | 75.0% / 75.0% | **88.1%** / 85.7% | `combo_m05_r6b060` **ties held-out record (`67.50%`)**; `combo_m05_r2a100` overfit dev (`62.5%` test) |
| **R13: `LASER` SVD Spectral Denoising** ([wsp_laser.py](wsp_laser.py)) | Hard rank + Gavish–Donoho soft SVD on MoE `L18..23`, dense MLPs `L0–L1`, GQA (4 runs) | `laser_moe_l20_23_r70` / `laser_moe_l18_23_gdsoft` | 63.10% / 63.10% | 83.3% / 87.5% | 37.5% / 37.5% | 60.0% / 55.0% | 75.0% / 75.0% | 71.4% / 73.8% | Reverted — compact 1.5B-active MoE experts are already high-rank |

**Key takeaway across all 14 rounds:** Global weight interventions (blunt scaling, SVD rank reduction, layer duplication, global base interpolation) either trade tasks against each other or degrade compact hybrid MoE representations. **Targeted surgical editing of `0.0046%` of weights (`r2a_conv_clean`)** remained the cleanest, highest-generalization winner (`67.50%` held-out, zero task regressions), while pairing gentle `WiSE-FT` (`95/5`) with `0.6× r6b` tied `67.50%` on a higher-IFEval (`76.67%`) / higher-MATH (`50.0%`) Pareto point.

---

## Exact Weight-Edit Diff & Saved Patch Artifacts

All pure surgical patches leave `model.embed_tokens.weight`, `embedding_norm`, all 6 GQA attention layers, all 22 MoE router gates/biases, and all 704 MoE experts **100% untouched**.

### Champion Patch: `artifacts/r2a_conv_clean_l20_22_23_k64_a4.safetensors`
- **Formula**: `W' = W - 4.0 * outer(u_clean[l], mask_top64 * (u_clean[l] @ W))` (64 differential writer columns per matrix, `u_clean[l]` QR-orthogonalized against `\boxed`/`\` syntax tokens).
- **SHA-256**: `79163e85e0cf6b275ab75e89e147eea13e72f671be69c235803b8c76d426df7c`
- **Total modified weights**: **389,924 exact BF16 scalar changes** out of `8,467,856,832` (**`0.004605%`**).

| Tensor | Shape | Columns Edited | Exact BF16 Diffs | Rel Frobenius Δ | Max Abs Δ |
|---|---|---:|---:|---:|---:|
| `model.layers.20.conv.out_proj.weight` | `[2048, 2048]` | 64 / 2048 | 130,056 | 0.073048 | 0.23166 |
| `model.layers.22.conv.out_proj.weight` | `[2048, 2048]` | 64 / 2048 | 129,575 | 0.046395 | 0.07089 |
| `model.layers.23.conv.out_proj.weight` | `[2048, 2048]` | 64 / 2048 | 130,293 | 0.109117 | 0.56787 |

### Fast / High-IFEval Pareto Patch: `artifacts/r6b_ab25_redir3_b30.safetensors`
- **Formula**: Clean ablation (`α=2.5`, L20/22/23, 64 cols) + 3-phase orthogonalized conditional redirect (`β=3.0`, L19/20/22, 64 cols).
- **SHA-256**: `f3f80869533e6b45cf0d579e12da37f0f1849d917bd96df5858a0834bcbe8356`
- **Total modified weights**: **720,297 exact BF16 scalar changes** (**`0.008506%`**) across `model.layers.{19,20,22,23}.conv.out_proj.weight`.

---

## Reproducing & Using the Edited Weights

```bash
# 1. Load directly from Hugging Face (no patching required)
#    https://huggingface.co/vasanth009/LFM2.5-8B-A1B-weight-surgery

# 2. Or apply the 24 MB surgical patch to LiquidAI/LFM2.5-8B-A1B locally
python3 apply_hf_patch.py \
  --base-dir <LFM2.5_DIR> \
  --patch artifacts/r2a_conv_clean_l20_22_23_k64_a4.safetensors \
  --out-dir <OUT_HF_DIR>

# 3. Evaluate on the strictly held-out test split (Apple Silicon MLX)
python3 eval_runner.py \
  --backend lfm25_mlx \
  --model <LFM2.5_DIR> \
  --split test \
  --max-tokens 1024 \
  --batch-size 32 \
  --patch artifacts/r2a_conv_clean_l20_22_23_k64_a4.safetensors \
  --out test_after.json
```
