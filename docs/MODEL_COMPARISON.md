# Off-the-Shelf Model Sweep Comparison (`<10B` CLOSED Track, `egy`)

This document compares **18 evaluated systems** (23,382 total generations) on the official **AL-QASIDA** Egyptian Arabic (`egy`) development benchmark (`seed=42`, greedy decoding `do_sample=False`, `max_new_tokens=128`, `bfloat16` on NVIDIA A100):
- **5 existing teammate systems** in [`results/`](../results/) (reused strictly read-only): `llama`, `nilechat`, `nilechat_prompt`, `nilechat_lora`, `nilechat_lora_prompt`.
- **13 off-the-shelf sweep runs** in [`results_sweep/`](../results_sweep/): `llama_prompt` plus 6 open-weights models (`qwen25-3b`, `qwen3-8b`, `gemma2-9b`, `fanar`, `fanar-base`, `karnak`) evaluated both **zero-shot (`<model>`)** and with the task-aware **Egyptian prompt (`<model>_prompt` via [`src/prompts/egy_fewshot_v2.json`](../src/prompts/egy_fewshot_v2.json))**.

All numbers below are computed directly from [`results_sweep/analysis/variant_summary.csv`](../results_sweep/analysis/variant_summary.csv), [`results_sweep/analysis/prompt_lift_summary.csv`](../results_sweep/analysis/prompt_lift_summary.csv), and [`results_sweep/analysis/bootstrap_significance.md`](../results_sweep/analysis/bootstrap_significance.md) (`B=10,000` paired bootstrap).

---

## 1. Full 18-System Comparison Across AL-QASIDA Tasks

| System | Mono LID | Mono ALDi | Mono NADI | Mono ADI2 | Xling LID | Xling ADI2 | `egy-eng` chrF++ | `egy-msa` chrF++ | `eng-egy` chrF++ (ADI2) | `msa-egy` chrF++ (ADI2) | Avg MT chrF++ | Avg MT spBLEU | To-EGY ADI2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Llama-3.1-8B (ZS)` *(results/)* | **1.000** | 0.269 | 0.379 | 0.189 | 0.829 | 0.016 | 0.527 | 0.552 | 0.335 (0.010) | 0.499 (0.175) | 0.478 | 0.309 | 0.093 |
| `Llama-3.1-8B + EGY Prompt` | **1.000** | 0.689 | 0.702 | 0.558 | **0.983** | 0.328 | 0.519 | 0.552 | 0.326 (0.114) | 0.492 (0.120) | 0.472 | 0.302 | 0.117 |
| `NileChat-3B (ZS)` *(results/)* | 0.980 | 0.569 | 0.697 | 0.454 | 0.896 | 0.281 | 0.549 | 0.496 | 0.382 (0.218) | **0.551** (0.095) | 0.495 | 0.344 | 0.156 |
| `NileChat-3B + EGY Prompt` *(results/)* | 0.990 | 0.660 | 0.857 | 0.588 | **0.956** | 0.477 | 0.512 | 0.587 | 0.383 (0.286) | 0.550 (0.142) | 0.508 | **0.356** | 0.214 |
| `NileChat-3B + LoRA` *(results/)* | 0.995 | 0.663 | **0.908** | 0.610 | 0.702 | 0.289 | 0.366 | 0.380 | 0.233 (0.080) | 0.379 (0.123) | 0.340 | 0.112 | 0.102 |
| `NileChat-3B + LoRA + Prompt` *(results/)* | 0.995 | 0.632 | 0.893 | 0.577 | 0.882 | 0.364 | 0.336 | 0.436 | 0.230 (0.082) | 0.346 (0.052) | 0.337 | 0.107 | 0.067 |
| `Qwen2.5-3B (ZS, Control)` | 0.995 | 0.058 | 0.108 | 0.018 | 0.929 | 0.036 | 0.494 | 0.510 | 0.274 (0.002) | 0.433 (0.067) | 0.428 | 0.256 | 0.035 |
| `Qwen2.5-3B + EGY Prompt` | 0.995 | 0.692 | 0.518 | 0.378 | 0.949 | 0.257 | 0.500 | 0.498 | 0.251 (0.034) | 0.460 (0.093) | 0.427 | 0.262 | 0.063 |
| `Qwen3-8B (ZS)` | 0.980 | 0.180 | 0.309 | 0.093 | 0.909 | 0.005 | 0.540 | 0.567 | 0.357 (0.000) | 0.505 (0.006) | 0.492 | 0.321 | 0.003 |
| `Qwen3-8B + EGY Prompt` | 0.940 | 0.568 | 0.644 | 0.428 | 0.950 | 0.185 | 0.536 | 0.562 | 0.344 (0.041) | 0.509 (0.033) | 0.488 | 0.318 | 0.037 |
| `Gemma-2-9B-IT (ZS)` | 0.920 | 0.262 | 0.408 | 0.202 | 0.852 | 0.161 | 0.550 | 0.559 | 0.351 (0.064) | 0.440 (0.373) | 0.475 | 0.304 | 0.219 |
| `Gemma-2-9B-IT + EGY Prompt` | **1.000** | 0.686 | 0.779 | 0.604 | 0.950 | 0.444 | 0.549 | 0.559 | 0.326 (0.297) | 0.424 (0.344) | 0.465 | 0.298 | 0.320 |
| `Fanar-1-9B-IT (ZS)` | 0.945 | 0.031 | 0.159 | 0.011 | 0.829 | 0.069 | 0.574 | 0.580 | 0.391 (0.072) | 0.465 (0.241) | 0.503 | 0.328 | 0.156 |
| `Fanar-1-9B-IT + EGY Prompt` | 0.975 | 0.430 | 0.666 | 0.384 | 0.943 | 0.297 | **0.575** | 0.571 | 0.382 (0.192) | 0.481 (0.287) | 0.502 | 0.341 | 0.240 |
| `Fanar-1-9B-Base (ZS)` | 0.980 | **0.733** | 0.841 | **0.661** | 0.214 | 0.000 | 0.372 | 0.340 | 0.166 (0.002) | 0.325 (0.012) | 0.301 | 0.095 | 0.007 |
| `Fanar-1-9B-Base + EGY Prompt` | **1.000** | 0.653 | 0.856 | 0.606 | 0.829 | 0.313 | 0.378 | 0.205 | 0.270 (0.099) | 0.378 (0.077) | 0.308 | 0.083 | 0.088 |
| `Karnak-6B-v1.0 (ZS)` | **1.000** | 0.423 | 0.631 | 0.396 | 0.919 | 0.300 | 0.545 | 0.583 | **0.403** (0.189) | 0.535 (0.309) | **0.516** | 0.355 | 0.249 |
| `Karnak-6B-v1.0 + EGY Prompt` | 0.985 | 0.643 | 0.779 | 0.575 | 0.916 | **0.508** | 0.546 | **0.589** | 0.383 (**0.388**) | 0.513 (**0.386**) | 0.508 | 0.345 | **0.387** |

---

## 2. Prompt Lift Summary (`<model>_prompt` minus `<model>`)

| Model | Mono ADI2 (ZS → Prompt, Δ) | Xling ADI2 (ZS → Prompt, Δ) | Xling LID (ZS → Prompt, Δ) | Avg MT chrF++ (Δ) | To-EGY MT ADI2 (ZS → Prompt, Δ) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Llama-3.1-8B` | `0.189 → 0.558` (**+0.368***) | `0.016 → 0.328` (**+0.312***) | `0.829 → 0.983` (+0.154) | -0.006 | `0.093 → 0.117` (+0.024) |
| `NileChat-3B` | `0.454 → 0.588` (**+0.134**) | `0.281 → 0.477` (**+0.196**) | `0.896 → 0.956` (+0.061) | +0.013 | `0.156 → 0.214` (+0.058) |
| `NileChat-3B + LoRA` | `0.610 → 0.577` (-0.033) | `0.289 → 0.364` (+0.074) | `0.702 → 0.882` (+0.181) | -0.002 | `0.102 → 0.067` (-0.035) |
| `Qwen2.5-3B (Control)` | `0.018 → 0.378` (**+0.360**) | `0.036 → 0.257` (**+0.221**) | `0.929 → 0.949` (+0.020) | -0.000 | `0.035 → 0.063` (+0.029) |
| `Qwen3-8B` | `0.093 → 0.428` (**+0.335**) | `0.005 → 0.185` (**+0.180**) | `0.909 → 0.950` (+0.040) | -0.005 | `0.003 → 0.037` (+0.033) |
| `Gemma-2-9B-IT` | `0.202 → 0.604` (**+0.402**) | `0.161 → 0.444` (**+0.284**) | `0.852 → 0.950` (+0.097) | -0.010 | `0.219 → 0.320` (+0.102) |
| `Fanar-1-9B-IT` | `0.011 → 0.384` (**+0.373**) | `0.069 → 0.297` (**+0.229**) | `0.829 → 0.943` (+0.114) | -0.001 | `0.156 → 0.240` (+0.084) |
| `Fanar-1-9B-Base` | `0.661 → 0.606` (-0.055) | `0.000 → 0.313` (**+0.313**) | `0.214 → 0.829` (+0.615) | +0.007 | `0.007 → 0.088` (+0.081) |
| `Karnak-6B-v1.0` | `0.396 → 0.575` (**+0.179**) | `0.300 → 0.508` (**+0.208**) | `0.919 → 0.916` (-0.003) | -0.009 | `0.249 → 0.387` (**+0.138**) |

---

## 3. Key Empirical Findings

1. **`Karnak-6B-v1.0 + EGY Prompt` is the strongest overall `<10B` multi-task model:**
   - Achieves the highest **Cross-lingual ADI2 (`0.508`)** and highest **To-EGY MT ADI2 (`0.387`)** across all 18 systems, while tying `NileChat-3B + EGY Prompt` for **Avg MT chrF++ (`0.508`)** and hitting **`0.589`** on `egy-msa`.
   - Even **zero-shot `Karnak-6B-v1.0`** leads all zero-shot models on **Avg MT chrF++ (`0.516`)**, **To-EGY ADI2 (`0.249`)**, and **Cross-lingual ADI2 (`0.300`)**.
2. **`Gemma-2-9B-IT + EGY Prompt` is a top contender on Monolingual & Cross-lingual:**
   - With `system`-into-first-`user` folding, `Gemma-2-9B-IT + EGY Prompt` jumps **+0.402** on Monolingual ADI2 (`0.202 → 0.604`, `1.000` LID) and **+0.284** on Cross-lingual ADI2 (`0.161 → 0.444`), and reaches **`0.320`** To-EGY MT ADI2.
3. **`Fanar-1-9B-Base` vs. `Fanar-1-9B-IT` shows post-training MSA alignment bias:**
   - Raw `Fanar-1-9B-Base (ZS)` has the highest Monolingual ADI2 (`0.661`) of any model, but collapses on Cross-lingual (`0.000` ADI2, `0.214` LID) and MT (`0.301` chrF++) without chat instruction following.
   - Conversely, `Fanar-1-9B-IT (ZS)` has strong MT (`0.503` chrF++), but its post-training alignment defaults heavily to MSA on Monolingual (`0.011` ADI2) until steered with `egy_fewshot_v2.json` (`0.384` Mono ADI2, `0.297` Xling ADI2).
4. **`Qwen3-8B` & `Qwen2.5-3B` require explicit dialect steering:**
   - Both general-purpose Qwen models show near-zero Egyptian dialectness zero-shot (`0.018` and `0.093` Mono ADI2; `0.036` and `0.005` Xling ADI2) but gain `+0.335` to `+0.360` Mono ADI2 and `+0.180` to `+0.221` Xling ADI2 under `egy_fewshot_v2.json`.

---

## 4. Reproduction & Artifacts

- **Combined analysis outputs:** [`results_sweep/analysis/`](../results_sweep/analysis/) (`variant_summary.csv`, `prompt_lift_summary.csv`, `all_metrics_raw.csv`, `tables.tex`, figures, and `error_analysis/`).
- **Re-run analysis locally (CPU, ~5s):**
  ```bash
  python3 src/analyze_results.py --results-dir results results_sweep --out-dir results_sweep/analysis
  ```
- **Re-run any model in the sweep:**
  ```bash
  python3 src/run_model_sweep.py --models karnak gemma2-9b --conditions both --rescore --analyze
  ```
