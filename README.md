# AMIYA Shared Task (VarDial 2027) — Egyptian Arabic (`egy`) LLM Evaluation & Adaptation

A complete, reproducible, publication-grade codebase for the **AMIYA Shared Task (VarDial 2027, co-located with EACL 2027 — Egyptian Arabic `egy`)**, evaluated on the official **AL-QASIDA** development benchmark (`JHU-CLSP/al-qasida`, Robinson et al., ACL 2025 Findings).

Across **18 evaluated systems (23,382 total generations, fixed seed `42`, greedy decoding, `bfloat16` on NVIDIA A100)**, we combine:
1. **A controlled 5-system ablation (`results/`)** comparing the official 8B baseline (`Llama-3.1-8B-Instruct`) against `UBC-NLP/NileChat-3B` across zero-shot, task-aware Egyptian prompting, native `bfloat16` LoRA SFT, and combined LoRA + prompting.
2. **A 13-run off-the-shelf `<10B` model sweep (`results_sweep/`)** spanning `Llama-3.1-8B-Instruct` (prompted), `Qwen2.5-3B-Instruct`, `Qwen3-8B`, `Gemma-2-9B-IT`, `Fanar-1-9B-Instruct`, `Fanar-1-9B` (base), and `Karnak-6B-v1.0` under identical zero-shot vs. `+ EGY Prompt` conditions.
3. **Statistical rigor & qualitative analysis (`src/statistical_rigor.py`)** with stratified paired bootstrap significance tests (`B = 10,000`), a dialect–adequacy Pareto frontier analysis, failure-mode taxonomy, and side-by-side qualitative showdowns.

![Zero-Shot to Prompted Pareto Frontier across all 18 systems](paper/figures/fig_pareto_frontier.png)

---

## What Is Implemented

- **Cleanly Patched AL-QASIDA Harness (`al-qasida/eval/`):**
  - Directly vendored and patched `JHU-CLSP/al-qasida` (exact diff tracked in [`al-qasida/UPSTREAM_PATCH.diff`](al-qasida/UPSTREAM_PATCH.diff)) with zero fragile notebook monkey-patching.
  - Native `bfloat16`, single-GPU `cuda:0` batched inference, `--cpu --max-samples` smoke mode, all 4 Egyptian MT directions (`egy-eng`, `egy-msa`, `eng-egy`, `msa-egy`), PEFT LoRA merging (`merge_and_unload()`), per-sample `*_samples.csv` exports, and NumPy 2.x `fastText` compatibility guard.
  - Multi-architecture chat-template handling: Qwen2 ChatML preservation for `NileChat-3B`, `enable_thinking=False` + `<think>` stripping for `Qwen3-8B` / `Karnak-6B`, automatic `system`-into-first-`user` folding for `Gemma-2-9B-IT`, and direct batched generation for base models (`Fanar-1-9B`).
  - Fixed `al-qasida/eval/correct_scores.py` and `al-qasida/analysis/prep_feature_data.py` (`df2responses()` quoted-string truncation bug fix, lazy shared ALDi/NADI/LID bundle, full MT chrF++/spBLEU rescoring).
- **Task-Aware Egyptian Dialect Prompting (`src/prompts/egy_fewshot_v2.json`):**
  - Natural colloquial Egyptian system instruction + 2 newly authored everyday Masri few-shot chat turns (zero benchmark overlap).
  - Automatic task-aware MT routing: Egyptian-target instructions for `monolingual`, `crosslingual`, `eng-egy`, and `msa-egy`, while preserving faithful English/MSA instructions for `egy-eng` and `egy-msa`.
- **Native `bfloat16` LoRA Fine-Tuning (`src/train_qlora.py`):**
  - Trains `UBC-NLP/NileChat-3B` on AMIYA Open Track compliant Egyptian dialogues (`ptrdvn/kakugo-arz`) with exact multi-turn assistant-only loss masking (`-100` on prompt tokens), built-in AMIYA off-limits dataset blocklist, optional `--use-4bit` QLoRA, and CPU `--dry-run` mode.
- **Resume-Safe `<10B` Model Sweep Orchestrator (`src/run_model_sweep.py`):**
  - Evaluates all 8 sweep backbones zero-shot and prompted, automatically skipping completed tasks in read-only `results/` and `results_sweep/`, followed by `--rescore` (`correct_scores.py`) and `--analyze` (`src/analyze_results.py`).
- **Quantitative, Statistical & Qualitative Analysis (`src/analyze_results.py`, `src/statistical_rigor.py`):**
  - Generates merged CSV/LaTeX tables, publication plots, failure-mode taxonomy (LID Failure, MSA Drift, Wrong-Dialect Confusion, Strong Egyptian), stratified paired bootstrap tests (`B = 10,000`), Pareto frontier chart, and side-by-side qualitative showdowns.
- **Official ACL / VarDial 2027 Conference Paper (`paper/`):**
  - Ready-to-submit ACL Rolling Review (ARR) LaTeX manuscript ([`paper/main.tex`](paper/main.tex)) and compiled PDF ([`paper/main.pdf`](paper/main.pdf)) bundled with official `acl.sty` and `acl_natbib.bst`.

---

## Verified Benchmark Results (18 Systems, 23,382 Generations, Seed `42`)

All runs evaluate **1,299 prompts per system** across all 3 AL-QASIDA tasks:
- **Monolingual (`egy`, 200 prompts):** HABIBI (100) + FLORES `dev` (100) — **ALDi**, **NADI**, **ADI2**, **LID**.
- **Cross-lingual (`egy`, 299 prompts):** Cohere `hehe` (99) + Okapi (100) + ShareGPT (100) — **ALDi**, **NADI**, **ADI2**, **LID**.
- **Machine Translation (800 prompts):** `egy-eng`, `egy-msa`, `eng-egy`, `msa-egy` (FLORES `dev`, 200 each) — **chrF++**, **spBLEU**, plus **To-EGY ADI2** on `eng-egy` and `msa-egy`.

### 1. Full 18-System Leaderboard (`results/` + `results_sweep/`)

Computed directly from [`results_sweep/analysis/variant_summary.csv`](results_sweep/analysis/variant_summary.csv) (see also [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md)):

| System | Source | Mono LID | Mono ALDi | Mono NADI | Mono ADI2 | Xling LID | Xling ADI2 | `egy-eng` chrF++ | `egy-msa` chrF++ | `eng-egy` chrF++ (ADI2) | `msa-egy` chrF++ (ADI2) | Avg MT chrF++ | Avg MT spBLEU | To-EGY ADI2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Llama-3.1-8B (ZS)` *(Baseline)* | `results/` | **1.000** | 0.269 | 0.379 | 0.189 | 0.829 | 0.016 | 0.527 | 0.552 | 0.335 (0.010) | 0.499 (0.175) | 0.478 | 0.309 | 0.093 |
| `Llama-3.1-8B + EGY Prompt` | `results_sweep/` | **1.000** | 0.689 | 0.702 | 0.558 | **0.983** | 0.328 | 0.519 | 0.552 | 0.326 (0.114) | 0.492 (0.120) | 0.472 | 0.302 | 0.117 |
| `NileChat-3B (ZS)` *(Var 1)* | `results/` | 0.980 | 0.569 | 0.697 | 0.454 | 0.896 | 0.281 | 0.549 | 0.496 | 0.382 (0.218) | **0.551** (0.095) | 0.495 | 0.344 | 0.156 |
| `NileChat-3B + EGY Prompt` *(Var 2)* | `results/` | 0.990 | 0.660 | 0.857 | 0.588 | 0.956 | 0.477 | 0.512 | 0.587 | 0.383 (0.286) | 0.550 (0.142) | 0.508 | **0.356** | 0.214 |
| `NileChat-3B + LoRA` *(Var 3)* | `results/` | 0.995 | 0.663 | **0.908** | 0.610 | 0.702 | 0.289 | 0.366 | 0.380 | 0.233 (0.080) | 0.379 (0.123) | 0.340 | 0.112 | 0.102 |
| `NileChat-3B + LoRA + Prompt` *(Var 4)* | `results/` | 0.995 | 0.632 | 0.893 | 0.577 | 0.882 | 0.364 | 0.336 | 0.436 | 0.230 (0.082) | 0.346 (0.052) | 0.337 | 0.107 | 0.067 |
| `Qwen2.5-3B (ZS, Control)` | `results_sweep/` | 0.995 | 0.058 | 0.108 | 0.018 | 0.929 | 0.036 | 0.494 | 0.510 | 0.274 (0.002) | 0.433 (0.067) | 0.428 | 0.256 | 0.035 |
| `Qwen2.5-3B + EGY Prompt` | `results_sweep/` | 0.995 | 0.692 | 0.518 | 0.378 | 0.949 | 0.257 | 0.500 | 0.498 | 0.251 (0.034) | 0.460 (0.093) | 0.427 | 0.262 | 0.063 |
| `Qwen3-8B (ZS)` | `results_sweep/` | 0.980 | 0.180 | 0.309 | 0.093 | 0.909 | 0.005 | 0.540 | 0.567 | 0.357 (0.000) | 0.505 (0.006) | 0.492 | 0.321 | 0.003 |
| `Qwen3-8B + EGY Prompt` | `results_sweep/` | 0.940 | 0.568 | 0.644 | 0.428 | 0.950 | 0.185 | 0.536 | 0.562 | 0.344 (0.041) | 0.509 (0.033) | 0.488 | 0.318 | 0.037 |
| `Gemma-2-9B-IT (ZS)` | `results_sweep/` | 0.920 | 0.262 | 0.408 | 0.202 | 0.852 | 0.161 | 0.550 | 0.559 | 0.351 (0.064) | 0.440 (0.373) | 0.475 | 0.304 | 0.219 |
| `Gemma-2-9B-IT + EGY Prompt` | `results_sweep/` | **1.000** | 0.686 | 0.779 | 0.604 | 0.950 | 0.444 | 0.549 | 0.559 | 0.326 (0.297) | 0.424 (0.344) | 0.465 | 0.298 | 0.320 |
| `Fanar-1-9B-IT (ZS)` | `results_sweep/` | 0.945 | 0.031 | 0.159 | 0.011 | 0.829 | 0.069 | 0.574 | 0.580 | 0.391 (0.072) | 0.465 (0.241) | 0.503 | 0.328 | 0.156 |
| `Fanar-1-9B-IT + EGY Prompt` | `results_sweep/` | 0.975 | 0.430 | 0.666 | 0.384 | 0.943 | 0.297 | **0.575** | 0.571 | 0.382 (0.192) | 0.481 (0.287) | 0.502 | 0.341 | 0.240 |
| `Fanar-1-9B-Base (ZS)` | `results_sweep/` | 0.980 | **0.733** | 0.841 | **0.661** | 0.214 | 0.000 | 0.372 | 0.340 | 0.166 (0.002) | 0.325 (0.012) | 0.301 | 0.095 | 0.007 |
| `Fanar-1-9B-Base + EGY Prompt` | `results_sweep/` | **1.000** | 0.653 | 0.856 | 0.606 | 0.829 | 0.313 | 0.378 | 0.205 | 0.270 (0.099) | 0.378 (0.077) | 0.308 | 0.083 | 0.088 |
| `Karnak-6B-v1.0 (ZS)` | `results_sweep/` | **1.000** | 0.423 | 0.631 | 0.396 | 0.919 | 0.300 | 0.545 | 0.583 | **0.403** (0.189) | 0.535 (0.309) | **0.516** | 0.355 | 0.249 |
| `Karnak-6B-v1.0 + EGY Prompt` | `results_sweep/` | 0.985 | 0.643 | 0.779 | 0.575 | 0.916 | **0.508** | 0.546 | **0.589** | 0.383 (**0.388**) | 0.513 (**0.386**) | 0.508 | 0.345 | **0.387** |

### 2. Zero-Shot $\to$ `+ EGY Prompt` Lift & Paired Bootstrap Significance (`B = 10,000`)

Full confidence intervals and head-to-head tests are in [`results_sweep/analysis/bootstrap_significance.md`](results_sweep/analysis/bootstrap_significance.md) and [`results_sweep/analysis/qualitative_showdown.md`](results_sweep/analysis/qualitative_showdown.md):

| Model | Mono ADI2 Δ ($p$) | Xling ADI2 Δ ($p$) | To-EGY MT ADI2 Δ ($p$) | Avg MT chrF++ Δ |
| :--- | :---: | :---: | :---: | :---: |
| `Llama-3.1-8B` | **+0.368** ($p<0.001$) | **+0.312** ($p<0.001$) | +0.024 ($p=0.032$) | -0.006 |
| `NileChat-3B` | **+0.134** ($p<0.001$) | **+0.196** ($p<0.001$) | **+0.058** ($p<0.001$) | **+0.013** |
| `Qwen2.5-3B (Control)` | **+0.360** ($p<0.001$) | **+0.221** ($p<0.001$) | +0.029 ($p=0.003$) | -0.000 |
| `Qwen3-8B` | **+0.335** ($p<0.001$) | **+0.180** ($p<0.001$) | **+0.033** ($p<0.001$) | -0.005 |
| `Gemma-2-9B-IT` | **+0.402** ($p<0.001$) | **+0.284** ($p<0.001$) | **+0.102** ($p<0.001$) | -0.010 |
| `Fanar-1-9B-IT` | **+0.373** ($p<0.001$) | **+0.229** ($p<0.001$) | **+0.084** ($p<0.001$) | -0.001 |
| `Karnak-6B-v1.0` | **+0.179** ($p<0.001$) | **+0.208** ($p<0.001$) | **+0.138** ($p<0.001$) | -0.009 |

### 3. LoRA Training Summary (`lora_training_logs/`)
- **Dataset:** [`ptrdvn/kakugo-arz`](https://huggingface.co/datasets/ptrdvn/kakugo-arz) (AMIYA Open Track compliant; `9,436` train / `497` val tokenized sequences after `<think>` stripping and `--min-arabic-ratio 0.30`).
- **Config:** Native `bfloat16` LoRA (`r=16, alpha=32, dropout=0.05`, all 7 Qwen2 attention + MLP projections), effective batch size `16`, `lr=2e-4` cosine schedule, `epochs=2` (`1,180` steps on A100-80GB).
- **Convergence:** Train loss dropped `1.3934` (step 10) $\to$ `1.0415` (Epoch 1) $\to$ **`0.8182`** (step 1180); validation loss plateaued at Epoch 1 (`1.0259` $\to$ **`1.0276`**, ppl **`2.794`**).

### 4. Key Empirical Findings
1. **Pareto-frontier multi-task winner:** **`Karnak-6B-v1.0 + EGY Prompt`** leads all 18 systems on Cross-lingual ADI2 (**`0.508`**) and To-EGY MT ADI2 (**`0.387`**, $p<0.001$ over every other system) while matching **`NileChat-3B + EGY Prompt`** on Avg MT chrF++ (**`0.508`**).
2. **Specialized 3B beats general 8B:** Both zero-shot (`0.454` vs. `0.189` Mono ADI2; `0.281` vs. `0.016` Xling ADI2) and prompted (`0.477` vs. `0.328` Xling ADI2; `0.214` vs. `0.117` To-EGY ADI2, $p<0.001$), `NileChat-3B` outperforms 2.6$\times$ larger `Llama-3.1-8B-Instruct`.
3. **Chat-only LoRA specialization vs. negative transfer:** `NileChat-3B + LoRA` peaks on Monolingual (`0.610` ADI2, `0.908` NADI, `4.0%` wrong-dialect leakage) but suffers EOS/turn-bleed hallucination on MT (`0.340` chrF++, `41.3%` LID fail) and Cross-lingual LID drop (`70.2%`).
4. **Post-training MSA alignment bias exposed directly:** Raw `Fanar-1-9B-Base (ZS)` achieves the highest Monolingual ADI2 (**`0.661`**) but fails Cross-lingual (`0.000`) and MT (`0.301`), whereas instruction-tuned `Fanar-1-9B-IT (ZS)` drops to `0.011` Monolingual ADI2 until rescued by `egy_fewshot_v2.json` (`0.384`, $p<0.001$).

---

## Repository Structure

```text
.
├── al-qasida/                          # Cleanly vendored & directly patched JHU-CLSP/al-qasida
│   ├── UPSTREAM_VERSION.txt            # Upstream repo URL & exact commit hash (34e4dba...)
│   ├── UPSTREAM_PATCH.diff             # Full git diff of our clean code patches
│   ├── data_processing/                # Patched download_flores.py (datasets 4.x + strict dev split)
│   ├── eval/
│   │   ├── evaluator.py                # Patched multi-model evaluator (NileChat, Qwen3, Gemma-2, Fanar, Karnak, Llama)
│   │   ├── correct_scores.py           # Fixed prompt-stripped rescoring + lazy shared scorers + MT support
│   │   ├── data_organizers.py          # Deterministic --max-samples slicing & per-sample *_samples.csv exports
│   │   └── maps.py                     # All 4 Egyptian MT directions registered
│   └── analysis/prep_feature_data.py   # Fixed df2responses() quoted-string bug
├── src/
│   ├── train_qlora.py                  # Native bf16 LoRA / optional 4-bit QLoRA trainer + AMIYA guard + --dry-run
│   ├── run_model_sweep.py              # Resume-safe orchestrator for <10B off-the-shelf model sweep
│   ├── analyze_results.py              # Reads results/ & results_sweep/ -> CSV, LaTeX tables, plots & error taxonomy
│   ├── statistical_rigor.py            # Stratified paired bootstrap (B=10,000), Pareto plot & qualitative showdown
│   └── prompts/
│       ├── README.md                   # Prompt versioning & AMIYA data-compliance notes
│       ├── egy_system_v1.txt           # Controlled Egyptian dialect system prompt (v1)
│       └── egy_fewshot_v2.json         # Primary task-aware prompt (system + 2 original Masri shots + MT overrides)
├── notebooks/                          # Thin, fail-fast Google Colab A100 runner notebooks
│   ├── 01_eval_baselines_a100.ipynb    # FLORES dev setup + Variant 1 (NileChat-3B) + Baseline (Llama-3.1-8B)
│   ├── 02_train_lora_a100.ipynb        # Runs src/train_qlora.py on A100 & syncs adapter/curves to Drive
│   ├── 03_eval_ablations_and_report_a100.ipynb  # Runs Variants 2-4, correct_scores, analyze_results & zip bundle
│   └── 04_model_sweep_a100.ipynb       # Runs <10B off-the-shelf model sweep & combined 18-system analysis
├── tests/
│   ├── test_model_sweep_smoke.py       # Automated pytest suite (chat templates, prompt routing, sweep planner)
│   └── smoke_data/                     # Minimal 2-row MT fixture for local CPU verification
├── docs/
│   ├── IMPLEMENTATION_PLAN.md          # Model-sweep engineering plan & architecture fixes
│   └── MODEL_COMPARISON.md             # Full 18-system comparison & prompt-lift report
├── results/                            # Controlled 5-system A100-80GB outputs (15 run folders + results/analysis/)
├── results_sweep/                      # 13-run <10B sweep outputs + merged 18-system results_sweep/analysis/
├── lora_training_logs/                 # Real A100 LoRA training curves, step logs & final eval metrics
├── paper/
│   ├── acl.sty & acl_natbib.bst        # Official ACL Rolling Review (ARR) / VarDial 2027 style files
│   ├── figures/                        # Publication PNG figures (incl. fig_pareto_frontier.png)
│   ├── main.tex & main.pdf             # Official ACL conference paper & compiled PDF
│   └── references.bib                  # Verified BibTeX citations (18 references)
├── requirements.txt                    # Colab Python 3.12/3.13 + NumPy 2.x + transformers>=4.51.0 dependencies
├── requirements_frozen.txt             # Exact pip freeze snapshot captured from the Colab A100 runtime
├── STUDY_GUIDE.md                      # Architecture walkthrough, metrics deep dive & oral defense Q&A
└── README.md                           # This file
```

---

## AMIYA Shared Task Data Compliance

Per the official AMIYA (VarDial 2027) shared task rules:
- **Strictly Prohibited for Training:** FLORES `devtest`, MADAR-26 `test`, Palm, Alexandria, and AL-QASIDA development prompts.
- **Built-in Enforcement:**
  1. `al-qasida/data_processing/download_flores.py` enforces `split="dev"` via assertion (`assert split == "dev"`).
  2. `src/train_qlora.py` runs `check_amiya_data_compliance()` and aborts if `--dataset-path` matches any prohibited benchmark name.
  3. All few-shot demonstrations in `src/prompts/egy_fewshot_v2.json` are newly authored everyday Egyptian Arabic examples with zero benchmark overlap.

---

## How to Run & Reproduce

### 1. Install Dependencies & Run Automated Tests (CPU, ~15s)

```bash
pip install -r requirements.txt
python3 -m pytest tests/test_model_sweep_smoke.py -v
```

### 2. Regenerate All 18-System Tables, Bootstrap Stats, Pareto Plot & Showdown (CPU, ~10s)

All raw A100 per-sample CSVs are committed under `results/` and `results_sweep/`, so you can reproduce every table, p-value, figure, and error-analysis file locally without a GPU:

```bash
# Regenerate 18-system summary tables, bar charts, and error taxonomy
python3 src/analyze_results.py \
  --results-dir results results_sweep \
  --out-dir results_sweep/analysis

# Run stratified paired bootstrap (B=10,000), Pareto frontier plot & qualitative showdown
python3 src/statistical_rigor.py
```

### 3. Compile the Official ACL / VarDial 2027 Paper PDF

Official `acl.sty` and `acl_natbib.bst` are already bundled in `paper/`. Edit line 16 of `paper/main.tex` to switch between `[final]` (camera-ready), `[review]` (anonymous double-blind), and `[preprint]` (page-numbered):

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### 4. Local CPU End-to-End Smoke Verification (No GPU / No Large Downloads)

Verify the full training + evaluation + rescoring pipeline on CPU using `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5` (`--llm tiny-test`, ~20 MB):

```bash
# Dry-run LoRA training (streams 4 rows from ptrdvn/kakugo-arz)
python3 src/train_qlora.py --dry-run --dataset-path ptrdvn/kakugo-arz \
  --system-prompt-file src/prompts/egy_system_v1.txt --output-dir tests/tmp_dryrun_lora

# Evaluate on CPU (Monolingual, Cross-lingual + Prompt, MT + LoRA)
cd al-qasida/eval
python3 evaluator.py --data-dir ../data_processing/data --llm tiny-test \
  --dialects egy --cpu --max-samples 2 --max-new-tokens 16 --out-dir ../../tests/tmp_eval_out
python3 evaluator.py --data-dir ../data_processing/data --llm tiny-test --task crosslingual \
  --dialects egy --cpu --max-samples 2 --max-new-tokens 16 \
  --system-prompt-file ../../src/prompts/egy_fewshot_v2.json --out-dir ../../tests/tmp_eval_out
python3 evaluator.py --data-dir ../../tests/smoke_data --llm tiny-test --task mt \
  --dialects egy-eng --cpu --max-samples 2 --max-new-tokens 16 \
  --lora-adapter ../../tests/tmp_dryrun_lora/adapter --out-dir ../../tests/tmp_eval_out

# Rescore and analyze
python3 correct_scores.py --outputs-dir ../../tests/tmp_eval_out --cpu
cd ../.. && python3 src/analyze_results.py --results-dir tests/tmp_eval_out --out-dir tests/tmp_eval_out/analysis
```

### 5. Full GPU Training, Controlled Ablation & `<10B` Model Sweep (A100)

**Prerequisites:** Export `HF_TOKEN` (or store it in Colab Secrets) with accepted access for gated models (`UBC-NLP/NileChat-3B`, `meta-llama/Meta-Llama-3.1-8B-Instruct`, `google/gemma-2-9b-it`, `openlanguagedata/flores_plus`).

**Via Colab Notebooks (`notebooks/`):**
1. [`notebooks/01_eval_baselines_a100.ipynb`](notebooks/01_eval_baselines_a100.ipynb) — FLORES `dev` setup + Baseline (`llama`) & Variant 1 (`nilechat`).
2. [`notebooks/02_train_lora_a100.ipynb`](notebooks/02_train_lora_a100.ipynb) — Native `bfloat16` LoRA training on `ptrdvn/kakugo-arz`.
3. [`notebooks/03_eval_ablations_and_report_a100.ipynb`](notebooks/03_eval_ablations_and_report_a100.ipynb) — Variants 2–4 evaluation, rescoring & report generation.
4. [`notebooks/04_model_sweep_a100.ipynb`](notebooks/04_model_sweep_a100.ipynb) — Full `<10B` off-the-shelf model sweep & combined analysis.

**Via Standalone CLI (Headless GPU Server):**

```bash
export HF_TOKEN="<your_hf_token>"

# 1. Prepare FLORES dev splits (AMIYA compliant)
cd al-qasida/data_processing && python3 download_flores.py --egy-only && python3 create_dataset.py && cd ../..

# 2. Train Variant 3 LoRA adapter on NileChat-3B
python3 src/train_qlora.py --model-id UBC-NLP/NileChat-3B --dataset-path ptrdvn/kakugo-arz \
  --max-samples 10000 --epochs 2 --min-arabic-ratio 0.30 \
  --system-prompt-file src/prompts/egy_system_v1.txt \
  --output-dir outputs/nilechat_lora_egy_s42 --seed 42

# 3. Run resume-safe <10B model sweep (zero-shot + prompted) + rescore + 18-system analysis
python3 src/run_model_sweep.py \
  --models llama nilechat qwen25-3b qwen3-8b gemma2-9b fanar fanar-base karnak \
  --conditions both --tasks monolingual crosslingual mt \
  --existing-results-dir results --out-dir results_sweep --rescore --analyze

# 4. Run statistical rigor (bootstrap CIs/p-values, Pareto plot, qualitative showdown)
python3 src/statistical_rigor.py
```

---

## AI-Assistance Disclosure

In accordance with ACL and course academic integrity guidelines, we disclose that AI coding assistants (Antigravity / Gemini) were used during repository scaffolding, clean refactoring of the vendored `al-qasida` evaluation harness, boilerplate script structuring (`src/train_qlora.py`, `src/analyze_results.py`, `src/statistical_rigor.py`), LaTeX formatting templates, and debugging compatibility issues (`datasets 4.x`, NumPy 2.x `fastText`, multi-model chat templates). All experimental design decisions, AMIYA data selection and compliance checks, Colab A100 training/evaluation runs, error-analysis interpretation, and final paper review are owned and verified by the project team. No benchmark scores or citations were fabricated.
