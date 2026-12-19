# Implementation Plan — AMIYA @ VarDial 2027 (`egy`) Off-the-Shelf Model Sweep

**Branch:** `model-sweep`  
**Track / Scope:** AMIYA CLOSED track (`<10B` parameters), off-the-shelf open-weights evaluation only (zero training code changes; `src/train_qlora.py`, `results/`, and `lora_training_logs/` remain untouched).  
**Benchmark:** AL-QASIDA development splits for Egyptian Arabic (`egy`): `monolingual` (HABIBI, FLORES `dev`), `crosslingual` (Cohere, Okapi, ShareGPT), and `mt` (`egy-eng`, `egy-msa`, `eng-egy`, `msa-egy` on FLORES `dev`).

---

## 1. Repository Architecture Summary

- **`al-qasida/eval/evaluator.py`**: Core vendored & patched AL-QASIDA benchmark harness. Loads a target LLM + scoring models (`AMR-KELEG/Sentence-ALDi`, `AMR-KELEG/NADI2024-baseline`, `facebook/fasttext-language-identification`), runs greedy generation (`do_sample=False`, `max_new_tokens=128`, `seed=42`), computes LID/ALDi/NADI/ADI2 (+ chrF/chrF++/spBLEU for MT), and writes `*_metrics.csv` and `*_samples.csv` via `OutDataOrganizer`.
- **`al-qasida/eval/data_organizers.py`**: `InDataOrganizer` reads split CSVs (with optional `--max-samples` deterministic slicing); `OutDataOrganizer` writes `<out_dir>/<run_name>_<task>/Dialect{ID|MT}_<GENRE>_<dialect>_{metrics,samples}.csv`.
- **`al-qasida/eval/correct_scores.py`**: Re-scores `*_samples.csv` after stripping echoed prompts, sharing ALDi/NADI/fastText lazily across dialects and updating sibling `*_metrics.csv`.
- **`src/prompts/egy_fewshot_v2.json`**: Task-aware Egyptian Arabic prompt template (Masri system instruction + 2 original Masri few-shot turns + `task_overrides` for `mt_to_egy`, `mt_from_egy_to_eng`, and `mt_from_egy_to_msa`). Zero benchmark overlap.
- **`src/analyze_results.py`**: Aggregates `<run>_<task>/*_{metrics,samples}.csv` into `all_metrics_raw.csv`, `variant_summary.csv`, ACL `tables.tex`, 3 matplotlib figures, and `error_analysis/` reports.
- **`results/` & `lora_training_logs/`**: Real A100-80GB outputs for 5 existing systems (`llama`, `nilechat`, `nilechat_prompt`, `nilechat_lora`, `nilechat_lora_prompt`). Reused strictly read-only for comparison.
- **`notebooks/01..03_*_a100.ipynb`**: Thin Colab A100 runners for the original 5-variant ablation.

---

## 2. Bugs & Risks Identified in the Evaluation Path

1. **`_is_chat_model()` misclassifies 3 of the new instruct models as base models** (`al-qasida/eval/evaluator.py:692-702`):
   - Only checks `"instruct"`, `"chat"`, `"nilechat"` in the HF model ID.
   - Fails for `qwen3-8b` (`Qwen/Qwen3-8B`), `gemma2-9b` (`google/gemma-2-9b-it`), and `karnak` (`Applied-Innovation-Center/Karnak-6B-v1.0`, which is a `Qwen3ForCausalLM` SFT model with `chat_template.jinja`). Without a fix, all three would be evaluated as raw text-completion models without chat templates.
2. **`Qwen/Qwen3-8B` defaults to thinking mode (`enable_thinking=True`)**:
   - Verified directly in `Qwen/Qwen3-8B`'s `tokenizer_config.json`: its chat template has `enable_thinking` defaulting to `True`.
   - Under AL-QASIDA's 128-token generation cap, English `<think>...</think>` reasoning burns the entire budget and collapses LID/ADI2/MT.
   - Fix: explicitly pass `enable_thinking=False` when the chat template supports it (and defensively strip any residual `<think>...</think>` block from decoded generations).
3. **`google/gemma-2-9b-it` rejects `role="system"`**:
   - Gemma 2's Jinja chat template raises `TemplateError: System role not supported` on `messages[0]["role"] == "system"`, which crashes `gemma2-9b_prompt` with `egy_fewshot_v2.json`.
   - Note: `QCRI/Fanar-1-9B-Instruct` (also `Gemma2ForCausalLM`) *does* support `role="system"` in its custom `chat_template`, while `QCRI/Fanar-1-9B` (`fanar-base`) has `chat_template=None` (true base model).
   - Fix: implement a generic `render_chat_prompt()` helper that attempts `apply_chat_template` natively and, if a template error rejects the `system` role, automatically folds the system prompt into the first `user` message (`f"{system}\n\n{user}"`).
4. **`pipeline("text-generation")` fragility & `generation_config` warnings**:
   - `pipeline("text-generation")` does not forward `enable_thinking=False` or custom system-role fallback, and can emit warnings/errors under `transformers` 4.5x/5.x when `do_sample=False` conflicts with model `generation_config.json` defaults (`temperature`, `top_p`, `top_k`).
   - Fix: render prompts via `render_chat_prompt()` and run batched `model.generate()` directly (with `add_special_tokens=False` for pre-rendered chat strings, `add_special_tokens=True` for raw base-model strings, and clean greedy `generation_config` handling), slicing `generated_ids[:, input_len:]` directly.
5. **Redundant LLM + scorer reloading across splits**:
   - `run_evaluation()` previously instantiated and destroyed `BaseEvaluator` (reloading the 8B/9B LLM + ALDi + NADI + fastText) on *every* `(genre, dialect)` split (9 full reloads per condition).
   - Fix: instantiate the evaluator once per `llm` per task run and update `dialect`/`target_lang`/`mt_direction` between splits while keeping `gc.collect()` and `torch.cuda.empty_cache()`.
6. **`correct_scores.py` MT prompt-stripping gap**:
   - `ScoreCorrector.redo_eval()` stripped echoed prompts locally inside the loop for LID/ALDi/NADI, but passed the unstripped `completions` list to `spbleu_corpus_score` / `chrf_corpus_score` / `chrfpp_corpus_score`.
   - Fix: return stripped completions from `redo_eval()` and pass them to the MT sacrebleu scorers (especially important for base models like `fanar-base`). Existing `results/` files are never touched.
7. **`transformers` minimum version for Qwen3**:
   - `Qwen/Qwen3-8B` and `Applied-Innovation-Center/Karnak-6B-v1.0` both use `Qwen3ForCausalLM`, which requires `transformers>=4.51.0` (repo `requirements.txt` currently states `>=4.49.0`). We will bump `requirements.txt` to `transformers>=4.51.0`.
8. **Analysis script scalability & read-only preservation of `results/`**:
   - `src/analyze_results.py` only knew the original 5 run labels, accepted only one `--results-dir`, and used fixed chart widths.
   - Fix: allow multiple `--results-dir` arguments (e.g., `--results-dir results results_sweep --out-dir results_sweep/analysis`) so existing `results/` stays completely read-only while being compared side-by-side with new sweep runs; add labels/ordering for all sweep models, dynamic chart sizing, and a `prompt_lift_summary.csv` table (`<model>_prompt` minus `<model>`).

---

## 3. Target Model Matrix & Assumptions

| Model Key | Hugging Face Model ID | Params | Type | Gated? | Default A100 Batch Size | Existing in `results/` | New Conditions to Run |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :--- |
| `llama` | `meta-llama/Meta-Llama-3.1-8B-Instruct` | 8B | Chat | Yes | 16 | `llama` | `llama_prompt` |
| `nilechat` | `UBC-NLP/NileChat-3B` | 3B | Chat | Yes | 32 | `nilechat`, `nilechat_prompt` (+ LoRA) | *(reuse as-is)* |
| `qwen25-3b` | `Qwen/Qwen2.5-3B-Instruct` | 3B | Chat (control) | No | 32 | None | `qwen25-3b`, `qwen25-3b_prompt` |
| `qwen3-8b` | `Qwen/Qwen3-8B` | 8B | Chat (`enable_thinking=False`) | No | 16 | None | `qwen3-8b`, `qwen3-8b_prompt` |
| `gemma2-9b` | `google/gemma-2-9b-it` | 9B | Chat (system folded into user) | Yes | 16 | None | `gemma2-9b`, `gemma2-9b_prompt` |
| `fanar` | `QCRI/Fanar-1-9B-Instruct` | 9B | Chat | No | 16 | None | `fanar`, `fanar_prompt` |
| `fanar-base` | `QCRI/Fanar-1-9B` | 9B | Base completion (`Q:/A:`) | No | 16 | None | `fanar-base`, `fanar-base_prompt` |
| `karnak` | `Applied-Innovation-Center/Karnak-6B-v1.0` | 6B | Chat (`Qwen3ForCausalLM`) | No | 16 | None | `karnak`, `karnak_prompt` |

**Assumptions:**
1. All new sweep conditions use the exact same evaluation protocol as the teammate's runs: `seed=42`, greedy decoding (`do_sample=False`), `max_new_tokens=128`, `bfloat16` on A100, and `src/prompts/egy_fewshot_v2.json` for `<model>_prompt`.
2. `fanar-base` is a non-chat base model (`chat_template=None`); zero-shot sends raw prompts, and `fanar-base_prompt` uses the existing plain-text `system + Q:/A:` few-shot formatter in `_build_formatted_prompts()`.
3. Existing `results/` and `lora_training_logs/` are never modified or overwritten. New sweep outputs default to `results_sweep/` (locally) and `/content/drive/MyDrive/AMIYA_VarDial2027_EGY/results_sweep/` (on Colab).
4. Resume-safe execution: the sweep runner checks whether all expected `*_metrics.csv` and `*_samples.csv` files already exist for a `(condition, task)` before running, allowing safe resume after Colab disconnects (`--skip-existing`).

---

## 4. Concrete Implementation Steps

1. **Patch `al-qasida/eval/evaluator.py`**:
   - Register `qwen25-3b`, `qwen3-8b`, `gemma2-9b`, `fanar`, `fanar-base`, `karnak` in `SUPPORTED_MODELS`, `MOD2HF_NAME`, and `CHAT_MODELS` / `BASE_MODELS`.
   - Fix `_is_chat_model()` to explicitly recognize all chat models (`qwen25-3b`, `qwen3-8b`, `gemma2-9b`, `fanar`, `karnak`, `nilechat`, `llama`, `tiny-test`, etc.) and base models (`fanar-base`, `llama-base`).
   - Add `render_chat_prompt()` with automatic `enable_thinking=False` support and automatic `system`→first-`user` fallback for templates that disallow `role="system"` (e.g., Gemma-2).
   - Add defensive `<think>...</think>` stripping on decoded outputs.
   - Replace `pipeline("text-generation")` call in `run_hf_pipeline()` with clean batched `model.generate()` using rendered prompts and clean greedy `generation_config`.
   - Reuse loaded `BaseEvaluator` (LLM + ALDi/NADI/fastText) across splits within a single `run_evaluation()` invocation.
2. **Patch `al-qasida/eval/correct_scores.py`**:
   - Return stripped completions from `redo_eval()` and use them when recomputing MT chrF/chrF++/spBLEU.
3. **Create `src/run_model_sweep.py`**:
   - Reproducible CLI orchestrator for the full off-the-shelf model sweep with `--models`, `--conditions` (`zeroshot`, `prompt`, `both`), `--tasks`, `--out-dir`, `--skip-existing`, `--dry-run` (prints exact commands without running), `--cpu`, `--max-samples`, `--max-new-tokens`, and optional `--rescore` + `--analyze`.
4. **Update `src/analyze_results.py`**:
   - Accept multiple `--results-dir` paths (`nargs="+"`, default `["results"]`) so `results/` is merged read-only with `results_sweep/`.
   - Add canonical ordering and display labels for all sweep models (`<model>` and `<model>_prompt`).
   - Dynamically scale matplotlib figure sizes for 15+ systems.
   - Export `prompt_lift_summary.csv` comparing `<model>_prompt` vs. `<model>` deltas across Mono ADI2, Xling ADI2, Avg MT chrF++, and To-EGY MT ADI2.
5. **Create `notebooks/04_model_sweep_a100.ipynb`** & bump `requirements.txt` (`transformers>=4.51.0`):
   - Thin Colab A100 runner for the off-the-shelf sweep (with gated-model preflight check, FLORES `dev` check, Drive sync to `results_sweep/`, `correct_scores.py`, and combined `analyze_results.py`).
6. **Create & Run Local CPU / Tokenizer Smoke Tests (`tests/test_model_sweep_smoke.py`)**:
   - Tokenizer-only chat-template verification on real public HF tokenizers (`Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen3-8B`, `QCRI/Fanar-1-9B-Instruct`, `QCRI/Fanar-1-9B`, `Applied-Innovation-Center/Karnak-6B-v1.0`) + synthetic Gemma-2 no-system-role Jinja template test: verifies `enable_thinking=False`, `system`-role folding, task-aware MT routing (`egy-eng`, `egy-msa`, `eng-egy`, `msa-egy`), and base-model formatting.
   - End-to-end CPU smoke test using `tiny-test` (`--cpu --max-samples 2 --max-new-tokens 16`) across `monolingual`, `crosslingual`, and `mt` (zero-shot + `egy_fewshot_v2.json`), followed by `correct_scores.py` and `src/analyze_results.py --results-dir results <tmp_dir> --out-dir <tmp_analysis>` (verifying `results/` is untouched and combined analysis succeeds).
   - Dry-run check of `src/run_model_sweep.py --dry-run`.
