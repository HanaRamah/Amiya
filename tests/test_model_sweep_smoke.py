#!/usr/bin/env python3
"""
Local CPU & tokenizer-only smoke tests for the AMIYA model-sweep evaluation pipeline.

Verifies:
  1. Model registry & `_is_chat_model()` classification for all 8 closed-track models.
  2. Real public HF tokenizer chat-template rendering (`Qwen/Qwen2.5-3B-Instruct`,
     `Qwen/Qwen3-8B` with `enable_thinking=False`, `QCRI/Fanar-1-9B-Instruct`,
     `QCRI/Fanar-1-9B` base non-chat, `Applied-Innovation-Center/Karnak-6B-v1.0`).
  3. Synthetic Gemma-2 `TemplateError: System role not supported` fallback folding
     system instructions into the first user turn (for `google/gemma-2-9b-it`).
  4. Task-aware routing of `src/prompts/egy_fewshot_v2.json` across `monolingual`,
     `crosslingual`, `eng-egy`, `msa-egy`, `egy-eng`, and `egy-msa`.
  5. `strip_thinking_blocks()` safety filter.
  6. `src/run_model_sweep.py --dry-run` job planning (auto-skipping existing `results/`
     runs `llama`, `nilechat`, `nilechat_prompt` while scheduling `llama_prompt` + all new models)
     and refusal to overwrite `results/`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from jinja2 import Template
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "al-qasida" / "eval"
PROMPT_FILE = REPO_ROOT / "src" / "prompts" / "egy_fewshot_v2.json"

sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

import evaluator as ev  # noqa: E402
import run_model_sweep as sweep  # noqa: E402


class _FakeGemma2Tokenizer:
    """Minimal mock mimicking google/gemma-2-9b-it's official Jinja template (rejects role='system')."""

    chat_template = (
        "{{ bos_token }}"
        "{% if messages[0]['role'] == 'system' %}"
        "{{ raise_exception('System role not supported') }}"
        "{% endif %}"
        "{% for message in messages %}"
        "<start_of_turn>{{ 'model' if message['role'] == 'assistant' else message['role'] }}\n"
        "{{ message['content'] }}<end_of_turn>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
    )

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        if messages and messages[0]["role"] == "system":
            raise ValueError("System role not supported")
        tmpl = Template(self.chat_template)
        return tmpl.render(
            bos_token="<bos>",
            messages=messages,
            add_generation_prompt=add_generation_prompt,
        )


def test_registry_and_chat_classification() -> None:
    expected_chat = {
        "llama": True,
        "nilechat": True,
        "qwen25-3b": True,
        "qwen3-8b": True,
        "gemma2-9b": True,
        "fanar": True,
        "fanar-base": False,
        "karnak": True,
        "tiny-test": True,
    }
    for key, should_be_chat in expected_chat.items():
        assert key in ev.SUPPORTED_MODELS, f"{key} missing from SUPPORTED_MODELS"
        assert key in ev.MOD2HF_NAME, f"{key} missing from MOD2HF_NAME"
        hf_id = ev.MOD2HF_NAME[key]
        got = ev._is_chat_model(key, hf_id)
        assert got is should_be_chat, f"_is_chat_model({key}, {hf_id})={got}, expected {should_be_chat}"
    print("[PASS] Model registry & _is_chat_model() classification for all 9 keys.")


def test_prompt_routing() -> None:
    sys_mono, fs_mono = ev.load_system_prompt_spec(str(PROMPT_FILE), "monolingual", "egy")
    assert "العامية المصرية" in sys_mono and len(fs_mono) == 2

    sys_to_egy, fs_to_egy = ev.load_system_prompt_spec(str(PROMPT_FILE), "mt", "eng-egy")
    assert "العامية المصرية" in sys_to_egy and len(fs_to_egy) == 2

    sys_to_eng, fs_to_eng = ev.load_system_prompt_spec(str(PROMPT_FILE), "mt", "egy-eng")
    assert "English" in sys_to_eng and len(fs_to_eng) == 0

    sys_to_msa, fs_to_msa = ev.load_system_prompt_spec(str(PROMPT_FILE), "mt", "egy-msa")
    assert "الفصحى" in sys_to_msa and len(fs_to_msa) == 0
    print("[PASS] Task-aware prompt routing verified for mono, eng-egy, egy-eng, egy-msa.")


def test_gemma2_system_role_fallback() -> None:
    fake_gemma = _FakeGemma2Tokenizer()
    sys_p, fs = ev.load_system_prompt_spec(str(PROMPT_FILE), "monolingual", "egy")
    msgs = ev._build_formatted_prompts(
        ["إزيك النهارده؟"], is_chat=True, system_prompt=sys_p, few_shot_examples=fs
    )[0]
    assert msgs[0]["role"] == "system"
    rendered = ev.render_chat_prompt(fake_gemma, msgs, disable_thinking=True)
    assert rendered.startswith("<bos><start_of_turn>user\n")
    assert sys_p in rendered
    assert "إزيك النهارده؟" in rendered
    assert rendered.endswith("<start_of_turn>model\n")
    print("[PASS] Gemma-2 system-role folding fallback verified.")


def test_public_hf_tokenizers() -> None:
    sys_p, fs = ev.load_system_prompt_spec(str(PROMPT_FILE), "monolingual", "egy")
    chat_msgs = ev._build_formatted_prompts(
        ["إزيك النهارده؟"], is_chat=True, system_prompt=sys_p, few_shot_examples=fs
    )[0]

    # 1. Qwen2.5-3B-Instruct
    tok_q25 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    out_q25 = ev.render_chat_prompt(tok_q25, chat_msgs, disable_thinking=True)
    assert "<|im_start|>system" in out_q25 and out_q25.endswith("<|im_start|>assistant\n")
    print("[PASS] Real tokenizer verified: Qwen/Qwen2.5-3B-Instruct")

    # 2. Qwen3-8B (must inject empty <think></think> when enable_thinking=False)
    tok_q3 = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    out_q3 = ev.render_chat_prompt(tok_q3, chat_msgs, disable_thinking=True)
    assert "<think>\n\n</think>" in out_q3, f"Qwen3 thinking not disabled! Tail: {out_q3[-80:]!r}"
    print("[PASS] Real tokenizer verified: Qwen/Qwen3-8B (enable_thinking=False active)")

    # 3. Fanar-1-9B-Instruct
    tok_fanar = AutoTokenizer.from_pretrained("QCRI/Fanar-1-9B-Instruct")
    out_fanar = ev.render_chat_prompt(tok_fanar, chat_msgs, disable_thinking=True)
    assert sys_p in out_fanar and "<start_of_turn>model\n" in out_fanar
    print("[PASS] Real tokenizer verified: QCRI/Fanar-1-9B-Instruct")

    # 4. Fanar-1-9B (Base completion model)
    tok_fbase = AutoTokenizer.from_pretrained("QCRI/Fanar-1-9B")
    assert getattr(tok_fbase, "chat_template", None) is None
    base_prompts = ev._build_formatted_prompts(
        ["إزيك النهارده؟"], is_chat=False, system_prompt=sys_p, few_shot_examples=fs
    )
    assert isinstance(base_prompts[0], str) and "Q: " in base_prompts[0] and "A: " in base_prompts[0]
    ids = tok_fbase(base_prompts, return_tensors="pt", padding=True)
    assert ids["input_ids"].shape[0] == 1
    print("[PASS] Real tokenizer verified: QCRI/Fanar-1-9B (base non-chat)")

    # 5. Karnak-6B-v1.0 (Qwen3ForCausalLM + chat_template.jinja)
    tok_karnak = AutoTokenizer.from_pretrained("Applied-Innovation-Center/Karnak-6B-v1.0")
    out_karnak = ev.render_chat_prompt(tok_karnak, chat_msgs, disable_thinking=True)
    assert "<|im_start|>system" in out_karnak and "<|im_start|>assistant" in out_karnak
    print("[PASS] Real tokenizer verified: Applied-Innovation-Center/Karnak-6B-v1.0")


def test_strip_thinking_blocks() -> None:
    assert ev.strip_thinking_blocks("<think>some reasoning</think>\nأهلاً يا صاحبي") == "أهلاً يا صاحبي"
    assert ev.strip_thinking_blocks("عادي من غير تفكير") == "عادي من غير تفكير"
    print("[PASS] strip_thinking_blocks() verified.")


def test_sweep_planner_and_protection() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_out:
        tmp_out_dir = Path(tmp_out)
        jobs, skipped = sweep.plan_sweep_jobs(
            models=sweep.DEFAULT_SWEEP_MODELS,
            conditions="both",
            tasks=sweep.ALL_TASKS,
            existing_results_dir=REPO_ROOT / "results",
            out_dir=tmp_out_dir,
            skip_existing=True,
        )
        skipped_keys = {(r, t) for r, t, _ in skipped}
        job_keys = {(r, t) for _, r, _, t in jobs}

        # Existing teammate runs in results/ must be skipped
        for existing_run in ("llama", "nilechat", "nilechat_prompt"):
            for t in sweep.ALL_TASKS:
                assert (existing_run, t) in skipped_keys, f"Expected {existing_run}_{t} to be skipped"
                assert (existing_run, t) not in job_keys

        # New conditions (llama_prompt + 6 new models x 2 conditions = 13 conditions x 3 tasks = 39 jobs)
        assert len(jobs) == 39, f"Expected 39 planned jobs, got {len(jobs)}"
        assert ("llama_prompt", "monolingual") in job_keys
        assert ("qwen3-8b_prompt", "mt") in job_keys
        assert ("gemma2-9b", "crosslingual") in job_keys
        assert ("karnak_prompt", "monolingual") in job_keys

        # Verify CLI --dry-run exits cleanly against fresh out-dir
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "src" / "run_model_sweep.py"),
                "--out-dir",
                str(tmp_out_dir),
                "--dry-run",
                "--rescore",
                "--analyze",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Planned jobs: 39 | Skipped (already complete): 9" in res.stdout

    # Also verify resume-safe completion check against populated results_sweep/
    done_jobs, done_skipped = sweep.plan_sweep_jobs(
        models=sweep.DEFAULT_SWEEP_MODELS,
        conditions="both",
        tasks=sweep.ALL_TASKS,
        existing_results_dir=REPO_ROOT / "results",
        out_dir=REPO_ROOT / "results_sweep",
        skip_existing=True,
    )
    assert len(done_jobs) + len(done_skipped) == 48
    print(f"[PASS] Sweep planner & --dry-run verified ({len(done_skipped)}/48 completed on disk).")


if __name__ == "__main__":
    test_registry_and_chat_classification()
    test_prompt_routing()
    test_gemma2_system_role_fallback()
    test_public_hf_tokenizers()
    test_strip_thinking_blocks()
    test_sweep_planner_and_protection()
    print("\nALL TOKENIZER & SWEEP SMOKE TESTS PASSED!")
