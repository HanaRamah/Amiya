#!/usr/bin/env python3
"""
Off-the-shelf model sweep orchestrator for AMIYA @ VarDial 2027 (Egyptian Arabic `egy`).

Evaluates <10B open-weights models zero-shot (`<model>`) and with the task-aware
Egyptian Arabic prompt (`<model>_prompt` via `src/prompts/egy_fewshot_v2.json`) across
all three AL-QASIDA tasks (`monolingual`, `crosslingual`, `mt`).

Safety guarantees:
  - Never modifies or overwrites existing teammate outputs in `results/` or `lora_training_logs/`.
  - Automatically skips `(condition, task)` pairs that already exist in `--existing-results-dir`
    (default: `results/`) or `--out-dir` (default: `results_sweep/`) when `--skip-existing` is set.
  - Supports `--dry-run` (prints exact CLI commands) and `--cpu --max-samples N` for local smoke tests.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "al-qasida" / "eval"
DEFAULT_DATA_DIR = REPO_ROOT / "al-qasida" / "data_processing" / "data"
DEFAULT_PROMPT_FILE = REPO_ROOT / "src" / "prompts" / "egy_fewshot_v2.json"
DEFAULT_EXISTING_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_OUT_DIR = REPO_ROOT / "results_sweep"

MT_DIRECTIONS = ["egy-eng", "egy-msa", "eng-egy", "msa-egy"]
ALL_TASKS = ("monolingual", "crosslingual", "mt")

# Expected output CSVs per task for resume-safe completion checks
EXPECTED_METRICS_FILES: Dict[str, List[str]] = {
    "monolingual": [
        "DialectID_HABIBI_egy_metrics.csv",
        "DialectID_FLORES_egy_metrics.csv",
    ],
    "crosslingual": [
        "DialectID_Cohere_egy_metrics.csv",
        "DialectID_Okapi_egy_metrics.csv",
        "DialectID_ShareGPT_egy_metrics.csv",
    ],
    "mt": [f"DialectMT_FLORES_{d}_metrics.csv" for d in MT_DIRECTIONS],
}

MODEL_REGISTRY: Dict[str, Dict[str, object]] = {
    "llama": {
        "hf_id": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "batch_size": 16,
        "gated": True,
    },
    "nilechat": {
        "hf_id": "UBC-NLP/NileChat-3B",
        "batch_size": 32,
        "gated": True,
    },
    "qwen25-3b": {
        "hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "batch_size": 32,
        "gated": False,
    },
    "qwen3-8b": {
        "hf_id": "Qwen/Qwen3-8B",
        "batch_size": 16,
        "gated": False,
    },
    "gemma2-9b": {
        "hf_id": "google/gemma-2-9b-it",
        "batch_size": 16,
        "gated": True,
    },
    "fanar": {
        "hf_id": "QCRI/Fanar-1-9B-Instruct",
        "batch_size": 16,
        "gated": False,
    },
    "fanar-base": {
        "hf_id": "QCRI/Fanar-1-9B",
        "batch_size": 16,
        "gated": False,
    },
    "karnak": {
        "hf_id": "Applied-Innovation-Center/Karnak-6B-v1.0",
        "batch_size": 16,
        "gated": False,
    },
    "tiny-test": {
        "hf_id": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
        "batch_size": 2,
        "gated": False,
    },
}

DEFAULT_SWEEP_MODELS = [
    "llama",
    "nilechat",
    "qwen25-3b",
    "qwen3-8b",
    "gemma2-9b",
    "fanar",
    "fanar-base",
    "karnak",
]


def is_task_complete(
    run_name: str,
    task: str,
    search_dirs: Sequence[Path],
) -> Optional[Path]:
    """Return the completed `<run_name>_<task>` folder if all expected metrics CSVs exist."""
    expected = EXPECTED_METRICS_FILES[task]
    folder_name = f"{run_name}_{task}"
    for root in search_dirs:
        candidate = root / folder_name
        if candidate.is_dir() and all((candidate / fn).exists() for fn in expected):
            return candidate
    return None


def build_eval_command(
    *,
    model_key: str,
    run_name: str,
    task: str,
    data_dir: Path,
    out_dir: Path,
    batch_size: int,
    seed: int,
    prompt_file: Optional[Path] = None,
    use_cpu: bool = False,
    max_samples: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
    mt_dialects: Optional[Sequence[str]] = None,
) -> List[str]:
    cmd = [
        sys.executable,
        str(EVAL_DIR / "evaluator.py"),
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(out_dir),
        "--llm",
        model_key,
        "--run-name",
        run_name,
        "--task",
        task,
        "--batch-size",
        str(batch_size),
        "--seed",
        str(seed),
    ]
    if task == "mt":
        dirs = list(mt_dialects) if mt_dialects else MT_DIRECTIONS
        cmd.extend(["--dialects", *dirs])
    else:
        cmd.extend(["--dialects", "egy"])

    if prompt_file is not None:
        cmd.extend(["--system-prompt-file", str(prompt_file)])
    if use_cpu:
        cmd.append("--cpu")
    if max_samples is not None:
        cmd.extend(["--max-samples", str(max_samples)])
    if max_new_tokens is not None:
        cmd.extend(["--max-new-tokens", str(max_new_tokens)])
    return cmd


def run_cmd(cmd: Sequence[str], cwd: Path, dry_run: bool = False) -> None:
    pretty = " ".join(cmd)
    if dry_run:
        print(f"[DRY-RUN] (cd {cwd} && {pretty})", flush=True)
        return
    print(f"\n$ {pretty}", flush=True)
    subprocess.run(list(cmd), cwd=str(cwd), check=True)


def plan_sweep_jobs(
    models: Sequence[str],
    conditions: str,
    tasks: Sequence[str],
    existing_results_dir: Optional[Path],
    out_dir: Path,
    skip_existing: bool,
) -> Tuple[List[Tuple[str, str, bool, str]], List[Tuple[str, str, Path]]]:
    """Return `(jobs_to_run, skipped_jobs)` where each job is `(model_key, run_name, use_prompt, task)`."""
    cond_pairs: List[Tuple[str, bool]] = []
    if conditions in ("zeroshot", "both"):
        cond_pairs.append(("", False))
    if conditions in ("prompt", "both"):
        cond_pairs.append(("_prompt", True))

    search_dirs: List[Path] = [out_dir]
    if existing_results_dir is not None and existing_results_dir.exists():
        search_dirs.insert(0, existing_results_dir)

    to_run: List[Tuple[str, str, bool, str]] = []
    skipped: List[Tuple[str, str, Path]] = []

    for model_key in models:
        if model_key not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model key '{model_key}'. Supported: {sorted(MODEL_REGISTRY)}"
            )
        for suffix, use_prompt in cond_pairs:
            run_name = f"{model_key}{suffix}"
            for task in tasks:
                existing = (
                    is_task_complete(run_name, task, search_dirs)
                    if skip_existing
                    else None
                )
                if existing is not None:
                    skipped.append((run_name, task, existing))
                else:
                    to_run.append((model_key, run_name, use_prompt, task))
    return to_run, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run off-the-shelf AL-QASIDA model sweep (zero-shot & Egyptian prompt)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_SWEEP_MODELS,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model keys to evaluate (default: all 8 closed-track sweep models).",
    )
    parser.add_argument(
        "--conditions",
        choices=["zeroshot", "prompt", "both"],
        default="both",
        help="Which prompt conditions to run (default: both).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(ALL_TASKS),
        choices=list(ALL_TASKS),
        help="AL-QASIDA tasks to evaluate (default: monolingual crosslingual mt).",
    )
    parser.add_argument(
        "--mt-dialects",
        nargs="+",
        default=None,
        help="Optional subset of MT directions (default: egy-eng egy-msa eng-egy msa-egy).",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=DEFAULT_PROMPT_FILE,
        help="Prompt template JSON/TXT for `<model>_prompt` conditions.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="AL-QASIDA data directory containing mono/, xling/, bi/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for new sweep runs (default: results_sweep/).",
    )
    parser.add_argument(
        "--existing-results-dir",
        type=Path,
        default=DEFAULT_EXISTING_RESULTS_DIR,
        help="Read-only directory of existing runs to reuse/skip (default: results/).",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-run even if `<run>_<task>` already exists.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional global batch size override (default: 32 for 3B, 16 for 6B-9B, 2 on CPU).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode (smoke tests).")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Run correct_scores.py on --out-dir after evaluations finish.",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run src/analyze_results.py combining --existing-results-dir and --out-dir.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without executing.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    existing_dir = args.existing_results_dir.resolve() if args.existing_results_dir else None
    protected_results = (REPO_ROOT / "results").resolve()
    if out_dir == protected_results:
        raise ValueError(
            "Refusing to write sweep outputs directly into protected `results/`. "
            "Use a separate `--out-dir` such as `results_sweep/`."
        )

    prompt_file = args.prompt_file.resolve()
    if args.conditions in ("prompt", "both") and not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    jobs, skipped = plan_sweep_jobs(
        models=args.models,
        conditions=args.conditions,
        tasks=args.tasks,
        existing_results_dir=existing_dir,
        out_dir=out_dir,
        skip_existing=not args.no_skip_existing,
    )

    print("=" * 72)
    print(f"AMIYA Model Sweep | out_dir={out_dir} | dry_run={args.dry_run}")
    print(f"Planned jobs: {len(jobs)} | Skipped (already complete): {len(skipped)}")
    for run_name, task, path in skipped:
        print(f"  [SKIP] {run_name}_{task} (found at {path})")
    print("=" * 72, flush=True)

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (model_key, run_name, use_prompt, task) in enumerate(jobs, start=1):
        meta = MODEL_REGISTRY[model_key]
        bs = (
            args.batch_size
            if args.batch_size is not None
            else (2 if args.cpu else int(meta["batch_size"]))
        )
        print(
            f"\n[{idx}/{len(jobs)}] {run_name} | {task} | hf={meta['hf_id']} | bs={bs}",
            flush=True,
        )
        cmd = build_eval_command(
            model_key=model_key,
            run_name=run_name,
            task=task,
            data_dir=args.data_dir.resolve(),
            out_dir=out_dir,
            batch_size=bs,
            seed=args.seed,
            prompt_file=prompt_file if use_prompt else None,
            use_cpu=args.cpu,
            max_samples=args.max_samples,
            max_new_tokens=args.max_new_tokens,
            mt_dialects=args.mt_dialects,
        )
        t0 = time.time()
        run_cmd(cmd, cwd=EVAL_DIR, dry_run=args.dry_run)
        if not args.dry_run:
            print(
                f"[DONE] {run_name} | {task} finished in {(time.time() - t0) / 60:.1f} min",
                flush=True,
            )

    if args.rescore:
        rescore_cmd = [
            sys.executable,
            str(EVAL_DIR / "correct_scores.py"),
            "--outputs-dir",
            str(out_dir),
        ]
        if args.cpu:
            rescore_cmd.append("--cpu")
        run_cmd(rescore_cmd, cwd=EVAL_DIR, dry_run=args.dry_run)

    if args.analyze:
        analyze_dirs: List[str] = []
        if existing_dir and existing_dir.exists():
            analyze_dirs.append(str(existing_dir))
        analyze_dirs.append(str(out_dir))
        analyze_cmd = [
            sys.executable,
            str(REPO_ROOT / "src" / "analyze_results.py"),
            "--results-dir",
            *analyze_dirs,
            "--out-dir",
            str(out_dir / "analysis"),
        ]
        run_cmd(analyze_cmd, cwd=REPO_ROOT, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
