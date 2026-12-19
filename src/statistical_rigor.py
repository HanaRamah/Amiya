#!/usr/bin/env python3
"""
Statistical Rigor, Pareto Frontier Visualization, and Qualitative Showdown
for the AMIYA Shared Task (VarDial 2027) — Egyptian Arabic (`egy`).

Computes:
  1. Stratified Paired Bootstrap Significance Tests (B=10,000, seed=42)
     on all 23,382 per-sample AL-QASIDA outputs across all 18 systems:
       - Monolingual ADI2 (stratified across HABIBI N=100, FLORES N=100)
       - Cross-lingual ADI2 (stratified across Cohere N=99, Okapi N=100, ShareGPT N=100)
       - To-EGY MT ADI2 (stratified across eng-egy N=200, msa-egy N=200)
       - Average MT sentence chrF++ (stratified across all 4 MT directions, N=800)
     Reports exact observed deltas, 95% bootstrap percentile CIs, and two-sided p-values
     for: (a) all 9 Zero-Shot -> +EGY Prompt pairs, and (b) key head-to-head system pairs.
  2. Publication-Ready Zero-Shot -> Prompted Pareto Frontier Figure
     (`fig_pareto_frontier.png`) plotting MT adequacy (Avg MT chrF++) against
     Cross-lingual ADI2 (left) and Monolingual ADI2 (right) across all 18 systems,
     highlighting prompt-lift trajectories, LoRA negative transfer, and Pareto frontiers.
  3. Real Side-by-Side Qualitative Showdown (`qualitative_showdown.md` & `.json`)
     comparing Fanar-1-9B-Base, Fanar-1-9B-IT, Llama-3.1-8B (ZS & Prompt),
     Gemma-2-9B-IT + Prompt, NileChat-3B + Prompt, and Karnak-6B-v1.0 + Prompt
     on identical benchmark prompts (Cross-lingual, Monolingual, and eng-egy MT).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_results import (
    VARIANT_LABELS,
    discover_result_files,
    parse_metric_filename,
)

# ---------------------------------------------------------------------------
# Data Loading Helpers
# ---------------------------------------------------------------------------

def load_paired_samples(
    results_dirs: Sequence[Path],
) -> Dict[str, Dict[Tuple[str, str, str], pd.DataFrame]]:
    """Load all `*_samples.csv` indexed as data[run_name][(task, genre, dialect)]."""
    entries = discover_result_files(results_dirs, suffix="samples")
    data: Dict[str, Dict[Tuple[str, str, str], pd.DataFrame]] = {}
    for run_name, task, csv_path in entries:
        _, genre, dialect = parse_metric_filename(csv_path.name)
        df = pd.read_csv(csv_path)
        data.setdefault(run_name, {})[(task, genre, dialect)] = df
    return data


# ---------------------------------------------------------------------------
# Stratified Paired Bootstrap Significance Testing
# ---------------------------------------------------------------------------

def stratified_paired_bootstrap(
    splits_a: List[np.ndarray],
    splits_b: List[np.ndarray],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap for the macro-average difference mean(B) - mean(A).

    Resamples indices *with replacement* identically for system A and system B
    within each stratum (genre or MT direction), preserving exact macro-averaging
    weights matching `variant_summary.csv`.
    """
    assert len(splits_a) == len(splits_b) and len(splits_a) > 0
    rng = np.random.default_rng(seed)

    # Observed macro means and delta
    mean_a = float(np.mean([np.mean(x) for x in splits_a]))
    mean_b = float(np.mean([np.mean(x) for x in splits_b]))
    obs_delta = mean_b - mean_a

    # Vectorized bootstrap in chunks to keep RAM tiny and speed blazing fast
    n_strata = len(splits_a)
    boot_deltas = np.zeros(n_boot, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        bs = end - start
        stratum_diffs = np.zeros((n_strata, bs), dtype=np.float64)
        for s_idx, (arr_a, arr_b) in enumerate(zip(splits_a, splits_b)):
            assert len(arr_a) == len(arr_b), (
                f"Paired length mismatch in stratum {s_idx}: {len(arr_a)} vs {len(arr_b)}"
            )
            n = len(arr_a)
            diff = arr_b - arr_a
            idx = rng.integers(0, n, size=(bs, n))
            stratum_diffs[s_idx] = diff[idx].mean(axis=1)
        boot_deltas[start:end] = stratum_diffs.mean(axis=0)

    ci_low = float(np.percentile(boot_deltas, 2.5))
    ci_high = float(np.percentile(boot_deltas, 97.5))

    # Two-sided paired bootstrap p-value via centered null distribution
    # (equivalent to testing H0: E[delta] = 0 without assuming normality)
    centered = boot_deltas - np.mean(boot_deltas)
    p_val = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1.0) / (n_boot + 1.0))

    # Also compute directional exceedance count for sanity
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": obs_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "n_samples": int(sum(len(x) for x in splits_a)),
        "n_boot": int(n_boot),
    }


def extract_metric_strata(
    samples: Dict[str, Dict[Tuple[str, str, str], pd.DataFrame]],
    run_a: str,
    run_b: str,
    metric_key: str,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return paired per-stratum arrays for `metric_key`."""
    if metric_key == "mono_adi2":
        keys = [
            ("monolingual", "FLORES", "egy"),
            ("monolingual", "HABIBI", "egy"),
        ]
        col = "score"
    elif metric_key == "xling_adi2":
        keys = [
            ("crosslingual", "Cohere", "egy"),
            ("crosslingual", "Okapi", "egy"),
            ("crosslingual", "ShareGPT", "egy"),
        ]
        col = "score"
    elif metric_key == "mt_to_egy_adi2":
        keys = [
            ("mt", "FLORES", "eng-egy"),
            ("mt", "FLORES", "msa-egy"),
        ]
        col = "score"
    elif metric_key == "mt_avg_chrfpp_sent":
        keys = [
            ("mt", "FLORES", "egy-eng"),
            ("mt", "FLORES", "egy-msa"),
            ("mt", "FLORES", "eng-egy"),
            ("mt", "FLORES", "msa-egy"),
        ]
        col = "chrf++"
    else:
        raise ValueError(f"Unknown metric_key: {metric_key}")

    splits_a, splits_b = [], []
    for k in keys:
        df_a = samples[run_a][k]
        df_b = samples[run_b][k]
        arr_a = pd.to_numeric(df_a[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        arr_b = pd.to_numeric(df_b[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        splits_a.append(arr_a)
        splits_b.append(arr_b)
    return splits_a, splits_b


def format_p_value(p: float) -> str:
    if p < 0.001:
        return "<0.001***"
    if p < 0.01:
        return f"{p:.4f}**"
    if p < 0.05:
        return f"{p:.4f}*"
    return f"{p:.3f} (ns)"


def run_bootstrap_suite(
    samples: Dict[str, Dict[Tuple[str, str, str], pd.DataFrame]],
    out_dir: Path,
    n_boot: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Run paired bootstrap tests for all 9 prompt-lift pairs + key head-to-head pairs."""
    comparisons: List[Tuple[str, str, str, str]] = []

    # Group 1: All 9 Zero-Shot -> +EGY Prompt pairs
    base_models = [
        "llama",
        "nilechat",
        "nilechat_lora",
        "qwen25-3b",
        "qwen3-8b",
        "gemma2-9b",
        "fanar",
        "fanar-base",
        "karnak",
    ]
    for m in base_models:
        if m in samples and f"{m}_prompt" in samples:
            comparisons.append(
                ("prompt_lift", m, f"{m}_prompt", f"{VARIANT_LABELS.get(m, m)} -> +Prompt")
            )

    # Group 2: Key Research-Question Head-to-Head Comparisons
    h2h = [
        ("llama", "nilechat", "RQ1: NileChat-3B (ZS) vs Llama-3.1-8B (ZS)"),
        ("llama_prompt", "nilechat_prompt", "RQ1-Prompted: NileChat-3B + Prompt vs Llama-3.1-8B + Prompt"),
        ("qwen25-3b", "nilechat", "Backbone Control: NileChat-3B (ZS) vs Qwen2.5-3B (ZS)"),
        ("nilechat", "nilechat_lora", "RQ3: NileChat-3B + LoRA vs NileChat-3B (ZS)"),
        ("nilechat_prompt", "nilechat_lora", "RQ3 Trade-off: NileChat-3B + LoRA vs NileChat-3B + Prompt"),
        ("nilechat_prompt", "karnak_prompt", "Sweep vs Controlled: Karnak-6B + Prompt vs NileChat-3B + Prompt"),
        ("gemma2-9b_prompt", "karnak_prompt", "Sweep Top-2: Karnak-6B + Prompt vs Gemma-2-9B + Prompt"),
        ("llama_prompt", "karnak_prompt", "Best <10B vs Baseline: Karnak-6B + Prompt vs Llama-3.1-8B + Prompt"),
        ("fanar", "fanar-base", "Post-Training MSA Bias: Fanar-1-9B-Base (ZS) vs Fanar-1-9B-IT (ZS)"),
    ]
    for run_a, run_b, desc in h2h:
        if run_a in samples and run_b in samples:
            comparisons.append(("head_to_head", run_a, run_b, desc))

    metrics = [
        ("mono_adi2", "Monolingual ADI2"),
        ("xling_adi2", "Cross-lingual ADI2"),
        ("mt_to_egy_adi2", "To-EGY MT ADI2"),
        ("mt_avg_chrfpp_sent", "Avg MT Sent-chrF++"),
    ]

    rows = []
    for group, run_a, run_b, desc in comparisons:
        for m_idx, (metric_key, metric_label) in enumerate(metrics):
            splits_a, splits_b = extract_metric_strata(samples, run_a, run_b, metric_key)
            res = stratified_paired_bootstrap(
                splits_a, splits_b, n_boot=n_boot, seed=seed + m_idx
            )
            rows.append(
                {
                    "group": group,
                    "comparison": desc,
                    "run_a": run_a,
                    "run_b": run_b,
                    "metric": metric_key,
                    "metric_label": metric_label,
                    "mean_a": res["mean_a"],
                    "mean_b": res["mean_b"],
                    "delta": res["delta"],
                    "ci_low": res["ci_low"],
                    "ci_high": res["ci_high"],
                    "p_value": res["p_value"],
                    "sig": format_p_value(res["p_value"]),
                    "n_samples": res["n_samples"],
                    "n_boot": res["n_boot"],
                }
            )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "bootstrap_significance.csv", index=False)

    # Also write a compact human-readable Markdown summary
    md_lines = [
        "# Stratified Paired Bootstrap Significance Tests (`B = 10,000`, seed `42`)",
        "",
        "Significance codes: `***` $p < 0.001$, `**` $p < 0.01$, `*` $p < 0.05$, `(ns)` not significant.",
        "",
        "## 1. Zero-Shot → `+ EGY Prompt` Significance Across All 9 Pairs",
        "",
        "| Model Pair | Mono ADI2 Δ [95% CI] ($p$) | Xling ADI2 Δ [95% CI] ($p$) | To-EGY MT ADI2 Δ [95% CI] ($p$) | Avg MT Sent-chrF++ Δ [95% CI] ($p$) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for group_name, section_header in [
        ("prompt_lift", None),
        ("head_to_head", "## 2. Key Head-to-Head System Comparisons"),
    ]:
        if section_header:
            md_lines.extend(
                [
                    "",
                    section_header,
                    "",
                    "| Comparison (`B` minus `A`) | Mono ADI2 Δ [95% CI] ($p$) | Xling ADI2 Δ [95% CI] ($p$) | To-EGY MT ADI2 Δ [95% CI] ($p$) | Avg MT Sent-chrF++ Δ [95% CI] ($p$) |",
                    "| :--- | :---: | :---: | :---: | :---: |",
                ]
            )
        sub = df[df["group"] == group_name]
        for desc in sub["comparison"].drop_duplicates():
            csub = sub[sub["comparison"] == desc].set_index("metric")
            cells = []
            for mk in ("mono_adi2", "xling_adi2", "mt_to_egy_adi2", "mt_avg_chrfpp_sent"):
                r = csub.loc[mk]
                cells.append(
                    f"`{r['delta']:+.3f}` [`{r['ci_low']:+.3f}`, `{r['ci_high']:+.3f}`] ({r['sig']})"
                )
            md_lines.append(f"| {desc} | " + " | ".join(cells) + " |")

    (out_dir / "bootstrap_significance.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return df


# ---------------------------------------------------------------------------
# Pareto Frontier Visualization
# ---------------------------------------------------------------------------

def compute_pareto_frontier(points: List[Tuple[float, float, str]]) -> List[Tuple[float, float, str]]:
    """Compute upper-right Pareto frontier (maximizing both x and y)."""
    sorted_pts = sorted(points, key=lambda t: (-t[0], -t[1]))
    frontier = []
    max_y = -1e9
    for x, y, name in sorted_pts:
        if y > max_y + 1e-9:
            frontier.append((x, y, name))
            max_y = y
    # Return sorted left-to-right by x for clean plotting
    return sorted(frontier, key=lambda t: t[0])


def plot_pareto_frontier(
    summary_df: pd.DataFrame,
    out_paths: Sequence[Path],
) -> None:
    """Create a 2-panel publication Pareto frontier plot across all 18 systems."""
    df = summary_df.set_index("run_name")

    # Distinct, colorblind-friendly palette per model family
    family_colors = {
        "llama": "#D62728",          # crimson red
        "nilechat": "#1F77B4",       # royal blue
        "nilechat_lora": "#17BECF",  # cyan / teal
        "qwen25-3b": "#7F7F7F",      # slate gray
        "qwen3-8b": "#9467BD",       # purple
        "gemma2-9b": "#2CA02C",      # emerald green
        "fanar": "#FF7F0E",          # vivid orange
        "fanar-base": "#8C564B",     # brown
        "karnak": "#E377C2",         # magenta / rose (highlighted star)
    }
    short_names = {
        "llama": "Llama-3.1-8B",
        "nilechat": "NileChat-3B",
        "nilechat_lora": "NileChat+LoRA",
        "qwen25-3b": "Qwen2.5-3B",
        "qwen3-8b": "Qwen3-8B",
        "gemma2-9b": "Gemma-2-9B",
        "fanar": "Fanar-1-IT",
        "fanar-base": "Fanar-1-Base",
        "karnak": "Karnak-6B",
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.4), sharex=True)

    panels = [
        (
            axes[0],
            "xling_adi2",
            "Cross-lingual Dialect Fidelity (ADI2)",
            "(a) MT Adequacy vs. Cross-lingual ADI2 (All 18 Systems)",
            # Manual label offsets (dx, dy) in points for zero collisions
            {
                "karnak_prompt": (-16, 11),
                "karnak": (8, 1),
                "nilechat_prompt": (-92, 6),
                "nilechat": (-88, -12),
                "gemma2-9b_prompt": (-98, 4),
                "gemma2-9b": (-84, -12),
                "fanar_prompt": (-28, 15),
                "fanar": (8, -4),
                "fanar-base_prompt": (8, 5),
                "fanar-base": (8, 4),
                "nilechat_lora_prompt": (-34, 11),
                "nilechat_lora": (-36, -15),
                "qwen25-3b_prompt": (-82, 4),
                "qwen25-3b": (-68, 6),
                "qwen3-8b_prompt": (8, 3),
                "qwen3-8b": (8, -10),
                "llama_prompt": (-88, 6),
                "llama": (-78, -12),
            },
        ),
        (
            axes[1],
            "mono_adi2",
            "Monolingual Dialect Fidelity (ADI2)",
            "(b) MT Adequacy vs. Monolingual ADI2 (All 18 Systems)",
            {
                "karnak_prompt": (10, -10),
                "karnak": (8, -3),
                "nilechat_prompt": (10, 7),
                "nilechat": (8, -5),
                "gemma2-9b_prompt": (-74, 12),
                "gemma2-9b": (-84, -10),
                "fanar_prompt": (8, -10),
                "fanar": (8, -3),
                "fanar-base_prompt": (8, -14),
                "fanar-base": (8, 5),
                "nilechat_lora_prompt": (8, -12),
                "nilechat_lora": (8, 8),
                "qwen25-3b_prompt": (-80, 6),
                "qwen25-3b": (-68, 6),
                "qwen3-8b_prompt": (-78, 4),
                "qwen3-8b": (8, 4),
                "llama_prompt": (-86, -12),
                "llama": (8, -10),
            },
        ),
    ]

    for ax, y_col, y_label, title, offsets in panels:
        # Compute and shade Pareto frontier
        all_pts = [
            (float(df.loc[rn, "mt_avg_chrfpp"]), float(df.loc[rn, y_col]), rn)
            for rn in df.index
            if pd.notna(df.loc[rn, "mt_avg_chrfpp"]) and pd.notna(df.loc[rn, y_col])
        ]
        frontier = compute_pareto_frontier(all_pts)
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(
            fx,
            fy,
            linestyle="--",
            color="#222222",
            linewidth=1.5,
            alpha=0.75,
            zorder=2,
            label="Pareto Frontier",
        )

        # Draw LoRA negative-transfer trajectory (NileChat ZS -> NileChat LoRA)
        if "nilechat" in df.index and "nilechat_lora" in df.index:
            x0, y0 = float(df.loc["nilechat", "mt_avg_chrfpp"]), float(df.loc["nilechat", y_col])
            x1, y1 = float(df.loc["nilechat_lora", "mt_avg_chrfpp"]), float(df.loc["nilechat_lora", y_col])
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.65,head_width=0.35",
                    color="#D62728",
                    lw=1.7,
                    ls=":",
                    shrinkA=7,
                    shrinkB=7,
                    connectionstyle="arc3,rad=0.12",
                ),
                zorder=3,
            )
            if y_col == "mono_adi2":
                mid_x, mid_y = 0.398, 0.505
            else:
                mid_x, mid_y = 0.380, 0.535
            ax.text(
                mid_x,
                mid_y,
                "Chat-only LoRA\n(MT negative transfer)",
                color="#B22222",
                fontsize=8.2,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F5", ec="#D62728", lw=0.7, alpha=0.9),
                zorder=6,
            )

        # Plot each base -> prompted pair with directional arrow
        for base_key, color in family_colors.items():
            prompt_key = f"{base_key}_prompt"
            has_base = base_key in df.index
            has_prompt = prompt_key in df.index
            if has_base and has_prompt:
                bx, by = float(df.loc[base_key, "mt_avg_chrfpp"]), float(df.loc[base_key, y_col])
                px, py = float(df.loc[prompt_key, "mt_avg_chrfpp"]), float(df.loc[prompt_key, y_col])
                ax.annotate(
                    "",
                    xy=(px, py),
                    xytext=(bx, by),
                    arrowprops=dict(
                        arrowstyle="-|>,head_length=0.55,head_width=0.28",
                        color=color,
                        lw=1.5,
                        alpha=0.82,
                        shrinkA=6,
                        shrinkB=7,
                    ),
                    zorder=3,
                )

            if has_base:
                bx, by = float(df.loc[base_key, "mt_avg_chrfpp"]), float(df.loc[base_key, y_col])
                ax.scatter(
                    bx,
                    by,
                    s=68,
                    facecolors="white",
                    edgecolors=color,
                    linewidths=2.0,
                    marker="o",
                    zorder=4,
                )
                dx, dy = offsets.get(base_key, (6, 4))
                ax.annotate(
                    f"{short_names[base_key]} (ZS)",
                    xy=(bx, by),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.8,
                    color="#444444",
                    zorder=5,
                )

            if has_prompt:
                px, py = float(df.loc[prompt_key, "mt_avg_chrfpp"]), float(df.loc[prompt_key, y_col])
                is_star = base_key in ("karnak", "nilechat", "gemma2-9b")
                ax.scatter(
                    px,
                    py,
                    s=140 if base_key == "karnak" else (95 if is_star else 78),
                    color=color,
                    edgecolors="#111111",
                    linewidths=0.9,
                    marker="*" if base_key == "karnak" else "D",
                    zorder=5,
                )
                dx, dy = offsets.get(prompt_key, (6, 4))
                ax.annotate(
                    f"{short_names[base_key]} +Pr",
                    xy=(px, py),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.1,
                    fontweight="bold" if is_star else "normal",
                    color="#111111",
                    zorder=6,
                )

        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("Machine Translation Adequacy (Avg MT chrF++ across 4 EGY directions)")
        ax.set_ylabel(y_label)
        ax.set_xlim(0.28, 0.565)
        ax.set_ylim(-0.04, 0.72)
        ax.grid(True, linestyle="--", alpha=0.35, color="#999999")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Shared crisp legend at bottom
    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Zero-Shot (ZS)", markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=1.8, markersize=8),
        Line2D([0], [0], marker="D", color="w", label="+ EGY Prompt (egy_fewshot_v2)", markerfacecolor="#444444", markeredgecolor="#111111", markersize=7.5),
        Line2D([0], [0], marker="*", color="w", label="Karnak-6B + EGY Prompt (Top Multi-Task)", markerfacecolor="#E377C2", markeredgecolor="#111111", markersize=12),
        Line2D([0], [0], color="#222222", lw=1.5, ls="--", label="Upper-Right Pareto Frontier"),
        Line2D([0], [0], color="#D62728", lw=1.7, ls=":", label="Chat-Only LoRA Trajectory (Negative MT Transfer)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
        fontsize=9.2,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.suptitle(
        "Zero-Shot -> Prompted Trajectories & Dialect-Adequacy Pareto Frontier (18 Systems, 23,382 Generations)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Qualitative Side-by-Side Showdown Extractor
# ---------------------------------------------------------------------------

def extract_qualitative_showdown(
    samples: Dict[str, Dict[Tuple[str, str, str], pd.DataFrame]],
    out_dir: Path,
) -> Dict[str, object]:
    """Select crystal-clear, verified side-by-side prompts comparing key sweep & baseline models."""
    showdown_models = [
        "fanar-base",
        "fanar",
        "llama",
        "llama_prompt",
        "gemma2-9b_prompt",
        "nilechat_prompt",
        "karnak_prompt",
    ]
    showdown_models = [m for m in showdown_models if m in samples]

    results: Dict[str, object] = {}

    # 1) Cross-lingual Okapi: find best prompt where Fanar-Base fails/drifts, Fanar-IT & Llama ZS drift to MSA,
    #    and Gemma2+Pr / NileChat+Pr / Karnak+Pr all produce strong Egyptian (ADI2 > 0.55)
    xling_key = ("crosslingual", "Okapi", "egy")
    n_okapi = len(samples["karnak_prompt"][xling_key])
    best_idx = 0
    best_score = -1e9
    for i in range(n_okapi):
        prompt_text = str(samples["karnak_prompt"][xling_key].iloc[i]["prompts"])
        if len(prompt_text) > 150:
            continue
        s_karnak = float(samples["karnak_prompt"][xling_key].iloc[i]["score"])
        s_nile = float(samples["nilechat_prompt"][xling_key].iloc[i]["score"])
        s_gemma = float(samples["gemma2-9b_prompt"][xling_key].iloc[i]["score"])
        s_fanar_it = float(samples["fanar"][xling_key].iloc[i]["score"])
        s_fanar_base = float(samples["fanar-base"][xling_key].iloc[i]["score"])
        s_llama = float(samples["llama"][xling_key].iloc[i]["score"])
        # Prefer high contrast: top prompted > 0.5, ZS baselines < 0.05
        contrast = (
            min(s_karnak, s_nile, s_gemma) * 2.0
            + (s_karnak + s_nile + s_gemma)
            - 2.0 * (s_fanar_it + s_fanar_base + s_llama)
        )
        if contrast > best_score:
            best_score = contrast
            best_idx = i

    def pack_case(key: Tuple[str, str, str], row_idx: int, include_mt: bool = False) -> Dict[str, object]:
        base_df = samples["karnak_prompt"][key]
        entry = {
            "split": f"{key[0]} / {key[1]} / {key[2]}",
            "row_idx": int(row_idx),
            "prompt": str(base_df.iloc[row_idx]["prompts"]),
            "models": [],
        }
        if include_mt and "refs" in base_df.columns:
            entry["reference"] = str(base_df.iloc[row_idx]["refs"])
        for m in showdown_models:
            r = samples[m][key].iloc[row_idx]
            m_rec = {
                "run_name": m,
                "label": VARIANT_LABELS.get(m, m),
                "generation": str(r["generations"]).replace("\n", " ").strip(),
                "lid": float(r["acc"]),
                "aldi": float(r["dialectness"]),
                "nadi": float(r["prob"]),
                "adi2": float(r["score"]),
            }
            if include_mt and "chrf++" in r:
                m_rec["chrfpp"] = float(r["chrf++"])
            entry["models"].append(m_rec)
        return entry

    results["crosslingual_okapi_showdown"] = pack_case(xling_key, best_idx)
    # Also pack Okapi #0 specifically since Case 1 in the paper uses Okapi #0
    results["crosslingual_okapi_row0"] = pack_case(xling_key, 0)

    # 2) Monolingual FLORES: find a crisp prompt where Fanar-Base & prompted models shine while Fanar-IT & Llama ZS drift to MSA
    mono_key = ("monolingual", "FLORES", "egy")
    best_m_idx = 0
    best_m_score = -1e9
    for i in range(len(samples["karnak_prompt"][mono_key])):
        p_txt = str(samples["karnak_prompt"][mono_key].iloc[i]["prompts"])
        if len(p_txt) > 160:
            continue
        s_fb = float(samples["fanar-base"][mono_key].iloc[i]["score"])
        s_fi = float(samples["fanar"][mono_key].iloc[i]["score"])
        s_ll = float(samples["llama"][mono_key].iloc[i]["score"])
        s_gm = float(samples["gemma2-9b_prompt"][mono_key].iloc[i]["score"])
        s_nc = float(samples["nilechat_prompt"][mono_key].iloc[i]["score"])
        s_kn = float(samples["karnak_prompt"][mono_key].iloc[i]["score"])
        contrast = min(s_fb, s_gm, s_nc, s_kn) * 2.0 + (s_fb + s_gm + s_nc + s_kn) - 3.0 * (s_fi + s_ll)
        if contrast > best_m_score:
            best_m_score = contrast
            best_m_idx = i
    results["monolingual_flores_showdown"] = pack_case(mono_key, best_m_idx)

    # 3) MT eng-egy: find a crisp sentence where Karnak+Pr beats baselines in both chrF++ and ADI2
    mt_key = ("mt", "FLORES", "eng-egy")
    best_mt_idx = 0
    best_mt_score = -1e9
    for i in range(len(samples["karnak_prompt"][mt_key])):
        s_kn = float(samples["karnak_prompt"][mt_key].iloc[i]["score"])
        c_kn = float(samples["karnak_prompt"][mt_key].iloc[i]["chrf++"])
        s_ll = float(samples["llama"][mt_key].iloc[i]["score"])
        s_fi = float(samples["fanar"][mt_key].iloc[i]["score"])
        s_nc = float(samples["nilechat_prompt"][mt_key].iloc[i]["score"])
        s_gm = float(samples["gemma2-9b_prompt"][mt_key].iloc[i]["score"])
        contrast = (s_kn + 0.8 * c_kn + 0.5 * s_nc + 0.5 * s_gm) - 2.0 * (s_ll + s_fi)
        if contrast > best_mt_score:
            best_mt_score = contrast
            best_mt_idx = i
    results["mt_eng_egy_showdown"] = pack_case(mt_key, best_mt_idx, include_mt=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "qualitative_showdown.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = ["# Side-by-Side Qualitative Showdown (Real Verified Generations)", ""]
    for case_name, case in results.items():
        md_lines.append(f"## {case_name} (`{case['split']}`, row `{case['row_idx']}`)")
        md_lines.append(f"- **Prompt:** {case['prompt']}")
        if "reference" in case:
            md_lines.append(f"- **Reference:** {case['reference']}")
        md_lines.append("")
        md_lines.append("| System | LID | ALDi | NADI | ADI2 | Generation (excerpt) |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
        for m in case["models"]:
            gen = m["generation"][:240].replace("|", "\\|")
            extra = f" (chrF++={m['chrfpp']:.3f})" if "chrfpp" in m else ""
            md_lines.append(
                f"| `{m['label']}` | {m['lid']:.0f} | {m['aldi']:.3f} | {m['nadi']:.3f} | **{m['adi2']:.3f}**{extra} | {gen} |"
            )
        md_lines.append("")

    (out_dir / "qualitative_showdown.md").write_text("\n".join(md_lines), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical rigor, Pareto frontier, and qualitative showdown.")
    parser.add_argument(
        "--results-dir",
        nargs="+",
        default=["results", "results_sweep"],
        help="Results directories to merge (earlier dirs take precedence).",
    )
    parser.add_argument(
        "--summary-csv",
        default="results_sweep/analysis/variant_summary.csv",
        help="Path to variant_summary.csv generated by analyze_results.py.",
    )
    parser.add_argument(
        "--out-dir",
        default="results_sweep/analysis",
        help="Output directory for bootstrap tables, showdown, and plots.",
    )
    parser.add_argument(
        "--paper-figures-dir",
        default="paper/figures",
        help="Also copy Pareto figure directly to paper/figures/.",
    )
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    paper_fig_dir = Path(args.paper_figures_dir)
    results_dirs = [Path(p) for p in args.results_dir]

    print(f"[1/4] Loading per-sample CSVs from {[str(p) for p in results_dirs]}...")
    samples = load_paired_samples(results_dirs)
    total_gens = sum(
        len(df) for run_dict in samples.values() for df in run_dict.values()
    )
    print(f"      Loaded {len(samples)} systems, {total_gens:,} total per-sample generations.")

    print(f"[2/4] Running stratified paired bootstrap (B={args.n_boot}, seed={args.seed})...")
    boot_df = run_bootstrap_suite(samples, out_dir, n_boot=args.n_boot, seed=args.seed)
    print(f"      Wrote {len(boot_df)} paired significance tests -> {out_dir / 'bootstrap_significance.csv'}")

    print(f"[3/4] Generating Zero-Shot -> Prompted Pareto Frontier plot...")
    summary_df = pd.read_csv(args.summary_csv)
    plot_pareto_frontier(
        summary_df,
        out_paths=[
            out_dir / "fig_pareto_frontier.png",
            paper_fig_dir / "fig_pareto_frontier.png",
        ],
    )
    print(f"      Saved {out_dir / 'fig_pareto_frontier.png'} and {paper_fig_dir / 'fig_pareto_frontier.png'}")

    print("[4/4] Extracting side-by-side qualitative showdown...")
    extract_qualitative_showdown(samples, out_dir)
    print(f"      Saved {out_dir / 'qualitative_showdown.md'} & .json")
    print("[DONE] Statistical rigor pipeline complete.")


if __name__ == "__main__":
    main()
