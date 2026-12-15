"""Matplotlib theme and Stage 1 charts for the EDA notebooks.

Every matplotlib import (and ``matplotlib.use("Agg")``) lives inside the
chart helpers so importing this module stays side-effect free.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import compute_gini

TIER_LABELS: dict[str, str] = {
    "zero": "zero (0)",
    "small": "small (1-5)",
    "medium": "medium (6-30)",
    "large": "large (31-100)",
    "heavy": "heavy (>100)",
}

COLORBLIND_PALETTE: list[str] = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
    "#CCB974",
    "#64B5CD",
]


def apply_eda_theme() -> None:
    """Apply the shared EDA Matplotlib theme (spines off, 150 dpi savefig)."""
    import matplotlib.pyplot as plt

    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=COLORBLIND_PALETTE)


def set_insight_title(ax, title: str, source: str) -> None:
    """Left-aligned insight title plus a small grey source/methods line."""
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=14)
    if source:
        ax.text(
            0.0,
            1.02,
            source,
            transform=ax.transAxes,
            fontsize=8,
            color="#555555",
            ha="left",
            va="bottom",
        )


def format_compact_number(value) -> str:
    """Human-compact count formatting: 878373 -> '878.4K', 1234567 -> '1.2M'."""
    if value is None:
        return "0"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "0"
    if math.isnan(number):
        return "0"
    if not math.isfinite(number):
        return "-inf" if number < 0 else "inf"
    sign = "-" if number < 0 else ""
    magnitude = abs(number)
    if magnitude < 999.5:
        rounded = int(round(magnitude))
        return "0" if rounded == 0 else f"{sign}{rounded}"
    tiers = ((1e3, "K"), (1e6, "M"), (1e9, "B"))
    for idx, (scale, suffix) in enumerate(tiers):
        scaled = round(magnitude / scale, 1)
        if scaled < 1000.0 or idx == len(tiers) - 1:
            text = f"{scaled:.1f}"
            if text.endswith(".0"):
                text = text[:-2]
            return f"{sign}{text}{suffix}"
    return "0"


def make_stage1_charts(funnel_df: pd.DataFrame, summary: dict, out_dir: Path) -> list[Path]:
    """Write Stage 1 funnel / tier / skew PNGs (1a, 1b, 1c); return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_eda_theme()

    funnel_df = pd.DataFrame(funnel_df)
    summary = summary or {}
    n_repos = int(len(funnel_df))
    source = f"source: step5/6/7 gdrive manifests | N = {n_repos:,} repos | filter: none"

    step5_total = int(summary.get("step5", {}).get("total_tasks", 0) or 0)
    step6_total = int(summary.get("step6", {}).get("total_instances", 0) or 0)
    step7_total = int(summary.get("step7", {}).get("total_instances", 0) or 0)

    paths: list[Path] = []

    stage_names = ["step5 tasks", "step6 mined", "step7 filtered"]
    stage_totals = [step5_total, step6_total, step7_total]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(stage_names, stage_totals, color=COLORBLIND_PALETTE[:3])
    ax.set_ylim(bottom=0)
    for idx, total in enumerate(stage_totals):
        ax.text(idx, total, format_compact_number(total), ha="center", va="bottom")
    set_insight_title(ax, "1a — Pipeline funnel: tasks → mined → filtered", source)
    ax.set_ylabel("count")
    path_1a = out_dir / "stage1_1a_funnel.png"
    fig.savefig(path_1a, bbox_inches="tight")
    plt.close(fig)
    paths.append(path_1a)

    tier_order = ["zero", "small", "medium", "large", "heavy"]
    tier_counts = (
        funnel_df["repo_tier"].value_counts() if "repo_tier" in funnel_df.columns else pd.Series(dtype=float)
    )
    tier_values = [int(tier_counts.get(tier, 0)) for tier in tier_order]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([TIER_LABELS[tier] for tier in tier_order], tier_values, color=COLORBLIND_PALETTE[0])
    ax.set_ylim(bottom=0)
    for idx, count in enumerate(tier_values):
        ax.text(idx, count, str(count), ha="center", va="bottom")
    set_insight_title(ax, "1b — Repository size tiers (step6 instances per repo)", source)
    ax.set_ylabel("repos")
    path_1b = out_dir / "stage1_1b_repo_tiers.png"
    fig.savefig(path_1b, bbox_inches="tight")
    plt.close(fig)
    paths.append(path_1b)

    if len(funnel_df) and "step6_instances" in funnel_df.columns:
        instances = pd.to_numeric(funnel_df["step6_instances"], errors="coerce").dropna()
    else:
        instances = pd.Series(dtype=float)
    if len(funnel_df) and "step5_task_count" in funnel_df.columns:
        tasks = pd.to_numeric(funnel_df["step5_task_count"], errors="coerce").dropna()
    else:
        tasks = pd.Series(dtype=float)
    skew_source = (
        f"source: step5/6/7 gdrive manifests | N = {n_repos:,} repos | "
        f"Gini(tasks) = {compute_gini(tasks):.3f} | Gini(step6 instances) = {compute_gini(instances):.3f}"
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    if instances.size:
        ax.hist(
            np.log1p(instances.to_numpy(dtype=float)),
            bins=30,
            color=COLORBLIND_PALETTE[1],
        )
    set_insight_title(ax, "1c — Repo skew: log1p instances per repo", skew_source)
    ax.set_xlabel("log1p(step6 instances per repo)")
    ax.set_ylabel("repos")
    path_1c = out_dir / "stage1_1c_repo_skew.png"
    fig.savefig(path_1c, bbox_inches="tight")
    plt.close(fig)
    paths.append(path_1c)

    return paths
