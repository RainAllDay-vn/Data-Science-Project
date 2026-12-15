"""Matplotlib theme and Stage 1 charts for the EDA notebooks.

Every matplotlib import (and ``matplotlib.use("Agg")``) lives inside the
chart helpers so importing this module stays side-effect free. All charted
metrics come from the locally scanned shard statistics passed in by the
caller — charts never attribute numbers to upload manifests.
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
    # The subtitle sits at axes fraction 1.02 (a few points above the axes
    # plus its own ~12pt height), so the title pad must clear that span with
    # room to spare: pad=28 leaves a positive title/subtitle bbox gap on the
    # Stage 1 figure sizes (pad=14 overlapped the subtitle).
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=28)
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


def chart_source_line(n_repos: int) -> str:
    """Shared source line for Stage 1 charts: local corpus provenance only."""
    return f"Local corpus | N = {n_repos:,} repositories"


def make_stage1_charts(funnel_df: pd.DataFrame, summary: dict, out_dir: Path) -> list[Path]:
    """Write Stage 1 funnel / tier / skew PNGs (1a, 1b, 1c); return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_eda_theme()

    funnel_df = pd.DataFrame(funnel_df)
    summary = summary or {}
    n_repos = int(len(funnel_df))

    step5 = summary.get("step5", {})
    step6 = summary.get("step6", {})
    step7 = summary.get("step7", {})
    attrition = summary.get("attrition", {})
    pair_totals = [
        int(step5.get("total_pairs", 0) or 0),
        int(step6.get("total_pairs", 0) or 0),
        int(step7.get("total_pairs", 0) or 0),
    ]
    inst_totals = [
        int(step5.get("total_distinct_instances", 0) or 0),
        int(step6.get("total_distinct_instances", 0) or 0),
        int(step7.get("total_distinct_instances", 0) or 0),
    ]
    repo_counts = [
        int(step5.get("shards", 0) or 0),
        int(step6.get("shards", 0) or 0),
        int(step7.get("shards", 0) or 0),
    ]
    active_counts = [
        int(step5.get("repos_with_pairs", 0) or 0),
        int(step6.get("repos_with_pairs", 0) or 0),
        int(step7.get("repos_with_pairs", 0) or 0),
    ]
    pair_retention = attrition.get("pair_retention_pct_step6_to_step7", 0.0)
    inst_retention = attrition.get("instance_retention_pct_step6_to_step7", 0.0)

    paths: list[Path] = []

    stage_labels = ["Pair Mining\n(Step 5)", "Instance Expansion\n(Step 6)", "Quality Filtering\n(Step 7)"]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    x = np.arange(3)
    width = 0.38
    bars_pairs = ax.bar(
        x - width / 2, pair_totals, width, label="Pairs", color=COLORBLIND_PALETTE[0]
    )
    bars_inst = ax.bar(
        x + width / 2,
        inst_totals,
        width,
        label="Distinct instances",
        color=COLORBLIND_PALETTE[1],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"{label}\n{repos:,} repos | {active:,} active"
            for label, repos, active in zip(stage_labels, repo_counts, active_counts)
        ],
        fontsize=9,
    )
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_compact_number(v)))
    for bars in (bars_pairs, bars_inst):
        for rect in bars:
            height = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                height,
                format_compact_number(height),
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.legend(frameon=False, loc="upper right")
    set_insight_title(
        ax,
        "1a — Corpus Funnel: Pairs & Distinct Instances",
        f"Filtering retains {pair_retention}% of pairs and {inst_retention}% of distinct instances (N = {n_repos:,} repos)",
    )
    ax.set_ylabel("Count")
    path_1a = out_dir / "stage1_1a_funnel.png"
    fig.savefig(path_1a, bbox_inches="tight")
    plt.close(fig)
    paths.append(path_1a)

    tier_order = ["zero", "small", "medium", "large", "heavy"]
    tier_display = ["Zero\n(0)", "Small\n(1-5)", "Medium\n(6-30)", "Large\n(31-100)", "Heavy\n(>100)"]
    tier_counts = (
        funnel_df["repo_tier"].value_counts() if "repo_tier" in funnel_df.columns else pd.Series(dtype=float)
    )
    tier_values = [int(tier_counts.get(tier, 0)) for tier in tier_order]
    zero_pct = (100.0 * tier_values[0] / n_repos) if n_repos else 0.0
    heavy_pct = (100.0 * tier_values[-1] / n_repos) if n_repos else 0.0
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.bar(tier_display, tier_values, color=COLORBLIND_PALETTE[0])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    for idx, count in enumerate(tier_values):
        ax.text(idx, count, f"{count:,}", ha="center", va="bottom", fontsize=9)
    set_insight_title(
        ax,
        "1b — Repository Size Tiers (Expanded Pairs per Repo)",
        f"{zero_pct:.1f}% of repos hold zero pairs while {heavy_pct:.1f}% hold >100 pairs (N = {n_repos:,} repos)",
    )
    ax.set_ylabel("Repositories")
    path_1b = out_dir / "stage1_1b_repo_tiers.png"
    fig.savefig(path_1b, bbox_inches="tight")
    plt.close(fig)
    paths.append(path_1b)

    pair_cols = [
        ("step5_pairs", "Pair Mining (Step 5)"),
        ("step6_pairs", "Instance Expansion (Step 6)"),
        ("step7_pairs", "Quality Filtering (Step 7)"),
    ]
    ginis = []
    for col, _ in pair_cols:
        values = (
            pd.to_numeric(funnel_df[col], errors="coerce").dropna() if col in funnel_df.columns else pd.Series(dtype=float)
        )
        ginis.append(compute_gini(values))
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), sharey=True)
    for ax, (col, title), gini in zip(axes, pair_cols, ginis):
        values = (
            pd.to_numeric(funnel_df[col], errors="coerce").dropna() if col in funnel_df.columns else pd.Series(dtype=float)
        )
        if values.size:
            ax.hist(np.log1p(values.to_numpy(dtype=float)), bins=30, color=COLORBLIND_PALETTE[0])
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.set_xlabel(f"ln(1 + pairs per repo)  |  Gini = {gini:.3f}")
    axes[0].set_ylabel("Repositories")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    fig.suptitle(
        "1c — Per-Repository Pair-Count Skew Across Stages",
        x=0.04,
        y=0.98,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.895,
        f"Extreme concentration persists after filtering (Gini = {min(ginis):.2f}–{max(ginis):.2f} across N = {n_repos:,} repos)",
        fontsize=9,
        color="#555555",
        ha="left",
    )
    # Tighten the header: raising the layout rect top (0.87 -> 0.96) lifts the
    # three subplot titles to just below the subtitle instead of leaving an
    # oversized whitespace band between the subtitle and the panels, while the
    # suptitle/subtitle/panel-title bbox gaps all stay positive.
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path_1c = out_dir / "stage1_1c_repo_skew.png"
    fig.savefig(path_1c, bbox_inches="tight")
    plt.close(fig)
    paths.append(path_1c)

    return paths
