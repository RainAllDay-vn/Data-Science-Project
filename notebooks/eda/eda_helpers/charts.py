"""Matplotlib theme and per-stage charts for the EDA notebooks.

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

from .metrics import compute_gini, summarize_task_metric_frame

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
    """Write Stage 1 funnel / tier / skew PNGs; return their paths."""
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
        "Corpus Funnel: Pairs & Distinct Instances",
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
        "Repository Size Tiers (Expanded Pairs per Repo)",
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
        "Per-Repository Pair-Count Skew Across Stages",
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


def _chart_median(stats: dict, key: str):
    sub = stats.get(key) if isinstance(stats, dict) else None
    return sub.get("median") if isinstance(sub, dict) else None


def make_stage2_charts(audit: dict, collisions_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write Stage 2 URL-audit and repository-collision PNGs; skip when empty."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_eda_theme()

    audit = audit or {}
    counts = audit.get("category_counts") or {}
    total = int(audit.get("total_packages") or sum(int(v or 0) for v in counts.values()))
    if total <= 0:
        return []

    paths: list[Path] = []
    retained = (audit.get("retained_vs_dropped") or {}).get("retained") or {}
    dropped = (audit.get("retained_vs_dropped") or {}).get("dropped") or {}
    retained_rank = _chart_median(retained, "rank")
    dropped_rank = _chart_median(dropped, "rank")
    retention_pct = 100.0 * float(audit.get("retention_rate") or 0.0)
    distinct = int(audit.get("unique_owner_repos", 0) or 0)

    category_labels = ["Valid GitHub\nLinks", "Missing\nLinks", "Non-GitHub\nLinks", "Unparseable\nLinks"]
    category_values = [
        int(counts.get("parsed_ok", 0) or 0),
        int(counts.get("null", 0) or 0),
        int(counts.get("non_github", 0) or 0),
        int(counts.get("parse_failure", 0) or 0),
    ]
    has_rank = retained_rank is not None or dropped_rank is not None
    if has_rank:
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    else:
        fig, axes = plt.subplots(1, 1, figsize=(8.6, 4.6))
        axes = [axes]
    ax = axes[0]
    bars = ax.bar(category_labels, category_values, color=COLORBLIND_PALETTE[:4])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_compact_number(v)))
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
    ax.set_title("Link outcomes", fontsize=10.5, pad=6)
    ax.set_ylabel("PyPI Packages")
    if has_rank:
        ax2 = axes[1]
        retained_n = (retained.get("rank") or {}).get("n")
        dropped_n = (dropped.get("rank") or {}).get("n")
        retained_label = "Retained\n(Valid Link)"
        dropped_label = "Dropped\n(No Valid Link)"
        if retained_n is not None:
            retained_label += f"\nn = {int(retained_n):,}"
        if dropped_n is not None:
            dropped_label += f"\nn = {int(dropped_n):,}"
        rank_labels = [retained_label, dropped_label]
        rank_values = [float(retained_rank or 0), float(dropped_rank or 0)]
        bars2 = ax2.bar(rank_labels, rank_values, color=[COLORBLIND_PALETTE[0], COLORBLIND_PALETTE[3]])
        ax2.set_ylim(bottom=0)
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_compact_number(v)))
        for rect in bars2:
            height = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                height,
                format_compact_number(height),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax2.set_title("Median PyPI Rank (Lower = More Popular)", fontsize=10.5, pad=6)
        ax2.set_ylabel("Median PyPI Rank")
    fig.suptitle(
        "PyPI Repository Links: Most Packages Resolve to GitHub",
        x=0.04,
        y=0.98,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.895,
        f"{retention_pct:.1f}% of {total:,} packages link to {distinct:,} distinct repositories",
        fontsize=9,
        color="#555555",
        ha="left",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path_2a = out_dir / "stage2_2a_url_audit.png"
    fig.savefig(path_2a, bbox_inches="tight")
    plt.close(fig)
    paths.append(path_2a)

    collisions = pd.DataFrame(collisions_df) if collisions_df is not None else pd.DataFrame()
    if not collisions.empty and "owner_repo" in collisions.columns and "package_count" in collisions.columns:
        top = collisions.head(5).iloc[::-1]
        labels = [str(value) for value in top["owner_repo"]]
        values = [int(value or 0) for value in top["package_count"]]
        if labels and max(values) > 0:
            fig, ax = plt.subplots(figsize=(8.8, 4.6))
            bars = ax.barh(labels, values, color=COLORBLIND_PALETTE[0])
            ax.set_xlim(0, max(values) * 1.12 if max(values) > 0 else 1)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: format_compact_number(v)))
            for rect, value in zip(bars, values):
                ax.text(
                    value,
                    rect.get_y() + rect.get_height() / 2,
                    format_compact_number(value),
                    va="center",
                    ha="left",
                    fontsize=9,
                )
            ax.set_xlabel("Packages Sharing Repository")
            set_insight_title(
                ax,
                "Most Shared Repositories Across PyPI Packages",
                f"Largest repository is shared by {max(values):,} packages (N = {total:,} packages)",
            )
            path_2b = out_dir / "stage2_2b_repo_collisions.png"
            fig.savefig(path_2b, bbox_inches="tight")
            plt.close(fig)
            paths.append(path_2b)
    return paths


def make_stage3_charts(task_metrics_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write Stage 3 issue/patch breadth and task timeline PNGs; skip when empty."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    frame = pd.DataFrame(task_metrics_df) if task_metrics_df is not None else pd.DataFrame()
    required = {"stage", "ps_words", "hints_words", "files_changed", "hunks", "lines_added", "lines_deleted"}
    if frame.empty or not required.issubset(frame.columns):
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_eda_theme()
    paths: list[Path] = []

    stage_order = [("raw", "Raw Tasks"), ("deduplicated", "Deduplicated Tasks")]
    present = [(key, label) for key, label in stage_order if (frame["stage"] == key).any()]
    if not present:
        return []
    summaries = {
        label: summarize_task_metric_frame(frame.loc[frame["stage"] == key])
        for key, label in present
    }

    def grouped_panel(ax, title, series):
        positions = np.arange(len(present))
        width = 0.8 / max(1, len(series))
        all_values: list[float] = []
        for offset, (series_label, getter, color) in enumerate(series):
            values = [float(getter(label) or 0) for _, label in present]
            all_values.extend(values)
            bars = ax.bar(
                positions + (offset - (len(series) - 1) / 2) * width,
                values,
                width,
                label=series_label,
                color=color,
            )
            for rect, value in zip(bars, values):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height(),
                    format_compact_number(value),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        max_val = max(all_values) if all_values else 0.0
        ax.set_xticks(positions)
        ax.set_xticklabels([label.replace(" ", "\n") for _, label in present], fontsize=9)
        ax.set_ylim(0, max_val * 1.28 if max_val > 0 else 1)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
        ax.set_title(title, fontsize=10.5, pad=24)
        ax.legend(
            frameon=False,
            fontsize=8,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
        )

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6), sharey=False)
    grouped_panel(
        axes[0],
        "Median Words",
        [
            (
                "Problem Statement",
                lambda label: _chart_median(summaries[label]["issue"], "problem_statement_words"),
                COLORBLIND_PALETTE[0],
            ),
            (
                "Hints",
                lambda label: _chart_median(summaries[label]["issue"], "hints_text_words"),
                COLORBLIND_PALETTE[1],
            ),
        ],
    )
    grouped_panel(
        axes[1],
        "Median Files & Hunks",
        [
            (
                "Files Changed",
                lambda label: _chart_median(summaries[label]["patch"], "files_changed"),
                COLORBLIND_PALETTE[2],
            ),
            (
                "Diff Hunks",
                lambda label: _chart_median(summaries[label]["patch"], "hunks"),
                COLORBLIND_PALETTE[3],
            ),
        ],
    )
    grouped_panel(
        axes[2],
        "Median Lines Changed",
        [
            (
                "Lines Added",
                lambda label: _chart_median(summaries[label]["patch"], "lines_added"),
                COLORBLIND_PALETTE[0],
            ),
            (
                "Lines Deleted",
                lambda label: _chart_median(summaries[label]["patch"], "lines_deleted"),
                COLORBLIND_PALETTE[3],
            ),
        ],
    )
    axes[0].set_ylabel("Median Count")
    problem_medians = [
        _chart_median(summaries[label]["issue"], "problem_statement_words") or 0
        for _, label in present
    ]
    stage_counts = {
        key: int((frame["stage"] == key).sum()) for key, _label in present
    }
    median_span = (
        f"{format_compact_number(min(problem_medians))}–"
        f"{format_compact_number(max(problem_medians))} words"
    )
    if "raw" in stage_counts and "deduplicated" in stage_counts:
        subtitle_3a = (
            f"Comparing {stage_counts['raw']:,} raw vs "
            f"{stage_counts['deduplicated']:,} deduplicated tasks; "
            f"median problem statements run {median_span}"
        )
    elif "deduplicated" in stage_counts:
        subtitle_3a = (
            f"{stage_counts['deduplicated']:,} deduplicated tasks; "
            f"median problem statements run {median_span}"
        )
    else:
        subtitle_3a = (
            f"{stage_counts.get('raw', len(frame)):,} raw tasks; "
            f"median problem statements run {median_span}"
        )
    fig.suptitle(
        "Issue Length & Patch Breadth: Typical Fixes Stay Focused",
        x=0.04,
        y=0.98,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.895,
        subtitle_3a,
        fontsize=9,
        color="#555555",
        ha="left",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path_3a = out_dir / "stage3_3a_issue_and_patch_breadth.png"
    fig.savefig(path_3a, bbox_inches="tight")
    plt.close(fig)
    paths.append(path_3a)

    if "created_at_utc" in frame.columns:
        present_keys = {key for key, _label in present}
        if "deduplicated" in present_keys:
            timeline_key = "deduplicated"
            timeline_label = "assembled tasks"
        elif "raw" in present_keys:
            timeline_key = "raw"
            timeline_label = "raw tasks"
        else:
            timeline_key = None
            timeline_label = "dated tasks"
        timeline_frame = (
            frame.loc[frame["stage"] == timeline_key] if timeline_key else frame
        )
        created = pd.to_datetime(timeline_frame["created_at_utc"], errors="coerce", utc=True)
        valid = created.dropna()
        if not valid.empty:
            yearly = valid.dt.year.value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(9.5, 5.0))
            years = [str(int(year)) for year in yearly.index]
            counts = [int(value) for value in yearly.values]
            bars = ax.bar(years, counts, color=COLORBLIND_PALETTE[0])
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_compact_number(v)))
            try:
                plt.setp(ax.get_xticklabels(), rotation=45 if len(years) > 12 else 0, ha="right" if len(years) > 12 else "center")
            except Exception:
                pass
            for rect, value in zip(bars, counts):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height(),
                    format_compact_number(value),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            earliest, latest = valid.min(), valid.max()
            span_days = int((latest - earliest).days)
            set_insight_title(
                ax,
                "Task Creation Timeline: Volume Builds Over Time",
                f"Tasks span {earliest:%Y-%m-%d} to {latest:%Y-%m-%d} "
                f"({span_days:,} days; N = {len(valid):,} {timeline_label})",
            )
            ax.set_xlabel("Creation Year")
            ax.set_ylabel("Tasks")
            path_3b = out_dir / "stage3_3b_task_timeline.png"
            fig.savefig(path_3b, bbox_inches="tight")
            plt.close(fig)
            paths.append(path_3b)
    return paths


_STAGE_QUANTILE_KEYS: tuple[tuple[str, str], ...] = (
    ("p10", "p10"),
    ("median", "Median"),
    ("mean", "Mean"),
    ("p90", "p90"),
    ("p99", "p99"),
)


def _quantile_bars(stats) -> list[tuple[str, float]]:
    """(label, value) pairs for a distribution summary; missing values dropped."""
    if not isinstance(stats, dict):
        return []
    bars: list[tuple[str, float]] = []
    for key, label in _STAGE_QUANTILE_KEYS:
        value = stats.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            bars.append((label, float(value)))
    return bars


def _quantile_barh(ax, data: list[tuple[str, float]], color: str, xlabel: str) -> None:
    """Horizontal quantile bars; log scale when values span orders of magnitude."""
    from matplotlib.ticker import FuncFormatter

    labels = [label for label, _ in data][::-1]
    values = [value for _, value in data][::-1]
    positive = [value for value in values if value > 0]
    use_log = (
        len(positive) == len(values)
        and bool(positive)
        and max(values) / max(min(values), 1e-12) >= 100
    )
    bars = ax.barh(labels, values, color=color)
    if use_log:
        ax.set_xscale("log")
        ax.set_xlim(min(values) * 0.6, max(values) * 2.2)
        for rect, value in zip(bars, values):
            ax.text(
                value * 1.08,
                rect.get_y() + rect.get_height() / 2,
                format_compact_number(value),
                va="center",
                ha="left",
                fontsize=8.5,
            )
    else:
        ax.set_xlim(0, max(values) * 1.3 if max(values) > 0 else 1)
        for rect, value in zip(bars, values):
            ax.text(
                value + max(values) * 0.02,
                rect.get_y() + rect.get_height() / 2,
                format_compact_number(value),
                va="center",
                ha="left",
                fontsize=8.5,
            )
    ax.set_xlabel(xlabel, fontsize=9)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: format_compact_number(v)))


def _stage4_repo_split(results: dict) -> dict | None:
    """Active-vs-zero repository split from funnel drop-offs, when available."""
    if not isinstance(results, dict):
        return None
    pct = results.get("zero_pair_repos_pct")
    if pct is None:
        pct = results.get("zero_task_repos_pct")
    if not isinstance(pct, (int, float)) or not math.isfinite(float(pct)):
        return None
    split: dict = {"pct_zero": float(pct)}
    repos = results.get("repos_scanned")
    if isinstance(repos, (int, float)) and math.isfinite(float(repos)) and float(repos) > 0:
        total = int(float(repos))
        zero = min(max(int(round(total * float(pct) / 100.0)), 0), total)
        split.update({"total": total, "zero": zero, "active": total - zero})
    return split


def _repo_split_panel(ax, split: dict) -> None:
    from matplotlib.ticker import FuncFormatter

    if "total" in split:
        labels = ["Mined pairs", "Zero pairs"]
        values = [float(split["active"]), float(split["zero"])]
        fmt = lambda v: f"{int(round(v)):,}"
        ylabel = "Repositories"
    else:
        labels = ["Mined pairs", "Zero pairs"]
        values = [100.0 - split["pct_zero"], split["pct_zero"]]
        fmt = lambda v: f"{v:.1f}%"
        ylabel = "Share of repositories (%)"
    bars = ax.bar(labels, values, color=[COLORBLIND_PALETTE[2], COLORBLIND_PALETTE[3]], width=0.55)
    ax.set_ylim(0, max(values) * 1.25 if max(values) > 0 else 1)
    for rect, value in zip(bars, values):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height(),
            fmt(value),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel(ylabel, fontsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_compact_number(v)))


def _stage4_4a_subtitle(pool_data, funcs_data, split) -> str:
    parts: list[str] = []
    if pool_data:
        pool_map = dict(pool_data)
        if "Median" in pool_map:
            text = (
                f"Median pair draws negatives from a pool of "
                f"{format_compact_number(pool_map['Median'])} functions"
            )
            if "p99" in pool_map:
                text += f" ({format_compact_number(pool_map['p99'])} at the 99th percentile)"
            parts.append(text)
    if funcs_data:
        funcs_map = dict(funcs_data)
        if "Median" in funcs_map:
            text = f"a typical fix touches {format_compact_number(funcs_map['Median'])} functions"
            if "p90" in funcs_map:
                text += f" ({format_compact_number(funcs_map['p90'])} at the 90th percentile)"
            parts.append(text)
    if split:
        parts.append(f"{split['pct_zero']:.1f}% of repositories mine no pairs")
    if not parts:
        return "Local function-pool audit of mined pairs"
    return "; ".join(parts)


def _stage4_code_length_subtitle(results: dict, pos_data, neg_data) -> str:
    pos_map, neg_map = dict(pos_data), dict(neg_data)
    parts: list[str] = []
    if pos_map.get("Median") is not None and neg_map.get("Median"):
        ratio = float(pos_map["Median"]) / float(neg_map["Median"])
        parts.append(
            f"Median target function runs {format_compact_number(pos_map['Median'])} "
            f"characters versus {format_compact_number(neg_map['Median'])} for decoys"
        )
        if math.isfinite(ratio) and ratio > 0:
            parts.append(f"about {ratio:.1f}x longer")
    if not parts:
        return "Character lengths of target functions versus negative decoys"
    return "; ".join(parts)


def make_stage4_charts(results: dict, out_dir: Path) -> list[Path]:
    """Write Stage 4 negative-pool and code-length PNGs; skip when empty."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_eda_theme()

    results = results if isinstance(results, dict) else {}
    pool_data = _quantile_bars(results.get("pool_size"))
    funcs_data = _quantile_bars(results.get("modified_functions_per_instance"))
    split = _stage4_repo_split(results)
    lengths = results.get("code_lengths")
    lengths = lengths if isinstance(lengths, dict) else {}
    pos_data = _quantile_bars(lengths.get("positive"))
    neg_data = _quantile_bars(lengths.get("negative"))

    pairs = results.get("pairs_scanned")
    has_pairs = (
        isinstance(pairs, (int, float))
        and math.isfinite(float(pairs))
        and float(pairs) > 0
    )
    has_positive_values = any(
        any(value > 0 for _, value in data)
        for data in (pool_data, funcs_data, pos_data, neg_data)
    )
    if not results or not (has_pairs or has_positive_values or split):
        return []

    paths: list[Path] = []
    panels: list[tuple[str, object]] = []
    if pool_data:
        panels.append(
            (
                "Negative Pool Size per Pair",
                lambda ax: _quantile_barh(
                    ax, pool_data, COLORBLIND_PALETTE[0], "Functions in the negative pool"
                ),
            )
        )
    if funcs_data:
        panels.append(
            (
                "Modified Functions per Instance",
                lambda ax: _quantile_barh(
                    ax,
                    funcs_data,
                    COLORBLIND_PALETTE[1],
                    "Functions modified per task instance",
                ),
            )
        )
    if split:
        panels.append(
            ("Repositories by Mining Outcome", lambda ax: _repo_split_panel(ax, split))
        )
    if panels:
        path_4a = out_dir / "stage4_4a_pool_and_function_breadth.png"
        subtitle_4a = _stage4_4a_subtitle(pool_data, funcs_data, split)
        if len(panels) == 1:
            fig, ax = plt.subplots(figsize=(8.8, 4.8))
            panels[0][1](ax)
            set_insight_title(ax, "Pools Run Deep While Fixes Stay Surgical", subtitle_4a)
            fig.savefig(path_4a, bbox_inches="tight")
            plt.close(fig)
        else:
            fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.7))
            for ax, (panel_title, render) in zip(np.atleast_1d(axes), panels):
                render(ax)
                ax.set_title(panel_title, fontsize=10.5, pad=6)
            fig.suptitle(
                "Pools Run Deep While Fixes Stay Surgical",
                x=0.04,
                y=0.98,
                ha="left",
                fontsize=13,
                fontweight="bold",
            )
            fig.text(
                0.04,
                0.895,
                subtitle_4a,
                fontsize=9,
                color="#555555",
                ha="left",
            )
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(path_4a, bbox_inches="tight")
            plt.close(fig)
        paths.append(path_4a)

    if pos_data and neg_data:
        path_4b = out_dir / "stage4_4b_code_length_comparison.png"
        pos_values = [value for _, value in pos_data]
        neg_map = dict(neg_data)
        neg_values = [neg_map.get(label, 0.0) for label, _ in pos_data]
        ratio = None
        pos_map = dict(pos_data)
        if pos_map.get("Median") and neg_map.get("Median"):
            ratio = float(pos_map["Median"]) / float(neg_map["Median"])
        fig, ax = plt.subplots(figsize=(9.4, 4.9))
        x = np.arange(len(pos_data))
        width = 0.38
        bars_pos = ax.bar(
            x - width / 2,
            pos_values,
            width,
            label="Target functions (positives)",
            color=COLORBLIND_PALETTE[0],
        )
        bars_neg = ax.bar(
            x + width / 2,
            neg_values,
            width,
            label="Negative decoy functions",
            color=COLORBLIND_PALETTE[1],
        )
        for bars in (bars_pos, bars_neg):
            for rect in bars:
                height = rect.get_height()
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    height,
                    format_compact_number(height),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([label for label, _ in pos_data], fontsize=9)
        max_value = max(pos_values + neg_values)
        ax.set_ylim(0, max_value * 1.22 if max_value > 0 else 1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_compact_number(v)))
        ax.set_ylabel("Characters per function")
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        if ratio is not None and math.isfinite(ratio) and ratio >= 1.75:
            title_4b = "Target Functions Run About Twice the Decoy Length"
        elif ratio is not None and math.isfinite(ratio) and ratio >= 1.2:
            title_4b = "Target Functions Run Longer Than Negative Decoys"
        else:
            title_4b = "Target Functions versus Negative Decoy Lengths"
        subtitle_4b = _stage4_code_length_subtitle(results, pos_data, neg_data)
        set_insight_title(ax, title_4b, subtitle_4b)
        fig.savefig(path_4b, bbox_inches="tight")
        plt.close(fig)
        paths.append(path_4b)

    return paths


def _stage5_flat_payload(results: dict) -> dict:
    """Minimal flat metrics (e.g. a contamination count) as a pseudo-stage."""
    if not isinstance(results, dict):
        return {}
    contamination = {
        key: results[key]
        for key in ("pairs_audited", "contaminated_pairs", "contamination_pct")
        if isinstance(results.get(key), (int, float))
    }
    score_rank = {
        key: results[key]
        for key in ("rank_le10_pct", "rank_gt10_pct")
        if isinstance(results.get(key), (int, float))
    }
    payload: dict = {}
    if contamination:
        payload["contamination"] = contamination
    if score_rank:
        payload["score_rank"] = score_rank
    return payload


def _stage5_stage_payloads(results: dict) -> list[tuple[str, dict]]:
    payloads: list[tuple[str, dict]] = []
    for key, label in (("step5", "Mined"), ("step6", "Expanded"), ("step7", "Filtered")):
        payload = results.get(key)
        if isinstance(payload, dict) and payload:
            payloads.append((label, payload))
    if not payloads:
        flat = _stage5_flat_payload(results)
        if flat:
            payloads.append(("Audited", flat))
    return payloads


def _stage5_has_content(results: dict) -> bool:
    if not isinstance(results, dict) or not results:
        return False
    for _label, payload in _stage5_stage_payloads(results):
        contamination = payload.get("contamination") or {}
        if any(
            isinstance(contamination.get(key), (int, float)) and contamination[key]
            for key in ("pairs_audited", "contaminated_pairs")
        ):
            return True
        dups = payload.get("near_duplicates") or {}
        if any(
            isinstance(dups.get(key), (int, float)) and dups[key]
            for key in ("query_exact_dups", "positive_code_exact_dups")
        ):
            return True
        score_rank = payload.get("score_rank") or {}
        if isinstance(score_rank.get("rank_le10_pct"), (int, float)):
            return True
        if isinstance((score_rank.get("positive_code_score") or {}).get("median"), (int, float)):
            return True
        band = score_rank.get("hard_negative_band") or {}
        if isinstance((band.get("score_gap_vs_hardest") or {}).get("median"), (int, float)):
            return True
    split = results.get("split_feasibility") or {}
    tier_balance = split.get("tier_balance") or {}
    if isinstance(tier_balance, dict):
        if any(isinstance(value, (int, float)) and value > 0 for value in tier_balance.values()):
            return True
    return False


def _stage5_leakage_rows(payloads: list[tuple[str, dict]]) -> list[dict]:
    rows: list[dict] = []
    for label, payload in payloads:
        contamination = payload.get("contamination") or {}
        dups = payload.get("near_duplicates") or {}
        audited = contamination.get("pairs_audited")
        contaminated = contamination.get("contaminated_pairs")
        query_pct = code_pct = None
        if isinstance(audited, (int, float)) and float(audited) > 0:
            query_dups = dups.get("query_exact_dups")
            code_dups = dups.get("positive_code_exact_dups")
            if isinstance(query_dups, (int, float)):
                query_pct = 100.0 * float(query_dups) / float(audited)
            if isinstance(code_dups, (int, float)):
                code_pct = 100.0 * float(code_dups) / float(audited)
        has_counts = isinstance(contaminated, (int, float))
        if query_pct is None and code_pct is None and not has_counts:
            continue
        rows.append(
            {
                "label": label,
                "query_pct": query_pct,
                "code_pct": code_pct,
                "contaminated": float(contaminated) if has_counts else None,
            }
        )
    return rows


def _stage5_paired_values(payloads, getter):
    """(before, after) metric pair from the Expanded and Filtered stages."""
    by_label = {label: payload for label, payload in payloads}
    before = getter((by_label.get("Expanded") or {}).get("score_rank") or {})
    after = getter((by_label.get("Filtered") or {}).get("score_rank") or {})
    return before, after


def _before_after_bars(ax, values: list[float], labels: list[str], colors: list[str]) -> None:
    span = max((abs(value) for value in values), default=1.0) or 1.0
    bars = ax.bar(labels, values, color=colors[: len(values)], width=0.55)
    top = max(values + [0.0]) + span * 0.25
    has_neg = min(values + [0.0]) < 0
    bottom = (min(values) - span * 0.25) if has_neg else 0.0
    ax.set_ylim(bottom, top)
    if has_neg:
        ax.axhline(0, color="#888888", linewidth=0.8)
    for rect, value in zip(bars, values):
        offset = span * 0.04
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            value + offset if value >= 0 else value - offset,
            f"{value:+.1f}" if value < 0 else f"{value:,.1f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
        )


def _pass_rate_panel(ax, pre: dict, post: dict) -> None:
    values: list[float] = []
    labels: list[str] = []
    for name, score_rank in (("Before\nfiltering", pre), ("After\nfiltering", post)):
        pct = score_rank.get("rank_le10_pct")
        if isinstance(pct, (int, float)):
            n = (score_rank.get("positive_code_score") or {}).get("n")
            label = name
            if isinstance(n, (int, float)) and float(n) > 0:
                label += f"\n{int(n):,} pairs"
            labels.append(label)
            values.append(float(pct))
    _before_after_bars(ax, values, labels, [COLORBLIND_PALETTE[1], COLORBLIND_PALETTE[2]])
    ax.set_ylabel("Targets within cutoff (%)", fontsize=9)


def _median_score_panel(ax, pre: dict, post: dict) -> None:
    values: list[float] = []
    labels: list[str] = []
    for name, score_rank in (("Before\nfiltering", pre), ("After\nfiltering", post)):
        median = (score_rank.get("positive_code_score") or {}).get("median")
        if isinstance(median, (int, float)):
            labels.append(name)
            values.append(float(median))
    _before_after_bars(ax, values, labels, [COLORBLIND_PALETTE[1], COLORBLIND_PALETTE[2]])
    ax.set_ylabel("Median relevance score", fontsize=9)


def _score_gap_panel(ax, pre: dict, post: dict) -> None:
    values: list[float] = []
    labels: list[str] = []
    for name, score_rank in (("Before\nfiltering", pre), ("After\nfiltering", post)):
        gap = ((score_rank.get("hard_negative_band") or {}).get("score_gap_vs_hardest") or {}).get(
            "median"
        )
        if isinstance(gap, (int, float)):
            labels.append(name)
            values.append(float(gap))
    _before_after_bars(ax, values, labels, [COLORBLIND_PALETTE[1], COLORBLIND_PALETTE[2]])
    ax.set_ylabel("Gap vs hardest negative", fontsize=9)


def _leakage_panel(ax, rows: list[dict]) -> None:
    from matplotlib.ticker import FuncFormatter

    positions = np.arange(len(rows))
    pct_mode = any(
        row["query_pct"] is not None or row["code_pct"] is not None for row in rows
    )
    if pct_mode:
        width = 0.36
        query_values = [
            row["query_pct"] if row["query_pct"] is not None else 0.0 for row in rows
        ]
        code_values = [
            row["code_pct"] if row["code_pct"] is not None else 0.0 for row in rows
        ]
        bars_query = ax.bar(
            positions - width / 2,
            query_values,
            width,
            label="Repeated queries",
            color=COLORBLIND_PALETTE[0],
        )
        bars_code = ax.bar(
            positions + width / 2,
            code_values,
            width,
            label="Repeated target code",
            color=COLORBLIND_PALETTE[1],
        )
        for bars, values in ((bars_query, query_values), (bars_code, code_values)):
            for rect, value in zip(bars, values):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height() + 1.2,
                    f"{value:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_ylim(0, max(query_values + code_values + [5.0]) * 1.28)
        ax.set_ylabel("Share of pairs (%)", fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    else:
        values = [max(float(row["contaminated"] or 0), 0.0) for row in rows]
        bars = ax.bar(positions, values, color=COLORBLIND_PALETTE[3], width=0.5)
        for rect, value in zip(bars, values):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height(),
                f"{int(value):,}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylim(0, max(values + [1.0]) * 1.3)
        ax.set_ylabel("Contaminated pairs", fontsize=9)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [
            f"{row['label']}\n"
            + (
                "0 leaked"
                if not row["contaminated"]
                else f"{int(row['contaminated']):,} leaked"
            )
            for row in rows
        ],
        fontsize=9,
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_compact_number(v)))


def _stage5_5a_subtitle(pre: dict, post: dict, leakage_rows: list[dict]) -> str:
    parts: list[str] = []
    pre_pct, post_pct = pre.get("rank_le10_pct"), post.get("rank_le10_pct")
    if isinstance(pre_pct, (int, float)) and isinstance(post_pct, (int, float)):
        parts.append(
            f"Targets within the top-10 cutoff rise from {float(pre_pct):.1f}% "
            f"to {float(post_pct):.1f}%"
        )
    elif isinstance(post_pct, (int, float)):
        parts.append(f"{float(post_pct):.1f}% of retained pairs sit within the top-10 cutoff")
    pre_score = (pre.get("positive_code_score") or {}).get("median")
    post_score = (post.get("positive_code_score") or {}).get("median")
    if isinstance(pre_score, (int, float)) and isinstance(post_score, (int, float)):
        parts.append(
            f"median relevance climbs from {float(pre_score):.1f} to {float(post_score):.1f}"
        )
    if leakage_rows:
        contaminated = [int(row["contaminated"] or 0) for row in leakage_rows]
        if max(contaminated) == 0:
            parts.append(
                f"no positive leaks into its own negatives across {len(contaminated)} audit points"
            )
        else:
            parts.append(
                f"{max(contaminated):,} contaminated pairs flagged across "
                f"{len(contaminated)} audit points"
            )
    if not parts:
        return "Leakage and duplicate audit across pipeline stages"
    return "; ".join(parts)


def _stage5_single_texts(cutoff_titles: list[str], leakage_rows: list[dict]) -> tuple[str, str]:
    if leakage_rows and not cutoff_titles:
        contaminated = [int(row["contaminated"] or 0) for row in leakage_rows]
        if max(contaminated) == 0:
            title = "No Positive Leaks Into Its Own Negatives"
            lead = f"0 contaminated pairs across {len(contaminated)} audit points"
        else:
            title = "Contamination Check Flags Pairs to Resolve"
            lead = f"{max(contaminated):,} contaminated pairs across {len(contaminated)} audit points"
        last = leakage_rows[-1]
        if last["query_pct"] is not None and last["code_pct"] is not None:
            lead += (
                f"; {last['query_pct']:.1f}% of pairs repeat a query versus "
                f"{last['code_pct']:.1f}% repeating target code"
            )
        return title, lead
    if "pass rate" in cutoff_titles[0].lower():
        return (
            "The Cutoff Is the Real Filter",
            "Share of pairs whose positive target ranks inside the top 10",
        )
    if "relevance" in cutoff_titles[0].lower():
        return (
            "Filtering Lifts Median Relevance",
            "Median relevance score before and after quality filtering",
        )
    return (
        "Retained Pairs Outscore Their Hardest Negative",
        "Median positive-minus-hardest-negative score gap by stage",
    )


def make_stage5_charts(results: dict, out_dir: Path) -> list[Path]:
    """Write Stage 5 cutoff/leakage and split-tier PNGs; skip when empty."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_eda_theme()

    results = results if isinstance(results, dict) else {}
    if not _stage5_has_content(results):
        return []

    payloads = _stage5_stage_payloads(results)
    by_label = {label: payload for label, payload in payloads}
    pre = (by_label.get("Expanded") or {}).get("score_rank") or {}
    post = (by_label.get("Filtered") or {}).get("score_rank") or {}
    leakage_rows = _stage5_leakage_rows(payloads)

    cutoff_panels: list[tuple[str, object]] = []
    if isinstance(pre.get("rank_le10_pct"), (int, float)) or isinstance(
        post.get("rank_le10_pct"), (int, float)
    ):
        cutoff_panels.append(("Pass rate", lambda ax: _pass_rate_panel(ax, pre, post)))
    if isinstance((pre.get("positive_code_score") or {}).get("median"), (int, float)) or isinstance(
        (post.get("positive_code_score") or {}).get("median"), (int, float)
    ):
        cutoff_panels.append(
            ("Median relevance", lambda ax: _median_score_panel(ax, pre, post))
        )
    pre_gap = ((pre.get("hard_negative_band") or {}).get("score_gap_vs_hardest") or {}).get(
        "median"
    )
    post_gap = ((post.get("hard_negative_band") or {}).get("score_gap_vs_hardest") or {}).get(
        "median"
    )
    if isinstance(pre_gap, (int, float)) or isinstance(post_gap, (int, float)):
        cutoff_panels.append(("Gap vs hardest negative", lambda ax: _score_gap_panel(ax, pre, post)))

    paths: list[Path] = []
    if cutoff_panels or leakage_rows:
        path_5a = out_dir / "stage5_5a_cutoff_and_leakage_audit.png"
        renderers = list(cutoff_panels)
        if leakage_rows:
            renderers.append(("Duplicates & leakage", lambda ax: _leakage_panel(ax, leakage_rows)))
        if len(renderers) == 1:
            fig, ax = plt.subplots(figsize=(9.0, 4.9))
            renderers[0][1](ax)
            title_5a, source_5a = _stage5_single_texts(
                [title for title, _ in cutoff_panels], leakage_rows
            )
            set_insight_title(ax, title_5a, source_5a)
            fig.savefig(path_5a, bbox_inches="tight")
            plt.close(fig)
        else:
            fig, axes = plt.subplots(1, len(renderers), figsize=(3.7 * len(renderers), 4.9))
            for ax, (panel_title, render) in zip(np.atleast_1d(axes), renderers):
                render(ax)
                ax.set_title(panel_title, fontsize=10.5, pad=6)
            fig.suptitle(
                "Quality Filtering Sharpens Retrieval Without Leaking Positives",
                x=0.04,
                y=0.98,
                ha="left",
                fontsize=13,
                fontweight="bold",
            )
            fig.text(
                0.04,
                0.895,
                _stage5_5a_subtitle(pre, post, leakage_rows),
                fontsize=9,
                color="#555555",
                ha="left",
            )
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(path_5a, bbox_inches="tight")
            plt.close(fig)
        paths.append(path_5a)

    split = results.get("split_feasibility")
    split = split if isinstance(split, dict) else {}
    tier_balance = split.get("tier_balance")
    tier_balance = tier_balance if isinstance(tier_balance, dict) else {}
    tier_order = ("zero", "small", "medium", "large", "heavy")
    tier_values = [float(tier_balance.get(tier) or 0) for tier in tier_order]
    if any(value > 0 for value in tier_values):
        path_5b = out_dir / "stage5_5b_split_tier_skew.png"
        display_labels = [
            "Zero\n(0)",
            "Small\n(1-5)",
            "Medium\n(6-30)",
            "Large\n(31-100)",
            "Heavy\n(>100)",
        ]
        fig, ax = plt.subplots(figsize=(8.8, 4.9))
        bars = ax.bar(display_labels, tier_values, color=COLORBLIND_PALETTE[0])
        for rect, value in zip(bars, tier_values):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height(),
                f"{int(value):,}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        ax.set_ylabel("Repositories")
        source_parts: list[str] = []
        dominance = split.get("large_repo_dominance")
        if isinstance(dominance, (int, float)) and math.isfinite(float(dominance)):
            source_parts.append(
                f"Large + heavy repositories hold {float(dominance):.1f}% of filtered instances"
            )
        violations = split.get("overlap_violations")
        if isinstance(violations, (int, float)) and int(violations) > 0:
            source_parts.append(f"{int(violations):,} split overlap violations")
        else:
            source_parts.append("no split overlap violations")
        source_parts.append(chart_source_line(int(sum(tier_values))))
        set_insight_title(
            ax,
            "Splitting Must Stratify by Repository Size",
            " | ".join(source_parts),
        )
        fig.savefig(path_5b, bbox_inches="tight")
        plt.close(fig)
        paths.append(path_5b)

    return paths
