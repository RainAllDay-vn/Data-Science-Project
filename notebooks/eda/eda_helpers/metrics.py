"""Pure analysis metrics for the EDA notebooks.

Robust distribution summaries, Gini concentration, table-quality profiling,
and scope banners. No I/O, no plotting — safe to import anywhere.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd


def compute_gini(values) -> float:
    """Gini concentration of a non-negative numeric sample (finite-population definition).

    Empty, all-missing, non-positive-sum, or all-non-finite inputs return 0.0;
    NaN/None/inf values are dropped before computing. Maximal concentration
    among n holders approaches (n - 1) / n.
    """
    vals = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    if n == 0:
        return 0.0
    total = float(vals.sum())
    if total <= 0.0:
        return 0.0
    sorted_vals = np.sort(vals)
    ranks = np.arange(1, n + 1, dtype=float)
    gini = 2.0 * float(np.dot(ranks, sorted_vals)) / (n * total) - (n + 1.0) / n
    return float(min(max(gini, 0.0), 1.0))


def summarize_distribution(values, name: str = "") -> dict:
    """Classical + robust distribution summary of a numeric sample.

    Missing values (NaN/None/non-numeric) are counted in ``missing_n`` and
    excluded from every statistic; empty samples return None for each
    statistic while keeping every key present.
    """
    raw = pd.Series(list(values))
    numeric_arr = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
    finite_mask = np.isfinite(numeric_arr)
    missing_n = int(len(raw) - int(finite_mask.sum()))
    vals = numeric_arr[finite_mask]
    n = int(vals.size)
    stats: dict = {"name": name, "n": n, "missing_n": missing_n}
    stat_keys = (
        "mean",
        "sd",
        "median",
        "iqr",
        "mad",
        "p10",
        "p90",
        "p99",
        "trimmed_mean_5pct",
        "log1p_median",
    )
    if n == 0:
        stats.update({key: None for key in stat_keys})
        return stats
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    median = float(np.median(vals))
    p25, p75 = (float(q) for q in np.percentile(vals, [25, 75]))
    p10, p90, p99 = (float(q) for q in np.percentile(vals, [10, 90, 99]))
    mad = float(np.median(np.abs(vals - median)))
    sorted_vals = np.sort(vals)
    trim_k = int(n * 0.05)
    if trim_k > 0 and n - 2 * trim_k > 0:
        trimmed_mean = float(np.mean(sorted_vals[trim_k : n - trim_k]))
    else:
        trimmed_mean = mean
    log1p_median = float(np.median(np.log1p(np.clip(vals, 0.0, None))))
    stats.update(
        {
            "mean": mean,
            "sd": sd,
            "median": median,
            "iqr": float(p75 - p25),
            "mad": mad,
            "p10": p10,
            "p90": p90,
            "p99": p99,
            "trimmed_mean_5pct": trimmed_mean,
            "log1p_median": log1p_median,
        }
    )
    return stats


def summarize_table_quality(df: pd.DataFrame, max_cols: int = 20) -> pd.DataFrame:
    """Per-column dtype / null / cardinality profile of the first ``max_cols`` columns."""
    frame = pd.DataFrame(df).iloc[:, : max(0, int(max_cols))]
    n_rows = len(frame)
    rows: list[dict] = []
    for column in frame.columns:
        col = frame[column]
        non_null = col.dropna()
        non_null_count = int(len(non_null))
        try:
            unique_count = int(non_null.nunique())
        except TypeError:
            unique_count = len(
                {
                    json.dumps(
                        val,
                        sort_keys=True,
                        default=lambda obj: obj.tolist() if isinstance(obj, np.ndarray) else str(obj),
                    )
                    for val in non_null
                }
            )
        rows.append(
            {
                "column": column,
                "dtype": str(col.dtype),
                "non_null_count": non_null_count,
                "non_null_pct": (100.0 * non_null_count / n_rows) if n_rows else 0.0,
                "unique_count": unique_count,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["column", "dtype", "non_null_count", "non_null_pct", "unique_count"],
    )


def format_scope_banner(stage: str, unit: str, scope: str, *, exact_full_corpus: bool) -> str:
    """One-line banner stating stage, analysis unit, scope, and data basis."""
    basis = "EXACT FULL CORPUS" if exact_full_corpus else "UPSTREAM REFERENCE"
    return f"{stage} | unit: {unit} | {scope} | data basis: {basis}"


_FIELD_PRESENTATION_MAP: dict[str, tuple[str, str]] = {
    "instance_id": ("Task Instance ID", "Unique identifier for the issue/PR task"),
    "repo": ("Repository", "Source GitHub repository (owner/name)"),
    "base_commit": ("Base Commit", "Git commit hash prior to the fix"),
    "query": ("Issue / PR Query", "Natural-language problem description"),
    "positive_id": ("Target Function ID", "File path and symbol of the target function"),
    "positive_code": ("Target Function Code", "Source code of the target function"),
    "positive_code_score": ("Relevance Score", "Retrieval matching score"),
    "positive_code_rank": ("Relevance Rank", "Rank position of the target function"),
}


def _friendly_dtype(dtype_str: str) -> str:
    lower = dtype_str.lower()
    if "float" in lower:
        return "Decimal"
    if "int" in lower:
        return "Integer"
    if "bool" in lower:
        return "Boolean"
    return "Text"


def format_schema_quality_table(df: pd.DataFrame, max_cols: int = 20) -> pd.DataFrame:
    """Presentation-ready schema and completeness table with human-readable labels."""
    quality = summarize_table_quality(df, max_cols=max_cols)
    if quality.empty:
        return pd.DataFrame(
            columns=["Field", "Description", "Type", "Completeness", "Unique Values"]
        )
    rows: list[dict[str, str]] = []
    for _, row in quality.iterrows():
        col_name = str(row["column"])
        label, desc = _FIELD_PRESENTATION_MAP.get(
            col_name, (col_name.replace("_", " ").title(), "Corpus attribute")
        )
        rows.append(
            {
                "Field": label,
                "Description": desc,
                "Type": _friendly_dtype(str(row["dtype"])),
                "Completeness": f"{float(row['non_null_pct']):.1f}% ({int(row['non_null_count']):,})",
                "Unique Values": f"{int(row['unique_count']):,}",
            }
        )
    return pd.DataFrame(rows)


def format_example_preview(df: pd.DataFrame, n: int = 2) -> pd.DataFrame:
    """Return a compact, readable preview of ``n`` training examples."""
    columns = ["Task Instance", "Issue / PR Query (excerpt)", "Target Function", "Score", "Rank"]
    frame = pd.DataFrame(df)
    if frame.empty or n <= 0:
        return pd.DataFrame(columns=columns)

    def _truncate(val: object, limit: int = 64) -> str:
        text = " ".join(str(val or "").split())
        return text if len(text) <= limit else text[: limit - 3] + "..."

    rows: list[dict[str, object]] = []
    for _, row in frame.head(n).iterrows():
        rows.append(
            {
                "Task Instance": str(row.get("instance_id", "")),
                "Issue / PR Query (excerpt)": _truncate(row.get("query", ""), 68),
                "Target Function": _truncate(row.get("positive_id", ""), 42),
                "Score": round(float(row["positive_code_score"]), 2)
                if pd.notna(row.get("positive_code_score"))
                else None,
                "Rank": int(row["positive_code_rank"])
                if pd.notna(row.get("positive_code_rank"))
                else None,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _format_stat_value(val: float | None, decimals: int = 1) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    if decimals == 0 or abs(val - round(val)) < 1e-9:
        return f"{int(round(val)):,}"
    return f"{val:,.{decimals}f}"


def format_distribution_table(stage_series: dict[str, object]) -> pd.DataFrame:
    """Format per-repository distribution statistics and Gini into a presentation table."""
    stat_rows = [
        ("Repositories", "n", 0),
        ("Mean", "mean", 1),
        ("Standard deviation", "sd", 1),
        ("Median", "median", 1),
        ("Interquartile range (IQR)", "iqr", 1),
        ("Median absolute deviation (MAD)", "mad", 1),
        ("10th percentile", "p10", 1),
        ("90th percentile", "p90", 1),
        ("99th percentile", "p99", 0),
        ("5% trimmed mean", "trimmed_mean_5pct", 1),
    ]
    data: dict[str, list[str]] = {}
    for stage_label, values in stage_series.items():
        stats = summarize_distribution(values, name=stage_label)
        gini = compute_gini(values)
        col_vals = [_format_stat_value(stats.get(key), dec) for _, key, dec in stat_rows]
        col_vals.append(f"{gini:.3f}")
        data[stage_label] = col_vals
    index_labels = [label for label, _, _ in stat_rows] + ["Gini coefficient"]
    out = pd.DataFrame(data, index=index_labels)
    out.index.name = "Statistic"
    return out


_PRESENTATION_TIER_LABELS: dict[str, str] = {
    "zero": "Zero (0)",
    "small": "Small (1-5)",
    "medium": "Medium (6-30)",
    "large": "Large (31-100)",
    "heavy": "Heavy (>100)",
}


def format_tier_table(
    funnel_df: pd.DataFrame, tier_labels: dict[str, str] | None = None
) -> pd.DataFrame:
    """Format repository tier counts and shares with presentation headers."""
    labels = tier_labels or _PRESENTATION_TIER_LABELS
    frame = pd.DataFrame(funnel_df)
    n_repos = len(frame)
    tier_counts = (
        frame["repo_tier"].value_counts().reindex(list(labels), fill_value=0)
        if "repo_tier" in frame.columns
        else pd.Series(0, index=list(labels))
    )
    rows = []
    for key in labels:
        count = int(tier_counts.get(key, 0))
        share = (100.0 * count / n_repos) if n_repos else 0.0
        display_tier = _PRESENTATION_TIER_LABELS.get(key, labels[key].title())
        rows.append(
            {
                "Repository Tier (Expanded Pairs)": display_tier,
                "Repositories": f"{count:,}",
                "Share of Corpus": f"{share:.1f}%",
            }
        )
    return pd.DataFrame(rows)


def format_top_repos_table(funnel_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Return the top ``n`` repositories by expanded pairs with retention percentages."""
    frame = pd.DataFrame(funnel_df)
    cols = [
        "Repository",
        "Mined Pairs (Step 5)",
        "Expanded Pairs (Step 6)",
        "Filtered Pairs (Step 7)",
        "Step 6 -> 7 Retention",
    ]
    if frame.empty or "step6_pairs" not in frame.columns:
        return pd.DataFrame(columns=cols)
    top = frame.nlargest(n, "step6_pairs")
    rows = []
    for _, row in top.iterrows():
        s5 = int(row.get("step5_pairs", 0) or 0)
        s6 = int(row.get("step6_pairs", 0) or 0)
        s7 = int(row.get("step7_pairs", 0) or 0)
        ret = (100.0 * s7 / s6) if s6 else 0.0
        rows.append(
            {
                "Repository": str(row.get("repo_stem", "")).replace("__", "/"),
                "Mined Pairs (Step 5)": f"{s5:,}",
                "Expanded Pairs (Step 6)": f"{s6:,}",
                "Filtered Pairs (Step 7)": f"{s7:,}",
                "Step 6 -> 7 Retention": f"{ret:.1f}%",
            }
        )
    return pd.DataFrame(rows, columns=cols)


def format_dropped_repos_table(funnel_df: pd.DataFrame) -> pd.DataFrame:
    """Return repositories dropped after pair mining with plain-English reasons."""
    frame = pd.DataFrame(funnel_df)
    cols = ["Repository", "Mined Pairs (Step 5)", "Expanded Pairs (Step 6)", "Reason"]
    if frame.empty or "dropped_after_step5" not in frame.columns:
        return pd.DataFrame(columns=cols)
    dropped = frame.loc[frame["dropped_after_step5"].astype(bool)]
    rows = []
    for _, row in dropped.sort_values("repo_stem").iterrows():
        s5 = int(row.get("step5_pairs", 0) or 0)
        s6 = int(row.get("step6_pairs", 0) or 0)
        reason = "Zero mined pairs to expand" if s5 == 0 else "Excluded before expansion"
        rows.append(
            {
                "Repository": str(row.get("repo_stem", "")).replace("__", "/"),
                "Mined Pairs (Step 5)": f"{s5:,}",
                "Expanded Pairs (Step 6)": f"{s6:,}",
                "Reason": reason,
            }
        )
    return pd.DataFrame(rows, columns=cols)
