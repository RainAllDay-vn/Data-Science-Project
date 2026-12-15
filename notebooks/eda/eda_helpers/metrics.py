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
