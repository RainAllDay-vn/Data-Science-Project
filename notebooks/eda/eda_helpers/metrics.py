"""Pure analysis metrics for the EDA notebooks.

Robust distribution summaries, Gini concentration, table-quality profiling,
and scope banners. No I/O, no plotting — safe to import anywhere.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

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


_GITHUB_PREFIX = "https://github.com/"


def _is_missing_scalar(value: object) -> bool:
    try:
        missing = pd.isna(value)
    except Exception:
        return False
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _github_url_segments(url: str) -> list[str]:
    """Segments after the GitHub prefix, stripped like the Step 2 collector.

    Mirrors ``src/collect/step2_get_valid_urls.py``: the collector searches
    for the ``https://github.com`` substring, splits the remainder on ``/``
    and keeps the stripped non-empty pieces, so deep links truncate to the
    first two segments and surrounding whitespace never creates a segment.
    """
    start = url.index(_GITHUB_PREFIX) + len(_GITHUB_PREFIX)
    return [part.strip() for part in url[start:].split("/") if part.strip() != ""]


def categorize_github_url(url: str | None) -> str:
    """Classify one package homepage URL as null / non-GitHub / unparseable / valid.

    The substring gate is intentionally strict, exactly like the Step 2
    collector: only URLs containing ``https://github.com/`` can be valid, so
    SSH-style, plain-HTTP, and other-host links are ``"non_github"`` rather
    than being repaired.
    """
    if url is None or _is_missing_scalar(url):
        return "null"
    text = url if isinstance(url, str) else str(url)
    if not text.strip():
        return "null"
    if _GITHUB_PREFIX not in text:
        return "non_github"
    if len(_github_url_segments(text)) < 2:
        return "parse_failure"
    return "parsed_ok"


def _owner_repo_from_github_url(url: object) -> str | None:
    if categorize_github_url(url) != "parsed_ok":  # type: ignore[arg-type]
        return None
    segments = _github_url_segments(str(url))
    return f"{segments[0]}/{segments[1]}"


def audit_step2_urls(step1_df: pd.DataFrame) -> dict:
    """Audit Step 1 package URLs exactly as the Step 2 collector would parse them."""
    frame = pd.DataFrame(step1_df) if step1_df is not None else pd.DataFrame()
    total = int(len(frame))
    urls = list(frame["github"]) if "github" in frame.columns else []
    categories = [categorize_github_url(url) for url in urls]
    counts = {"null": 0, "non_github": 0, "parse_failure": 0, "parsed_ok": 0}
    for category in categories:
        counts[category] = counts.get(category, 0) + 1
    parsed = counts["parsed_ok"]
    retained_vs_dropped: dict[str, dict[str, dict]] = {"retained": {}, "dropped": {}}
    if len(categories) == total and total:
        retained_mask = pd.Series([c == "parsed_ok" for c in categories], index=frame.index)
    else:
        retained_mask = pd.Series([False] * total, index=frame.index)
    for column in ("rank", "stars", "pulls"):
        if column not in frame.columns:
            continue
        retained_vs_dropped["retained"][column] = summarize_distribution(
            frame.loc[retained_mask, column], name=column
        )
        retained_vs_dropped["dropped"][column] = summarize_distribution(
            frame.loc[~retained_mask, column], name=column
        )
    unique_repos = {
        owner_repo
        for url in urls
        if (owner_repo := _owner_repo_from_github_url(url)) is not None
    }
    repo_package_counts: dict[str, int] = {}
    for url in urls:
        owner_repo = _owner_repo_from_github_url(url)
        if owner_repo is not None:
            repo_package_counts[owner_repo] = repo_package_counts.get(owner_repo, 0) + 1
    shared_repos = sum(1 for count in repo_package_counts.values() if count > 1)
    return {
        "retention_rate": (parsed / total) if total else 0.0,
        "category_counts": counts,
        "retained_vs_dropped": retained_vs_dropped,
        "total_packages": total,
        "retained_packages": int(parsed),
        "dropped_packages": int(total - parsed),
        "unique_owner_repos": int(len(unique_repos)),
        "shared_owner_repos": int(shared_repos),
    }


def count_pypi_repo_collisions(step1_df: pd.DataFrame) -> pd.DataFrame:
    """Count packages sharing each parsed repository, preserving collector casing.

    The owner/repository pair keeps the first two stripped URL segments
    byte-for-byte (including any ``.git`` suffix the collector kept), because
    Step 2's downstream naming is built from that exact string.
    """
    columns = ["owner_repo", "package_count", "packages"]
    frame = pd.DataFrame(step1_df) if step1_df is not None else pd.DataFrame()
    if frame.empty or "github" not in frame.columns:
        return pd.DataFrame(columns=columns)
    names = list(frame["name"]) if "name" in frame.columns else [""] * len(frame)
    grouped: dict[str, list[str]] = {}
    for url, name in zip(frame["github"], names):
        owner_repo = _owner_repo_from_github_url(url)
        if owner_repo is None:
            continue
        grouped.setdefault(owner_repo, []).append("" if _is_missing_scalar(name) else str(name))
    rows = [
        {"owner_repo": repo, "package_count": len(packages), "packages": packages}
        for repo, packages in grouped.items()
    ]
    result = pd.DataFrame(rows, columns=columns)
    if result.empty:
        return result
    return (
        result.sort_values(["package_count", "owner_repo"], ascending=[False, True])
        .reset_index(drop=True)
    )


def step2_crawl_dropoffs(step2_stems, task_stems, pr_stems) -> dict:
    """Sorted Step 2 repositories absent from task scraping and PR scraping.

    Comparison happens on canonical repository stems, but the returned lists
    preserve the caller's original repository strings, sorted for display.
    """

    def _as_list(values) -> list:
        if values is None:
            return []
        return list(values)

    step2_list = _as_list(step2_stems)

    def _normalized(values) -> set[str]:
        from .loaders import normalize_repo_stem

        return {normalize_repo_stem(value) for value in _as_list(values)}

    task_stems_normalized = _normalized(task_stems)
    pr_stems_normalized = _normalized(pr_stems)

    def _missing(present: set[str]) -> list:
        from .loaders import normalize_repo_stem

        return sorted(
            str(value) for value in step2_list if normalize_repo_stem(value) not in present
        )

    return {
        "tasks_missing": _missing(task_stems_normalized),
        "prs_missing": _missing(pr_stems_normalized),
    }


def _clean_text(value: object) -> str:
    if value is None or _is_missing_scalar(value):
        return ""
    return value if isinstance(value, str) else str(value)


def _text_column_texts(frame: pd.DataFrame, column: str) -> list[str]:
    if column not in frame.columns:
        return []
    return [_clean_text(value) for value in frame[column]]


def _short_char_rate(texts: list[str]) -> float:
    if not texts:
        return 0.0
    return 100.0 * sum(1 for text in texts if len(text) < 50) / len(texts)


def issue_length_stats(df: pd.DataFrame) -> dict:
    """Character/word length distributions for issue text and hints text."""
    frame = pd.DataFrame(df) if df is not None else pd.DataFrame()
    result: dict[str, object] = {}
    short_rates: dict[str, float] = {}
    for field in ("problem_statement", "hints_text"):
        texts = _text_column_texts(frame, field)
        char_counts = [len(text) for text in texts]
        word_counts = [len(text.split()) for text in texts]
        result[f"{field}_chars"] = summarize_distribution(char_counts, name=f"{field}_chars")
        result[f"{field}_words"] = summarize_distribution(word_counts, name=f"{field}_words")
        short_rates[field] = _short_char_rate(texts)
    result["short_rates"] = short_rates
    return result


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _patch_counts_fast(text: str) -> tuple[int, int, int, int]:
    """Single-pass unified-diff counts matching ``unidiff.PatchSet`` semantics.

    Returns ``(files_changed, hunks, lines_added, lines_deleted)``. Files are
    counted from ``diff --git `` headers seen outside hunks, falling back to
    ``+++ `` headers for plain ``diff -u`` patches (``files = git_headers or
    plus_headers``) — so rename-only, binary, mode-only, and empty-new-file
    entries (which have a ``diff --git`` header but no ``+++`` line) each count
    as one file, exactly as ``unidiff`` counts them. Hunk bodies are consumed
    according to the ``@@ -old,n +new,n @@`` counts (a blank line counts as
    context and ``\\`` lines such as ``\\ No newline...`` are skipped), so
    header-like lines inside a hunk are never mistaken for file headers.

    Malformed or truncated patches — a hunk cut short by EOF or by the next
    header, a body line without a ``+``/``-``/space prefix, a body line that
    overruns its side's remaining count, a ``+++`` target with no preceding
    ``---``/``diff --git`` source, or a hunk before any file header — return
    ``(0, 0, 0, 0)``, mirroring :func:`patch_breadth_stats`, which maps every
    ``unidiff`` parse error to zero breadth. A malformed ``@@`` header alone
    is ignored (no hunk counted), again as ``unidiff`` does.
    """
    if not text:
        return (0, 0, 0, 0)
    git_headers = plus_headers = hunks = lines_added = lines_deleted = 0
    remaining_old = remaining_new = 0
    in_hunk = False
    seen_file = False
    segment_git = False
    segment_source = False
    # Split on "\n" only: str.splitlines() also breaks on \x85/\u2028/etc.
    # inside minified-file lines, which unidiff (StringIO) does not.
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    for raw_line in lines:
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if in_hunk and (remaining_old > 0 or remaining_new > 0):
            if line.startswith("\\"):
                continue
            if line == "":
                if remaining_old <= 0 or remaining_new <= 0:
                    return (0, 0, 0, 0)
                remaining_old -= 1
                remaining_new -= 1
                continue
            prefix = line[:1]
            if prefix == "+":
                if remaining_new <= 0:
                    return (0, 0, 0, 0)
                lines_added += 1
                remaining_new -= 1
            elif prefix == "-":
                if remaining_old <= 0:
                    return (0, 0, 0, 0)
                lines_deleted += 1
                remaining_old -= 1
            elif prefix == " ":
                if remaining_old <= 0 or remaining_new <= 0:
                    return (0, 0, 0, 0)
                remaining_old -= 1
                remaining_new -= 1
            else:
                return (0, 0, 0, 0)
            continue
        if line.startswith("diff --git "):
            git_headers += 1
            in_hunk = False
            remaining_old = remaining_new = 0
            seen_file = True
            segment_git = True
            segment_source = False
        elif line.startswith("--- "):
            segment_source = True
            in_hunk = False
            if not segment_git:
                seen_file = False
        elif line.startswith("+++ "):
            if not (segment_git or segment_source):
                return (0, 0, 0, 0)
            plus_headers += 1
            in_hunk = False
            remaining_old = remaining_new = 0
            seen_file = True
            segment_git = False
            segment_source = False
        elif line.startswith("@@"):
            match = _HUNK_HEADER_RE.match(line)
            if match is None:
                in_hunk = False
                remaining_old = remaining_new = 0
                continue
            if not seen_file:
                return (0, 0, 0, 0)
            hunks += 1
            remaining_old = int(match.group(2)) if match.group(2) is not None else 1
            remaining_new = int(match.group(4)) if match.group(4) is not None else 1
            in_hunk = True
    if in_hunk and (remaining_old > 0 or remaining_new > 0):
        return (0, 0, 0, 0)
    files_changed = git_headers or plus_headers
    return (files_changed, hunks, lines_added, lines_deleted)


def patch_breadth_stats(df: pd.DataFrame) -> dict:
    """Files/hunks/lines-changed distributions parsed from unified diffs.

    ``unidiff`` is imported lazily inside this function so importing the
    helpers package stays side-effect free. Malformed diffs and empty
    patches count as zero breadth instead of crashing, and the test patch
    column is never required to exist.
    """
    frame = pd.DataFrame(df) if df is not None else pd.DataFrame()
    keys = ("files_changed", "hunks", "lines_added", "lines_deleted")
    if "patch" not in frame.columns:
        return {key: summarize_distribution([], name=key) for key in keys}
    try:
        from unidiff import PatchSet
    except Exception:
        PatchSet = None  # type: ignore[assignment]
    counts: dict[str, list[int]] = {key: [] for key in keys}
    for raw_patch in frame["patch"]:
        text = _clean_text(raw_patch)
        if not text.strip():
            values = (0, 0, 0, 0)
        elif PatchSet is None:
            values = _patch_counts_fast(text)
        else:
            try:
                patch_set = PatchSet(text)
                added = deleted = 0
                for patched_file in patch_set:
                    for hunk in patched_file:
                        for line in hunk:
                            line_type = getattr(line, "line_type", None)
                            if line_type == "+":
                                added += 1
                            elif line_type == "-":
                                deleted += 1
                            elif getattr(line, "is_added", False):
                                added += 1
                            elif getattr(line, "is_removed", False):
                                deleted += 1
                values = (
                    len(patch_set),
                    sum(len(patched_file) for patched_file in patch_set),
                    added,
                    deleted,
                )
            except Exception:
                values = (0, 0, 0, 0)
        for key, value in zip(keys, values):
            counts[key].append(int(value))
    return {key: summarize_distribution(counts[key], name=key) for key in keys}


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors="coerce", utc=True)


def _is_date_hint_column(column: object) -> bool:
    name = str(column).lower()
    return any(token in name for token in ("date", "time", "created", "updated", "_at"))


def stage3_temporal_span(df: pd.DataFrame) -> dict:
    """Min-to-max span across every datetime-parseable column in a frame."""
    empty_result = {"date_columns": [], "span_days": None}
    frame = pd.DataFrame(df) if df is not None else pd.DataFrame()
    if frame.empty:
        return empty_result
    date_columns: list[str] = []
    global_min = global_max = None
    for column in frame.columns:
        series = frame[column]
        is_datetime = bool(pd.api.types.is_datetime64_any_dtype(series))
        hinted = _is_date_hint_column(column)
        if not (is_datetime or hinted or series.dtype == object or str(series.dtype) == "string"):
            continue
        parsed = _parse_datetime_series(series)
        valid = parsed.dropna()
        if valid.empty:
            continue
        if not (is_datetime or hinted):
            non_null = int(series.notna().sum())
            ratio = (len(valid) / non_null) if non_null else 0.0
            looks_dated = any(
                ("-" in text or "/" in text) for text in (_clean_text(v) for v in series if v is not None)
            )
            if ratio < 0.5 or not looks_dated:
                continue
        date_columns.append(str(column))
        col_min, col_max = valid.min(), valid.max()
        global_min = col_min if global_min is None else min(global_min, col_min)
        global_max = col_max if global_max is None else max(global_max, col_max)
    if not date_columns or global_min is None or global_max is None:
        return empty_result
    return {
        "date_columns": date_columns,
        "span_days": int((global_max - global_min).days),
    }


def summarize_task_metric_frame(df: pd.DataFrame) -> dict:
    """Adapt compact per-task numeric metrics into issue/patch summary structure."""
    frame = pd.DataFrame(df) if df is not None else pd.DataFrame()

    def stats_for(column: str) -> dict:
        if column in frame.columns:
            return summarize_distribution(frame[column], name=column)
        return summarize_distribution([], name=column)

    def short_rate(column: str) -> float:
        if column not in frame.columns or len(frame) == 0:
            return 0.0
        values = pd.to_numeric(frame[column], errors="coerce")
        finite = values[np.isfinite(values.to_numpy(dtype=float))]
        if finite.empty:
            return 0.0
        return float(100.0 * (finite < 50).mean())

    return {
        "issue": {
            "problem_statement_chars": stats_for("ps_chars"),
            "problem_statement_words": stats_for("ps_words"),
            "hints_text_chars": stats_for("hints_chars"),
            "hints_text_words": stats_for("hints_words"),
            "short_rates": {
                "problem_statement": short_rate("ps_chars"),
                "hints_text": short_rate("hints_chars"),
            },
        },
        "patch": {
            "files_changed": stats_for("files_changed"),
            "hunks": stats_for("hunks"),
            "lines_added": stats_for("lines_added"),
            "lines_deleted": stats_for("lines_deleted"),
        },
    }


def _median_of(stats: object, key: str):
    if isinstance(stats, dict):
        sub = stats.get(key)
        if isinstance(sub, dict):
            return sub.get("median")
    return None


def _count_of(stats: object, key: str):
    if isinstance(stats, dict):
        sub = stats.get(key)
        if isinstance(sub, dict):
            return sub.get("n")
    return None


def format_stage2_url_audit_table(audit: dict | None) -> pd.DataFrame:
    """Presentation table for the package-to-repository link audit."""
    audit = audit or {}
    counts = audit.get("category_counts") or {}
    retained = (audit.get("retained_vs_dropped") or {}).get("retained") or {}
    dropped = (audit.get("retained_vs_dropped") or {}).get("dropped") or {}
    retention_pct = 100.0 * float(audit.get("retention_rate") or 0.0)
    total = int(audit.get("total_packages") or 0)
    parsed = int(counts.get("parsed_ok", 0) or 0)
    shared = audit.get("shared_owner_repos")
    rows = [
        ("Total PyPI Packages", f"{total:,}"),
        ("Valid GitHub Links", f"{parsed:,} ({retention_pct:.1f}%)"),
        ("Missing Links", f"{int(counts.get('null', 0) or 0):,}"),
        ("Non-GitHub Links", f"{int(counts.get('non_github', 0) or 0):,}"),
        ("Unparseable Links", f"{int(counts.get('parse_failure', 0) or 0):,}"),
        ("Distinct Repositories", f"{int(audit.get('unique_owner_repos', 0) or 0):,}"),
        (
            "Shared Repositories (Multiple Packages)",
            "—" if shared is None else f"{int(shared):,}",
        ),
        ("Median Stars — Retained", _format_stat_value(_median_of(retained, "stars"), 1)),
        ("Median Stars — Dropped", _format_stat_value(_median_of(dropped, "stars"), 1)),
        ("Median Rank — Retained", _format_stat_value(_median_of(retained, "rank"), 1)),
        ("Median Rank — Dropped", _format_stat_value(_median_of(dropped, "rank"), 1)),
    ]
    return pd.DataFrame(rows, columns=["Measure", "Value"])


def _sample_packages_value(value: object) -> str:
    if isinstance(value, (list, tuple, np.ndarray)):
        names = [str(item) for item in value]
        shown = ", ".join(names[:3])
        if len(names) > 3:
            shown += f" (+{len(names) - 3} more)"
        return shown or "—"
    text = "" if _is_missing_scalar(value) else str(value)
    return text or "—"


def format_stage2_collisions_table(collisions_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Top shared repositories with sample package names for presentation."""
    cols = ["Repository", "Packages Sharing Repository", "Sample Packages"]
    frame = pd.DataFrame(collisions_df) if collisions_df is not None else pd.DataFrame()
    if frame.empty or "owner_repo" not in frame.columns:
        return pd.DataFrame(
            [{"Repository": "—", "Packages Sharing Repository": "—", "Sample Packages": "—"}],
            columns=cols,
        )
    rows = []
    for _, row in frame.head(max(0, int(n))).iterrows():
        rows.append(
            {
                "Repository": str(row.get("owner_repo", "")),
                "Packages Sharing Repository": f"{int(row.get('package_count', 0) or 0):,}",
                "Sample Packages": _sample_packages_value(row.get("packages")),
            }
        )
    return pd.DataFrame(rows, columns=cols)


def format_stage2_crawl_dropoff_table(
    dropoffs: dict | None, total: int | None = None
) -> pd.DataFrame:
    """Crawl coverage summary: discovered repositories missing downstream."""
    cols = ["Coverage Check", "Repositories", "Share of Discovered"]
    labels = [
        "Discovered Repositories",
        "Missing from Task Scraping",
        "Missing from Pull-Request Scraping",
    ]
    if not dropoffs:
        return pd.DataFrame(
            [(label, "—", "—") for label in labels], columns=cols
        )
    if total is None:
        total = dropoffs.get("total_step2") or dropoffs.get("total_step2_repositories")

    def count_for(key: str):
        value = dropoffs.get(key)
        if isinstance(value, (list, tuple, set)):
            return len(value)
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    counts = [None if total is None else int(total), count_for("tasks_missing"), count_for("prs_missing")]
    rows = []
    for label, count in zip(labels, counts):
        value = "—" if count is None else f"{int(count):,}"
        share = (
            f"{100.0 * int(count) / int(total):.1f}%"
            if count is not None and total
            else "—"
        )
        rows.append((label, value, share))
    return pd.DataFrame(rows, columns=cols)


def format_stage3_issue_patch_table(stats_by_label: dict | None) -> pd.DataFrame:
    """Side-by-side issue-length and patch-breadth medians for two task sets."""
    by_label = stats_by_label or {}
    labels = list(by_label) or ["Raw Tasks", "Deduplicated Tasks"]

    def parts_for(label: str) -> tuple[dict, dict, dict]:
        value = by_label.get(label) or {}
        issue = value.get("issue") if isinstance(value.get("issue"), dict) else value
        patch = value.get("patch") if isinstance(value.get("patch"), dict) else value
        short_rates = {}
        if isinstance(issue, dict) and isinstance(issue.get("short_rates"), dict):
            short_rates = issue["short_rates"]
        elif isinstance(value.get("short_rates"), dict):
            short_rates = value["short_rates"]
        return (issue or {}, patch or {}, short_rates or {})

    row_specs = [
        ("Tasks Analysed", "count"),
        ("Problem Statement — Median Words", ("problem_statement_words", "issue")),
        ("Problem Statement — Median Characters", ("problem_statement_chars", "issue")),
        ("Hints — Median Words", ("hints_text_words", "issue")),
        ("Hints — Median Characters", ("hints_text_chars", "issue")),
        ("Short Problem Statements (< 50 Characters)", ("problem_statement", "short")),
        ("Short Hints (< 50 Characters)", ("hints_text", "short")),
        ("Files Changed — Median", ("files_changed", "patch")),
        ("Diff Hunks — Median", ("hunks", "patch")),
        ("Lines Added — Median", ("lines_added", "patch")),
        ("Lines Deleted — Median", ("lines_deleted", "patch")),
    ]
    data: dict[str, list[str]] = {}
    for label in labels:
        issue, patch, short_rates = parts_for(label)
        task_count = _count_of(issue, "problem_statement_chars")
        values: list[str] = []
        for _, spec in row_specs:
            if spec == "count":
                values.append("—" if task_count is None else f"{int(task_count):,}")
            elif isinstance(spec, tuple) and spec[1] == "short":
                if not task_count:
                    values.append("—")
                else:
                    rate = short_rates.get(spec[0])
                    values.append("—" if rate is None else f"{float(rate):.1f}%")
            elif isinstance(spec, tuple) and spec[1] == "issue":
                values.append(_format_stat_value(_median_of(issue, spec[0]), 1))
            elif isinstance(spec, tuple) and spec[1] == "patch":
                values.append(_format_stat_value(_median_of(patch, spec[0]), 1))
            else:
                values.append("—")
        data[label] = values
    out = pd.DataFrame(data, index=[label for label, _ in row_specs])
    out.index.name = "Measure"
    return out


def _format_date_value(value: object) -> str:
    if value is None or _is_missing_scalar(value):
        return "—"
    try:
        stamp = pd.Timestamp(value)
    except Exception:
        return str(value)
    if pd.isna(stamp):
        return "—"
    return stamp.strftime("%Y-%m-%d")


def format_temporal_span_table(
    span_or_df=None, earliest: object = None, latest: object = None
) -> pd.DataFrame:
    """Presentation table for the task-creation time span."""
    span: dict = {}
    if isinstance(span_or_df, pd.DataFrame):
        frame = span_or_df
        span = stage3_temporal_span(frame)
        if (earliest is None or latest is None) and span.get("date_columns"):
            stamps = []
            for column in span["date_columns"]:
                if column in frame.columns:
                    stamps.extend(_parse_datetime_series(frame[column]).dropna().tolist())
            if stamps:
                if earliest is None:
                    earliest = min(stamps)
                if latest is None:
                    latest = max(stamps)
    elif isinstance(span_or_df, dict):
        span = span_or_df
    days = span.get("span_days")
    if days is None and earliest is not None and latest is not None:
        try:
            days = int((pd.Timestamp(latest) - pd.Timestamp(earliest)).days)
        except Exception:
            days = None
    rows = [
        ("Earliest Task Creation", _format_date_value(earliest)),
        ("Latest Task Creation", _format_date_value(latest)),
        ("Time Span", "—" if days is None else f"{int(days):,} days"),
        (
            "Time Span (Approx. Years)",
            "—" if days is None else f"{int(days) / 365.25:.1f} years",
        ),
    ]
    return pd.DataFrame(rows, columns=["Measure", "Value"])


# ---------------------------------------------------------------------------
# Stage 4: AST function pools & pair mining; Stage 5: score/rank filtering,
# leakage audits, and split feasibility.
# ---------------------------------------------------------------------------

_STAGE5_RANK_CUTOFF = 10  # positives with rank <= 10 (0-based) are retained
_STAGE5_BAND_MIN_RANK = 3  # hard-negative rank band, inclusive
_STAGE5_BAND_MAX_RANK = 25

_DIST_STAT_KEYS = (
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


def _weighted_quantile_at(sorted_values, cum_counts, total, pos) -> float:
    """Linear-interpolation order statistic at float position ``pos``.

    Mirrors ``numpy.percentile`` (linear method) over the expanded sample
    represented by ``(sorted_values, cum_counts)`` without expanding it.
    """
    lo_pos = int(np.floor(pos))
    hi_pos = int(np.ceil(pos))
    i_lo = int(np.searchsorted(cum_counts, lo_pos, side="right"))
    i_hi = min(int(np.searchsorted(cum_counts, hi_pos, side="right")), len(sorted_values) - 1)
    i_lo = min(i_lo, len(sorted_values) - 1)
    frac = float(pos - lo_pos)
    return float(sorted_values[i_lo] + frac * (sorted_values[i_hi] - sorted_values[i_lo]))


def _weighted_prefix_sum(sorted_values, cum_counts, k: int) -> float:
    """Sum of the ``k`` smallest order statistics of the histogrammed sample."""
    if k <= 0:
        return 0.0
    prev = np.concatenate(([0], cum_counts[:-1]))
    contrib = np.maximum(0, np.minimum(cum_counts, k) - prev)
    return float((np.asarray(sorted_values) * contrib).sum())


def summarize_counter(counts, name: str = "") -> dict:
    """Exact distribution summary from an integer ``value -> multiplicity`` map.

    Produces keys identical to :func:`summarize_distribution` (with
    ``missing_n`` fixed at 0, because nulls are skipped when the histogram is
    accumulated) without ever materializing the expanded sample, so
    multi-billion-element streams stay summarizeable in constant memory.
    """
    stats: dict = {"name": name, "n": 0, "missing_n": 0}
    stats.update({key: None for key in _DIST_STAT_KEYS})
    if not counts:
        return stats
    pairs = sorted((int(v), int(c)) for v, c in counts.items() if c)
    if not pairs:
        return stats
    values = np.array([v for v, _ in pairs], dtype=float)
    mult = np.array([c for _, c in pairs], dtype=np.int64)
    n = int(mult.sum())
    cum = np.cumsum(mult)
    stats["n"] = n
    total_sum = float((values * mult).sum())
    mean = total_sum / n
    sq_sum = float((values * values * mult).sum())
    var_pop = max(sq_sum / n - mean * mean, 0.0)
    sd = float(np.sqrt(var_pop * n / (n - 1))) if n > 1 else 0.0
    median = _weighted_quantile_at(values, cum, n, 0.5 * (n - 1))
    p25 = _weighted_quantile_at(values, cum, n, 0.25 * (n - 1))
    p75 = _weighted_quantile_at(values, cum, n, 0.75 * (n - 1))
    p10 = _weighted_quantile_at(values, cum, n, 0.10 * (n - 1))
    p90 = _weighted_quantile_at(values, cum, n, 0.90 * (n - 1))
    p99 = _weighted_quantile_at(values, cum, n, 0.99 * (n - 1))
    devs = np.abs(values - median)
    order = np.argsort(devs, kind="stable")
    mad = _weighted_quantile_at(
        devs[order], np.cumsum(mult[order]), n, 0.5 * (n - 1)
    )
    trim_k = int(n * 0.05)
    if trim_k > 0 and n - 2 * trim_k > 0:
        low_sum = _weighted_prefix_sum(values, cum, trim_k)
        high_sum = total_sum - _weighted_prefix_sum(values, cum, n - trim_k)
        trimmed_mean = (total_sum - low_sum - high_sum) / (n - 2 * trim_k)
    else:
        trimmed_mean = mean
    log_values = np.log1p(np.clip(values, 0.0, None))
    log1p_median = _weighted_quantile_at(log_values, cum, n, 0.5 * (n - 1))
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


def _as_list_like(value: object) -> list | None:
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return None


def _hard_negative_band_stats(
    band_ranks, band_scores, band_counts, score_gaps
) -> dict:
    """Assemble hard-negative band statistics from per-pair accumulators."""
    return {
        "pairs_with_band": int(sum(1 for c in band_counts if c > 0)),
        "band_negatives_per_pair": summarize_distribution(
            band_counts, name="band_negatives_per_pair"
        ),
        "band_negative_ranks": summarize_distribution(
            band_ranks, name="band_negative_ranks"
        ),
        "band_negative_scores": summarize_distribution(
            band_scores, name="band_negative_scores"
        ),
        "score_gap_vs_hardest": summarize_distribution(
            score_gaps, name="score_gap_vs_hardest"
        ),
    }


def _iter_score_rank_band_rows(frame: pd.DataFrame):
    """Yield per-row ``(neg_ranks, neg_scores, pos_score)`` for band stats.

    Tolerates the real mined/filtered column names and the plan's aliases;
    rows without a rank list are skipped entirely.
    """
    rank_col = next(
        (c for c in ("negative_code_rank", "negative_ranks") if c in frame.columns),
        None,
    )
    score_col = next(
        (c for c in ("negative_code_scores", "negative_scores") if c in frame.columns),
        None,
    )
    if rank_col is None or not len(frame):
        return
    pos_scores = (
        frame["positive_code_score"].tolist()
        if "positive_code_score" in frame.columns
        else [None] * len(frame)
    )
    neg_scores = frame[score_col].tolist() if score_col is not None else [None] * len(frame)
    for neg_ranks, row_scores, pos_score in zip(
        frame[rank_col].tolist(), neg_scores, pos_scores
    ):
        yield neg_ranks, row_scores, pos_score


def _collect_band_values(rows_iter) -> tuple[list, list, list, list]:
    """Fold ``(neg_ranks, neg_scores, pos_score)`` rows into band accumulators."""
    band_ranks: list = []
    band_scores: list = []
    band_counts: list = []
    score_gaps: list = []
    for neg_ranks, neg_scores, pos_score in rows_iter:
        ranks_list = _as_list_like(neg_ranks)
        if ranks_list is None:
            continue
        scores_list = _as_list_like(neg_scores) or []
        picked = []
        for j, rank in enumerate(ranks_list):
            if rank is None or not (
                _STAGE5_BAND_MIN_RANK <= rank <= _STAGE5_BAND_MAX_RANK
            ):
                continue
            score = scores_list[j] if j < len(scores_list) else None
            if score is None:
                continue
            picked.append((rank, score))
        band_counts.append(len(picked))
        for rank, score in picked:
            band_ranks.append(rank)
            band_scores.append(score)
        if picked and pos_score is not None:
            try:
                score_gaps.append(float(pos_score) - max(s for _, s in picked))
            except (TypeError, ValueError):
                pass
    return band_ranks, band_scores, band_counts, score_gaps


def function_pool_stats(
    pairs_df: pd.DataFrame, funnel_df: pd.DataFrame | None = None
) -> dict:
    """Stage 4 statistics over mined function pairs (pure, missing-safe).

    ``modified_functions_per_instance`` counts distinct ``positive_id`` targets
    per ``(repo, instance_id)`` (falling back to ``instance_id`` alone when the
    repository column is absent); ``pool_size`` is the per-pair
    ``negative_ids`` length; ``code_lengths`` holds character-length
    distributions of non-null target and negative code. ``zero_task_repos_pct``
    and ``zero_pair_repos_pct`` are funnel drop-offs and are ``None`` unless a
    funnel frame is supplied.
    """
    frame = pd.DataFrame(pairs_df) if pairs_df is not None else pd.DataFrame()
    per_instance: list[int] = []
    if len(frame) and "positive_id" in frame.columns:
        group_cols = [c for c in ("repo", "instance_id") if c in frame.columns]
        if group_cols:
            grouped = frame.groupby(group_cols, dropna=False)["positive_id"]
            per_instance = [int(v) for v in grouped.nunique()]
    pool_sizes: list[int] = []
    if "negative_ids" in frame.columns:
        pool_sizes = [
            len(neg) if isinstance(neg, (list, tuple, np.ndarray)) else 0
            for neg in frame["negative_ids"]
        ]
    pos_lens: list[int] = []
    if "positive_code" in frame.columns:
        pos_lens = [
            len(_clean_text(v))
            for v in frame["positive_code"]
            if not _is_missing_scalar(v)
        ]
    neg_lens: list[int] = []
    if "negative_codes" in frame.columns:
        for value in frame["negative_codes"]:
            codes = _as_list_like(value)
            if codes is None:
                continue
            neg_lens.extend(
                len(_clean_text(code))
                for code in codes
                if not _is_missing_scalar(code)
            )
    zero_task_repos_pct = None
    zero_pair_repos_pct = None
    if funnel_df is not None:
        funnel = pd.DataFrame(funnel_df)
        if len(funnel):
            if "step5_distinct_instances" in funnel.columns:
                instances = pd.to_numeric(
                    funnel["step5_distinct_instances"], errors="coerce"
                ).fillna(0)
                zero_task_repos_pct = float(100.0 * (instances == 0).mean())
            if "step6_pairs" in funnel.columns:
                pairs = pd.to_numeric(funnel["step6_pairs"], errors="coerce").fillna(0)
                zero_pair_repos_pct = float(100.0 * (pairs == 0).mean())
    return {
        "modified_functions_per_instance": summarize_distribution(
            per_instance, name="modified_functions_per_instance"
        ),
        "pool_size": summarize_distribution(pool_sizes, name="pool_size"),
        "code_lengths": {
            "positive": summarize_distribution(pos_lens, name="positive_code_chars"),
            "negative": summarize_distribution(neg_lens, name="negative_code_chars"),
        },
        "zero_task_repos_pct": zero_task_repos_pct,
        "zero_pair_repos_pct": zero_pair_repos_pct,
    }


def stage5_score_rank_stats(pairs_df: pd.DataFrame) -> dict:
    """Stage 5 score/rank distributions, cutoff retention, and band stats.

    Missing-safe: absent score/rank columns yield empty distributions and
    ``None`` percentages; the hard-negative band is ``None`` unless at least
    one negative falls inside ranks 3-25 (inclusive).
    """
    frame = pd.DataFrame(pairs_df) if pairs_df is not None else pd.DataFrame()
    score_stats = (
        summarize_distribution(frame["positive_code_score"], name="positive_code_score")
        if "positive_code_score" in frame.columns
        else summarize_distribution([], name="positive_code_score")
    )
    rank_stats = (
        summarize_distribution(frame["positive_code_rank"], name="positive_code_rank")
        if "positive_code_rank" in frame.columns
        else summarize_distribution([], name="positive_code_rank")
    )
    rank_le10_pct = None
    rank_gt10_pct = None
    if "positive_code_rank" in frame.columns and len(frame):
        ranks = pd.to_numeric(frame["positive_code_rank"], errors="coerce").dropna()
        if len(ranks):
            rank_le10_pct = float(100.0 * (ranks <= _STAGE5_RANK_CUTOFF).mean())
            rank_gt10_pct = float(100.0 * (ranks > _STAGE5_RANK_CUTOFF).mean())
    band_ranks, band_scores, band_counts, score_gaps = _collect_band_values(
        _iter_score_rank_band_rows(frame)
    )
    hard_negative_band = (
        _hard_negative_band_stats(band_ranks, band_scores, band_counts, score_gaps)
        if band_ranks
        else None
    )
    return {
        "positive_code_score": score_stats,
        "positive_code_rank": rank_stats,
        "rank_le10_pct": rank_le10_pct,
        "rank_gt10_pct": rank_gt10_pct,
        "hard_negative_band": hard_negative_band,
    }


def audit_positive_contamination(pairs_df: pd.DataFrame) -> dict:
    """Count training pairs whose positive leaks into its own negatives.

    A pair is contaminated when ``positive_id`` appears in ``negative_ids`` or
    ``positive_code`` equals any decoded negative code. ``score_separation``
    holds per-pair positive-vs-negative score-gap distributions when both
    score columns exist, else ``None``.
    """
    frame = pd.DataFrame(pairs_df) if pairs_df is not None else pd.DataFrame()
    total = int(len(frame))
    has_ids = "positive_id" in frame.columns and "negative_ids" in frame.columns
    has_codes = "positive_code" in frame.columns and "negative_codes" in frame.columns
    contaminated = 0
    if total and (has_ids or has_codes):
        id_iter = (
            frame["positive_id"].tolist() if has_ids else [None] * total
        )
        neg_id_iter = (
            frame["negative_ids"].tolist() if has_ids else [None] * total
        )
        code_iter = frame["positive_code"].tolist() if has_codes else [None] * total
        neg_code_iter = (
            frame["negative_codes"].tolist() if has_codes else [None] * total
        )
        for pos_id, neg_ids, pos_code, neg_codes in zip(
            id_iter, neg_id_iter, code_iter, neg_code_iter
        ):
            hit = False
            neg_id_list = _as_list_like(neg_ids)
            if not hit and neg_id_list is not None and not _is_missing_scalar(pos_id):
                hit = pos_id in neg_id_list
            neg_code_list = _as_list_like(neg_codes)
            if not hit and neg_code_list is not None and not _is_missing_scalar(pos_code):
                hit = any(
                    pos_code == code
                    for code in neg_code_list
                    if not _is_missing_scalar(code)
                )
            contaminated += int(hit)
    contamination_pct = (100.0 * contaminated / total) if total else 0.0
    score_separation = None
    if (
        "positive_code_score" in frame.columns
        and len(frame)
        and (
            "negative_code_scores" in frame.columns
            or "negative_scores" in frame.columns
        )
    ):
        neg_score_col = (
            "negative_code_scores"
            if "negative_code_scores" in frame.columns
            else "negative_scores"
        )
        vs_strongest: list = []
        vs_weakest: list = []
        for pos_score, neg_scores in zip(
            frame["positive_code_score"].tolist(), frame[neg_score_col].tolist()
        ):
            scores = [
                float(s)
                for s in (_as_list_like(neg_scores) or [])
                if s is not None and np.isfinite(s)
            ]
            if not scores or pos_score is None or not np.isfinite(pos_score):
                continue
            vs_strongest.append(float(pos_score) - max(scores))
            vs_weakest.append(float(pos_score) - min(scores))
        if vs_strongest:
            score_separation = {
                "positive_minus_strongest": summarize_distribution(
                    vs_strongest, name="positive_minus_strongest"
                ),
                "positive_minus_weakest": summarize_distribution(
                    vs_weakest, name="positive_minus_weakest"
                ),
            }
    return {
        "pairs_audited": total,
        "contaminated_pairs": int(contaminated),
        "contamination_pct": float(contamination_pct),
        "score_separation": score_separation,
    }


def audit_near_duplicates(pairs_df: pd.DataFrame) -> dict:
    """Duplicate queries and target codes, scoped within the same repository.

    Exact duplicates compare raw text; hash duplicates compare the SHA-1 of
    whitespace-collapsed text. Both count ``rows - distinct`` per repository,
    summed across repositories; missing values never count as duplicates.
    """
    frame = pd.DataFrame(pairs_df) if pairs_df is not None else pd.DataFrame()
    result: dict[str, int] = {}
    for prefix, column in (("query", "query"), ("positive_code", "positive_code")):
        exact_dups = 0
        hash_dups = 0
        if column in frame.columns and len(frame):
            mask = frame[column].notna()
            sub_columns = [column] + (["repo"] if "repo" in frame.columns else [])
            sub = frame.loc[mask, sub_columns]
            groups = (
                sub["repo"]
                if "repo" in sub.columns
                else pd.Series([""] * len(sub), index=sub.index)
            )
            texts = sub[column].map(_clean_text)
            exact_frame = pd.DataFrame({"g": groups, "t": texts})
            exact_dups = int(len(exact_frame) - len(exact_frame.drop_duplicates()))
            normalized = texts.map(lambda text: hashlib.sha1(
                " ".join(text.split()).encode("utf-8")
            ).hexdigest())
            hash_frame = pd.DataFrame({"g": groups, "t": normalized})
            hash_dups = int(len(hash_frame) - len(hash_frame.drop_duplicates()))
        result[f"{prefix}_exact_dups"] = exact_dups
        result[f"{prefix}_hash_dups"] = hash_dups
    return result


def audit_split_feasibility(funnel_df: pd.DataFrame) -> dict:
    """Check whether a repository-separated train/eval split is feasible.

    ``tier_balance`` counts repositories per ``repo_tier``;
    ``overlap_violations`` counts repositories spanning multiple tiers plus
    instances spanning multiple repositories (0 for a clean split);
    ``large_repo_dominance`` is the share of Step 7 instances (or pairs,
    falling back through ``step7_distinct_instances`` / ``step7_instances`` /
    ``step7_pairs``) held by large and heavy repositories.
    """
    frame = pd.DataFrame(funnel_df) if funnel_df is not None else pd.DataFrame()
    tier_balance: dict[str, int] = {}
    if "repo_tier" in frame.columns and len(frame):
        tier_balance = {
            str(tier): int(count)
            for tier, count in frame["repo_tier"].value_counts(dropna=False).items()
        }
    weight_col = next(
        (
            c
            for c in ("step7_distinct_instances", "step7_instances", "step7_pairs")
            if c in frame.columns
        ),
        None,
    )
    large_repo_dominance = None
    if weight_col is not None and "repo_tier" in frame.columns and len(frame):
        weights = pd.to_numeric(frame[weight_col], errors="coerce").fillna(0)
        total = float(weights.sum())
        if total > 0:
            tiers = frame["repo_tier"].astype("object")
            big = float(weights[(tiers == "large") | (tiers == "heavy")].sum())
            large_repo_dominance = float(100.0 * big / total)
    repos_multi_tier = 0
    if "repo_stem" in frame.columns and "repo_tier" in frame.columns and len(frame):
        repos_multi_tier = int(
            (frame.groupby("repo_stem")["repo_tier"].nunique(dropna=False) > 1).sum()
        )
    instances_multi_repo = 0
    if "instance_id" in frame.columns and len(frame):
        repo_col = next(
            (c for c in ("repo_stem", "repo") if c in frame.columns), None
        )
        if repo_col is not None:
            instances_multi_repo = int(
                (frame.groupby("instance_id")[repo_col].nunique(dropna=False) > 1).sum()
            )
    return {
        "tier_balance": tier_balance,
        "overlap_violations": int(repos_multi_tier + instances_multi_repo),
        "overlap_repos_multi_tier": int(repos_multi_tier),
        "overlap_instances_multi_repo": int(instances_multi_repo),
        "large_repo_dominance": large_repo_dominance,
    }


def _pct_or_dash(value: object) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}%"


def _count_or_dash(value: object) -> str:
    if value is None:
        return "—"
    return f"{int(value):,}"


def format_stage4_pool_table(pool_stats: dict | None) -> pd.DataFrame:
    """Presentation table for Stage 4 function-pool statistics."""
    stats = pool_stats or {}
    per_instance = stats.get("modified_functions_per_instance")
    pool = stats.get("pool_size")
    code_lengths = stats.get("code_lengths") or {}
    pos_len = code_lengths.get("positive")
    neg_len = code_lengths.get("negative")
    rows = [
        ("Repositories Mined", _count_or_dash(stats.get("repos_scanned"))),
        ("Training Pairs Scanned", _count_or_dash(stats.get("pairs_scanned"))),
        (
            "Modified Functions per Instance — Median",
            _format_stat_value((per_instance or {}).get("median")),
        ),
        (
            "Modified Functions per Instance — Mean",
            _format_stat_value((per_instance or {}).get("mean")),
        ),
        (
            "Modified Functions per Instance — 90th Percentile",
            _format_stat_value((per_instance or {}).get("p90")),
        ),
        (
            "Negative Pool Size — Median",
            _format_stat_value((pool or {}).get("median"), 0),
        ),
        (
            "Negative Pool Size — Mean",
            _format_stat_value((pool or {}).get("mean"), 0),
        ),
        (
            "Negative Pool Size — 90th Percentile",
            _format_stat_value((pool or {}).get("p90"), 0),
        ),
        (
            "Negative Pool Size — 99th Percentile",
            _format_stat_value((pool or {}).get("p99"), 0),
        ),
        (
            "Target Function Code Length — Median (Characters)",
            _format_stat_value((pos_len or {}).get("median"), 0),
        ),
        (
            "Target Function Code Length — 90th Percentile (Characters)",
            _format_stat_value((pos_len or {}).get("p90"), 0),
        ),
        (
            "Negative Code Length — Median (Characters)",
            _format_stat_value((neg_len or {}).get("median"), 0),
        ),
        (
            "Negative Code Length — 90th Percentile (Characters)",
            _format_stat_value((neg_len or {}).get("p90"), 0),
        ),
        (
            "Repositories with No Mined Tasks",
            _pct_or_dash(stats.get("zero_task_repos_pct")),
        ),
        (
            "Repositories with No Expanded Pairs",
            _pct_or_dash(stats.get("zero_pair_repos_pct")),
        ),
    ]
    return pd.DataFrame(rows, columns=["Measure", "Value"])


_STAGE_PRESENTATION_LABELS: dict[str, str] = {
    "step5": "Mined Pairs",
    "step6": "Expanded Pairs",
    "step7": "Filtered Pairs",
}


def _stage_dict(audits: dict | None, stage: str) -> dict:
    audits = audits or {}
    stage_payload = audits.get(stage)
    return stage_payload if isinstance(stage_payload, dict) else {}


def format_stage5_cutoff_table(audits: dict | None) -> pd.DataFrame:
    """Score/rank cutoff retention by pipeline stage (mined/expanded/filtered)."""
    columns = ["Measure"] + [
        _STAGE_PRESENTATION_LABELS[stage] for stage in _STAGE_PRESENTATION_LABELS
    ]
    per_stage = {}
    for stage in _STAGE_PRESENTATION_LABELS:
        score_rank = _stage_dict(audits, stage).get("score_rank") or {}
        band = score_rank.get("hard_negative_band") or {}
        per_stage[stage] = {
            "n": _count_or_dash((score_rank.get("positive_code_score") or {}).get("n")),
            "score_median": _format_stat_value(
                (score_rank.get("positive_code_score") or {}).get("median")
            ),
            "rank_median": _format_stat_value(
                (score_rank.get("positive_code_rank") or {}).get("median"), 0
            ),
            "le10": _pct_or_dash(score_rank.get("rank_le10_pct")),
            "gt10": _pct_or_dash(score_rank.get("rank_gt10_pct")),
            "band_pairs": _count_or_dash(band.get("pairs_with_band")),
            "band_per_pair": _format_stat_value(
                (band.get("band_negatives_per_pair") or {}).get("median"), 0
            ),
            "band_gap": _format_stat_value(
                (band.get("score_gap_vs_hardest") or {}).get("median")
            ),
        }
    rows = [
        ("Pairs Scored", "n"),
        ("Median Relevance Score", "score_median"),
        ("Median Target Rank", "rank_median"),
        ("Targets Within Cutoff (Rank 0-10)", "le10"),
        ("Targets Beyond Cutoff (Rank > 10)", "gt10"),
        ("Pairs with Hard Negatives (Ranks 3-25)", "band_pairs"),
        ("Hard Negatives per Pair — Median", "band_per_pair"),
        ("Positive-minus-Hard-Negative Gap — Median", "band_gap"),
    ]
    data = {
        _STAGE_PRESENTATION_LABELS[stage]: [per_stage[stage][key] for _, key in rows]
        for stage in _STAGE_PRESENTATION_LABELS
    }
    out = pd.DataFrame(data, index=[label for label, _ in rows])
    out.index.name = "Measure"
    return out.reset_index()[columns]


def format_leakage_audit_table(audits: dict | None) -> pd.DataFrame:
    """Positive-leakage and near-duplicate audit by pipeline stage."""
    columns = ["Leakage Check"] + [
        _STAGE_PRESENTATION_LABELS[stage] for stage in _STAGE_PRESENTATION_LABELS
    ]
    per_stage = {}
    for stage in _STAGE_PRESENTATION_LABELS:
        payload = _stage_dict(audits, stage)
        contamination = payload.get("contamination") or {}
        near_dups = payload.get("near_duplicates") or {}
        separation = (contamination.get("score_separation") or {}).get(
            "positive_minus_strongest"
        )
        per_stage[stage] = {
            "audited": _count_or_dash(contamination.get("pairs_audited")),
            "contaminated": _count_or_dash(contamination.get("contaminated_pairs")),
            "rate": _pct_or_dash(contamination.get("contamination_pct")),
            "query_exact": _count_or_dash(near_dups.get("query_exact_dups")),
            "query_hash": _count_or_dash(near_dups.get("query_hash_dups")),
            "code_exact": _count_or_dash(near_dups.get("positive_code_exact_dups")),
            "code_hash": _count_or_dash(near_dups.get("positive_code_hash_dups")),
            "gap": _format_stat_value((separation or {}).get("median")),
        }
    rows = [
        ("Pairs Audited", "audited"),
        ("Positive Found Among Its Negatives", "contaminated"),
        ("Contamination Rate", "rate"),
        ("Duplicate Queries (Exact)", "query_exact"),
        ("Duplicate Queries (Whitespace-Insensitive)", "query_hash"),
        ("Duplicate Target Code (Exact)", "code_exact"),
        ("Duplicate Target Code (Whitespace-Insensitive)", "code_hash"),
        ("Positive-minus-Strongest-Negative Gap — Median", "gap"),
    ]
    data = {
        _STAGE_PRESENTATION_LABELS[stage]: [per_stage[stage][key] for _, key in rows]
        for stage in _STAGE_PRESENTATION_LABELS
    }
    out = pd.DataFrame(data, index=[label for label, _ in rows])
    out.index.name = "Leakage Check"
    return out.reset_index()[columns]


def format_split_feasibility_table(split_or_audits: dict | None) -> pd.DataFrame:
    """Presentation table for the repository-separated split feasibility audit."""
    payload = split_or_audits or {}
    split = payload.get("split_feasibility")
    if not isinstance(split, dict):
        split = payload if isinstance(payload, dict) else {}
    tier_balance = split.get("tier_balance") or {}
    rows: list[tuple[str, str]] = []
    for tier_key, tier_label in _PRESENTATION_TIER_LABELS.items():
        count = tier_balance.get(tier_key)
        rows.append(
            (
                f"Repositories — {tier_label} Pairs",
                "—" if not tier_balance else _count_or_dash(count),
            )
        )
    rows += [
        (
            "Filtered Instances in Large + Heavy Repositories",
            _pct_or_dash(split.get("large_repo_dominance")),
        ),
        (
            "Instances Spanning Multiple Repositories",
            _count_or_dash(split.get("overlap_instances_multi_repo", 0)),
        ),
        (
            "Repositories Spanning Multiple Tiers",
            _count_or_dash(split.get("overlap_repos_multi_tier", 0)),
        ),
        (
            "Split Overlap Verdict",
            "Clean — no overlap violations"
            if not split.get("overlap_violations")
            else f"{int(split.get('overlap_violations')):,} violations to resolve",
        ),
    ]
    return pd.DataFrame(rows, columns=["Split Check", "Value"])


# ---------------------------------------------------------------------------
# Engineering recommendations (plain-English synthesis across all stages)
# ---------------------------------------------------------------------------

_STAGE_RECOMMENDATION_ORDER: list[tuple[str, str]] = [
    ("stage1", "1. Corpus Funnel"),
    ("stage2", "2. Sourcing & Links"),
    ("stage3", "3. Tasks & Patches"),
    ("stage4", "4. Function Pools"),
    ("stage5", "5. Cutoffs & Splits"),
]

_STAGE_PAYLOAD_WRAPPER_KEYS = frozenset(
    {
        "summary",
        "stage2",
        "stage3",
        "stage4",
        "stage5",
        "task_table",
        "pool_stats",
        "audits",
        "audit",
    }
)


def _recommendation_payload(value):
    """Unwrap single-key stage wrappers (e.g. ``{"summary": {...}}``) to data."""
    if isinstance(value, pd.DataFrame):
        return value
    if not isinstance(value, dict) or not value:
        return {}
    if len(value) == 1 and next(iter(value)) in _STAGE_PAYLOAD_WRAPPER_KEYS:
        return _recommendation_payload(next(iter(value.values())))
    return value


def _rec_count(value) -> str | None:
    """Comma-formatted integer for a metric, or None when missing/invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return f"{int(round(number)):,}"


def _rec_pct(value, already_pct: bool = False) -> str | None:
    """Percentage string for a metric; fractions below 1 are scaled by 100."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    if not already_pct and 0.0 < number <= 1.0 + 1e-12:
        number *= 100.0
    return f"{number:.1f}%"


def _rec_median(stats: object, key: str = "median"):
    if isinstance(stats, dict):
        sub = stats.get(key)
        if isinstance(sub, dict):
            return sub.get("median")
    return None


def _rec_stage3_stats(payload):
    """Normalize a Stage 3 payload (frame or summary dict) to issue/patch stats."""
    if isinstance(payload, pd.DataFrame):
        frame = payload
        if "stage" in frame.columns and (frame["stage"] == "deduplicated").any():
            frame = frame.loc[frame["stage"] == "deduplicated"]
        return summarize_task_metric_frame(frame)
    if isinstance(payload, dict):
        inner = payload.get("task_table")
        if isinstance(inner, pd.DataFrame):
            return _rec_stage3_stats(inner)
        if isinstance(payload.get("issue"), dict):
            return payload
    return {}


def _recommendation_stage1(payload) -> tuple[str, str]:
    summary = payload if isinstance(payload, dict) else {}
    step5 = summary.get("step5") or {}
    step7 = summary.get("step7") or {}
    attrition = summary.get("attrition") or {}
    mined = _rec_count(step5.get("total_pairs"))
    filtered = _rec_count(step7.get("total_pairs"))
    pair_retention = _rec_pct(
        attrition.get("pair_retention_pct_step6_to_step7"), already_pct=True
    )
    instance_retention = _rec_pct(
        attrition.get("instance_retention_pct_step6_to_step7"), already_pct=True
    )

    signal_parts: list[str] = []
    if mined and filtered:
        signal_parts.append(f"{mined} mined pairs shrink to {filtered} filtered examples")
    elif filtered:
        signal_parts.append(f"{filtered} examples survive quality filtering")
    if pair_retention is not None:
        signal_parts.append(f"{pair_retention} of expanded pairs survive quality filtering")
    if instance_retention is not None:
        signal_parts.append(f"{instance_retention} of task instances are retained")
    signal = "; ".join(signal_parts) if signal_parts else "funnel metrics pending"

    rec_parts: list[str] = []
    if filtered:
        rec_parts.append(
            f"size training and evaluation budgets around the {filtered} examples "
            "that survive quality filtering"
        )
    if pair_retention is not None:
        rec_parts.append(
            f"treat the {pair_retention} pass rate as the real dataset boundary "
            "rather than the mined volume"
        )
    if instance_retention is not None:
        rec_parts.append(
            f"keep the broader issue coverage in mind since {instance_retention} "
            "of task instances survive even as pairs are pruned"
        )
    if not rec_parts:
        rec_parts.append(
            "treat quality filtering as the true dataset boundary when planning "
            "compute and annotation"
        )
    recommendation = "Corpus funnel: " + ", and ".join(rec_parts) + "."
    return signal, recommendation


def _recommendation_stage2(payload) -> tuple[str, str]:
    payload = payload if isinstance(payload, dict) else {}
    audit = payload.get("audit")
    audit = audit if isinstance(audit, dict) else payload
    total = _rec_count(audit.get("total_packages"))
    retention = _rec_pct(audit.get("retention_rate"))
    distinct = _rec_count(audit.get("unique_owner_repos"))
    collisions = payload.get("collisions")
    shared = None
    if (
        isinstance(collisions, pd.DataFrame)
        and not collisions.empty
        and "package_count" in collisions.columns
    ):
        counts = pd.to_numeric(collisions["package_count"], errors="coerce").dropna()
        shared = _rec_count(int((counts > 1).sum()))

    signal_parts: list[str] = []
    if retention is not None:
        scope = f" of {total} packages" if total else ""
        signal_parts.append(f"{retention}{scope} resolve to a GitHub repository")
    if distinct is not None:
        signal_parts.append(f"{distinct} distinct repositories are covered")
    if shared is not None:
        signal_parts.append(f"{shared} repositories are claimed by more than one package")
    signal = "; ".join(signal_parts) if signal_parts else "link-audit metrics pending"

    rec_parts: list[str] = []
    if shared is not None and shared != "0":
        rec_parts.append(
            f"deduplicate the {shared} multi-package repositories before scraping "
            "so one codebase is not ingested repeatedly"
        )
    if retention is not None:
        rec_parts.append(
            f"trust repository-link resolution at the {retention} rate when "
            "sourcing additional packages"
        )
    if not rec_parts:
        rec_parts.append(
            "deduplicate packages that share one repository before scraping and "
            "verify link resolution before each sourcing run"
        )
    recommendation = "Sourcing: " + ", and ".join(rec_parts) + "."
    return signal, recommendation


def _recommendation_stage3(payload) -> tuple[str, str]:
    stats = _rec_stage3_stats(payload)
    issue = stats.get("issue") or {}
    patch = stats.get("patch") or {}
    words_median = _rec_median(issue, "problem_statement_words")
    hints_median = _rec_median(issue, "hints_text_words")
    files_median = _rec_median(patch, "files_changed")
    added_median = _rec_median(patch, "lines_added")
    deleted_median = _rec_median(patch, "lines_deleted")
    short_hints = (issue.get("short_rates") or {}).get("hints_text")

    signal_parts: list[str] = []
    if words_median is not None:
        text = f"median problem statement runs {_rec_count(words_median)} words"
        if hints_median is not None:
            text += f" against {_rec_count(hints_median)} hint words"
        signal_parts.append(text)
    if short_hints is not None:
        pct = _rec_pct(short_hints, already_pct=True)
        if pct is not None:
            signal_parts.append(f"{pct} of tasks carry hints shorter than 50 characters")
    if files_median is not None:
        text = f"a typical fix touches {_rec_count(files_median)} files"
        if added_median is not None and deleted_median is not None:
            text += (
                f" ({_rec_count(added_median)} lines added, "
                f"{_rec_count(deleted_median)} deleted)"
            )
        signal_parts.append(text)
    signal = "; ".join(signal_parts) if signal_parts else "task metrics pending"

    rec_parts: list[str] = []
    if short_hints is not None and float(short_hints) >= 40.0:
        rec_parts.append(
            "build retrieval prompts from the full problem statement rather than "
            "hints, which are missing or thin for most tasks"
        )
    elif words_median is not None:
        rec_parts.append(
            "keep full problem statements in the prompt since they carry the "
            "substantive retrieval signal"
        )
    if files_median is not None:
        rec_parts.append(
            f"size model context for focused patches of a few files "
            f"(median {_rec_count(files_median)} files changed)"
        )
    if not rec_parts:
        rec_parts.append(
            "write prompts from issue text alone and budget context for small, "
            "focused patches"
        )
    recommendation = "Task assembly: " + ", and ".join(rec_parts) + "."
    return signal, recommendation


def _recommendation_stage4(payload) -> tuple[str, str]:
    stats = payload if isinstance(payload, dict) else {}
    per_instance = stats.get("modified_functions_per_instance") or {}
    pool = stats.get("pool_size") or {}
    lengths = stats.get("code_lengths") or {}
    pos = lengths.get("positive") or {}
    neg = lengths.get("negative") or {}
    funcs_median = per_instance.get("median")
    funcs_p90 = per_instance.get("p90")
    pool_median = pool.get("median")
    pool_p99 = pool.get("p99")
    pos_median = pos.get("median")
    neg_median = neg.get("median")
    zero_pct = stats.get("zero_pair_repos_pct")

    signal_parts: list[str] = []
    if funcs_median is not None:
        text = f"a typical fix modifies {_rec_count(funcs_median)} functions"
        if funcs_p90 is not None:
            text += f" (90th percentile {_rec_count(funcs_p90)})"
        signal_parts.append(text)
    if pool_median is not None:
        text = f"negative pools hold {_rec_count(pool_median)} functions at the median"
        if pool_p99 is not None:
            text += f" ({_rec_count(pool_p99)} at the 99th percentile)"
        signal_parts.append(text)
    if pos_median is not None and neg_median:
        ratio = float(pos_median) / float(neg_median)
        if np.isfinite(ratio) and ratio > 0:
            signal_parts.append(
                f"target code runs about {ratio:.1f}x the decoy length in characters"
            )
    pct = _rec_pct(zero_pct, already_pct=True)
    if pct is not None:
        signal_parts.append(f"{pct} of repositories mine no pairs at all")
    signal = "; ".join(signal_parts) if signal_parts else "pool metrics pending"

    rec_parts: list[str] = []
    if funcs_median is not None and float(funcs_median) >= 2.0:
        rec_parts.append(
            "group training examples by task instance, since one issue commonly "
            f"modifies several functions (median {_rec_count(funcs_median)})"
        )
    if pool_median is not None:
        rec_parts.append(
            "sample hard negatives from pools that reach into the thousands so "
            "the retriever learns against real confusers"
        )
    if pos_median is not None and neg_median:
        rec_parts.append(
            "keep whole-function targets and decoys since positives carry the "
            "substantive implementations"
        )
    if not rec_parts:
        rec_parts.append(
            "group examples by task instance and mine hard negatives from the "
            "full function pool"
        )
    recommendation = "Pair mining: " + ", and ".join(rec_parts) + "."
    return signal, recommendation


def _recommendation_stage5(payload) -> tuple[str, str]:
    audits = payload if isinstance(payload, dict) else {}
    pre = (audits.get("step6") or {}).get("score_rank") or {}
    post = (audits.get("step7") or {}).get("score_rank") or {}
    pre_pct = pre.get("rank_le10_pct")
    post_pct = post.get("rank_le10_pct")
    pre_score = (pre.get("positive_code_score") or {}).get("median")
    post_score = (post.get("positive_code_score") or {}).get("median")
    contaminated_values = []
    for stage in ("step5", "step6", "step7"):
        contamination = (audits.get(stage) or {}).get("contamination") or {}
        value = contamination.get("contaminated_pairs")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            contaminated_values.append(float(value))
    if not contaminated_values and isinstance(audits.get("contaminated_pairs"), (int, float)):
        contaminated_values.append(float(audits["contaminated_pairs"]))
    split = audits.get("split_feasibility") or {}
    dominance = split.get("large_repo_dominance")
    violations = split.get("overlap_violations")

    signal_parts: list[str] = []
    if pre_pct is not None and post_pct is not None:
        signal_parts.append(
            f"{_rec_pct(pre_pct, already_pct=True)} of expanded pairs reach the "
            f"top-10 cutoff before filtering versus "
            f"{_rec_pct(post_pct, already_pct=True)} after"
        )
    elif post_pct is not None:
        signal_parts.append(
            f"{_rec_pct(post_pct, already_pct=True)} of retained pairs sit within "
            "the top-10 cutoff"
        )
    if pre_score is not None and post_score is not None:
        signal_parts.append(
            f"median relevance climbs from {float(pre_score):.1f} to {float(post_score):.1f}"
        )
    if contaminated_values:
        worst = max(contaminated_values)
        if worst == 0:
            signal_parts.append(
                f"0 contaminated pairs across {len(contaminated_values)} audit points"
            )
        else:
            signal_parts.append(f"{_rec_count(worst)} contaminated pairs need resolving")
    if dominance is not None:
        pct = _rec_pct(dominance, already_pct=True)
        if pct is not None:
            signal_parts.append(f"{pct} of filtered instances sit in large repositories")
    signal = "; ".join(signal_parts) if signal_parts else "audit metrics pending"

    rec_parts: list[str] = []
    if contaminated_values and max(contaminated_values) == 0:
        rec_parts.append(
            "keep the top-10 relevance cutoff and re-run the contamination audit "
            "before every training release"
        )
    elif contaminated_values:
        rec_parts.append(
            "resolve the flagged contaminated pairs before training and re-run "
            "the audit to confirm zero leakage"
        )
    else:
        rec_parts.append(
            "lock the relevance cutoff and gate every release on a clean "
            "contamination audit"
        )
    if isinstance(split, dict) and split:
        if violations is not None and float(violations) == 0.0:
            rec_parts.append(
                "build train, validation, and test splits grouped by repository "
                "with stratification by repository size tier"
            )
        else:
            rec_parts.append(
                "resolve split overlap so train and evaluation sets share no repository"
            )
    recommendation = "Quality gates: " + ", and ".join(rec_parts) + "."
    return signal, recommendation


_STAGE_RECOMMENDATION_BUILDERS = {
    "stage1": _recommendation_stage1,
    "stage2": _recommendation_stage2,
    "stage3": _recommendation_stage3,
    "stage4": _recommendation_stage4,
    "stage5": _recommendation_stage5,
}


def build_recommendations(stage_results: dict) -> list[str]:
    """One actionable engineering recommendation per audited stage, in order.

    Accepts minimal metric dicts or the full notebook stage payloads; stages
    with empty or unknown payloads are skipped silently.
    """
    results = stage_results if isinstance(stage_results, dict) else {}
    recommendations: list[str] = []
    for stage_key, _label in _STAGE_RECOMMENDATION_ORDER:
        payload = _recommendation_payload(results.get(stage_key))
        if isinstance(payload, pd.DataFrame):
            usable = not payload.empty
        else:
            usable = bool(payload)
        if not usable:
            continue
        recommendations.append(_STAGE_RECOMMENDATION_BUILDERS[stage_key](payload)[1])
    return recommendations


def format_recommendations_table(stage_results: dict) -> pd.DataFrame:
    """Observed signal + engineering recommendation per stage as a table."""
    results = stage_results if isinstance(stage_results, dict) else {}
    rows: list[dict] = []
    for stage_key, stage_label in _STAGE_RECOMMENDATION_ORDER:
        payload = _recommendation_payload(results.get(stage_key))
        if isinstance(payload, pd.DataFrame):
            usable = not payload.empty
        else:
            usable = bool(payload)
        if not usable:
            continue
        signal, recommendation = _STAGE_RECOMMENDATION_BUILDERS[stage_key](payload)
        rows.append(
            {
                "Pipeline Stage": stage_label,
                "Observed Signal": signal[0].upper() + signal[1:],
                "Engineering Recommendation": recommendation,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["Pipeline Stage", "Observed Signal", "Engineering Recommendation"],
    )
