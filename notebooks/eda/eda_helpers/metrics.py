"""Pure analysis metrics for the EDA notebooks.

Robust distribution summaries, Gini concentration, table-quality profiling,
and scope banners. No I/O, no plotting — safe to import anywhere.
"""

from __future__ import annotations

import json
import re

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
