"""
EDA notebook — Issue-to-Code Retrieval Pipeline (local `# %%` percent script).

Stage 0: shared rigor/visualization helpers, local path discovery, scope banners.
Stage 1: pipeline funnel & repository skew from local gdrive manifests.

Run locally:
    uv run --offline --no-project --with pyarrow --with duckdb --with pandas \
        --with numpy --with matplotlib --with seaborn python notebooks/eda/eda.py --stage 1

Raw data under data/ is strictly read-only. Cache: data/eda_cache/. Figures: notebooks/eda/assets/.
"""

# %% [markdown id=header]
# # EDA — Issue-to-Code Retrieval Pipeline (Stage 0 + Stage 1)
#
# **Analysis status:** read-only · exploratory · non-causal · zero automatic deletion or imputation.
# Raw data under `data/` is never modified; every derived artifact goes to `data/eda_cache/`
# (tables) or `notebooks/eda/assets/` (figures).
#
# ## Executive narrative (Setup → Conflict → Resolution)
#
# - **Setup.** We are building a supervised issue-to-code retrieval dataset and ranking model.
#   An upstream funnel starts from ~11,000 PyPI packages and ~7,773 GitHub candidate repos,
#   mines Step 3 tasks, expands them into modified-function pairs (Step 5), mines hard
#   negatives (Step 6), and applies a quality filter (Step 7).
# - **Conflict.** Every stage discards or transforms data, and the surviving instances are
#   extremely concentrated in a handful of repositories. Before locking filtering rules, loss
#   design, and repo-level splits we must quantify: (1) where the funnel loses repos and
#   instances, (2) which 14 repos were excluded from Step 6 mining and why (7 tiny
#   non-Python/0-pair repos vs 7 multi-GB Python mega-repos), and (3) how skewed the
#   per-repo instance pool really is (Gini, top-1%/top-10% concentration, tiers).
# - **Resolution (this stage).** Stage 1 builds `data/eda_cache/stage1_repo_funnel.parquet`
#   (one row per repository, normalized across manifests), quantifies funnel attrition with
#   robust statistics (mean/SD vs median/IQR/MAD/percentiles + trimmed/log sensitivity),
#   and renders Charts 1A/1B/1C with a companion printed table for every chart.
#
# ## Observational Unit Hierarchy (never confuse grains)
#
# | Unit | Grain | Example |
# | --- | --- | --- |
# | Repo | one repository (aggregation unit here) | `wxWidgets__Phoenix` |
# | PR | one pull request inside a repo | PR #1234 |
# | Task / `instance_id` | one issue→patch task (Step 3) | `repo__pr__task` |
# | Modified-Function Pair | one (query, positive code) pair (Step 5+) | task × function |
#
# Counts at Step 5/6/7 are **per-repo aggregates** unless stated otherwise; pair rows are
# correlated within tasks and repos and are never treated as independent observations.

# %% [code id=stage0_helpers]
# EDA_HELPERS
"""Stage 0 — pure, side-effect-free helpers shared by every EDA stage.

Importing or exec()-ing this cell has zero top-level side effects: all local I/O
and CLI execution is guarded inside functions and `if __name__ == "__main__":`.
"""

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

# --- Rigor & visualization configuration -------------------------------------------------

COLORBLIND_PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
PRIMARY_BLUE = COLORBLIND_PALETTE[0]
ACCENT = COLORBLIND_PALETTE[1]
ACCENT_GREEN = COLORBLIND_PALETTE[2]
ACCENT_RED = COLORBLIND_PALETTE[3]
GREY_BASELINE = "#9A9A9A"
MUTED_TEXT = "#555555"

TIER_ORDER = ["zero", "small", "medium", "large", "heavy"]
TIER_LABELS = {
    "zero": "zero (0)",
    "small": "small (1-5)",
    "medium": "medium (6-30)",
    "large": "large (31-100)",
    "heavy": "heavy (>100)",
}

TINY_EXCLUDE_MAX_BYTES = 1024 * 1024  # < 1 MiB -> tiny / non-Python / 0-pair repo
MEGA_EXCLUDE_MIN_BYTES = 1024**3  # >= 1 GiB -> multi-GB Python mega-repo

# Upstream funnel reference counts (step1_output / step2_output are not local; the
# raw step*_output/ folders are pending rclone copy). Never presented as local scans.
UPSTREAM_PYPI_COUNT = 11_000
UPSTREAM_GITHUB_COUNT = 7_773

FUNNEL_COLUMNS = [
    "repo_stem",
    "step5_task_count",
    "step5_size_bytes",
    "step6_instances",
    "step7_instances",
    "in_step5",
    "in_step6",
    "in_step7",
    "excluded_from_step6",
    "excluded_reason",
    "repo_tier",
]

_REPO_EXTENSIONS = (".parquet", ".jsonl", ".all")
_REPO_SUFFIXES = ("-task-instances", "-pairs", "-mined", "-filtered")


# --- Repo stem normalization --------------------------------------------------------------


def normalize_repo_stem(repo_or_filename: str) -> str:
    """Normalize repo IDs / manifest file names to one canonical stem.

    - File names: strip directory, extension (`.parquet`/`.jsonl`/`.all`) and the
      suffixes `-task-instances`/`-pairs`/`-mined`/`-filtered`.
    - Repo IDs with one owner segment: map `/` -> `__` so `"wxWidgets/Phoenix"` and
      `"wxWidgets__Phoenix-pairs.parquet"` both yield `"wxWidgets__Phoenix"` while
      `"brightdata/sdk-python"` and `"browserbase/sdk-python"` stay distinct.
    """
    if repo_or_filename is None:
        return ""
    s = str(repo_or_filename).strip().replace("\\", "/")
    if not s:
        return ""
    last = s.rsplit("/", 1)[-1]
    looks_like_file = any(last.lower().endswith(ext) for ext in _REPO_EXTENSIONS) or any(
        last.lower().endswith(suf) for suf in _REPO_SUFFIXES
    )
    if looks_like_file:
        s = last  # strip directory components for path/filename inputs
    lower = s.lower()
    changed = True
    while changed:
        changed = False
        for ext in _REPO_EXTENSIONS:
            if lower.endswith(ext):
                s, lower, changed = s[: -len(ext)], lower[: -len(ext)], True
                break
        for suf in _REPO_SUFFIXES:
            if lower.endswith(suf) and len(lower) > len(suf):
                s, lower, changed = s[: -len(suf)], lower[: -len(suf)], True
                break
    return s.replace("/", "__")


# --- Manifest normalization & funnel summary -----------------------------------------------


def _repo_items(repos) -> list[tuple[str, dict]]:
    """Return (repo_key, entry) pairs; `repos` is normally a dict keyed by repo name,
    but a list of entry dicts is handled defensively."""
    if isinstance(repos, dict):
        return [(str(k), v if isinstance(v, dict) else {}) for k, v in repos.items()]
    items: list[tuple[str, dict]] = []
    for entry in repos or []:
        if not isinstance(entry, dict):
            continue
        key = entry.get("repo") or entry.get("repo_name") or normalize_repo_stem(entry.get("file_name", ""))
        items.append((str(key), entry))
    return items


def _entry_task_count(entry: dict) -> int:
    # Step 5 manifest `task_count`/`num_tasks` counts Step 3 tasks (NOT Step 5 pairs).
    try:
        return int(entry.get("task_count") or entry.get("num_tasks") or 0)
    except (TypeError, ValueError):
        return 0


def _entry_instances(entry: dict) -> int:
    try:
        return int(entry.get("instances_count") or 0)
    except (TypeError, ValueError):
        return 0


def _entry_size(entry: dict) -> int:
    try:
        return int(entry.get("size_bytes") or 0)
    except (TypeError, ValueError):
        return 0


def summarize_manifests(m5: dict, m6: dict, m7: dict) -> dict:
    """Summarize the Step 5/6/7 gdrive manifests with verified, non-stale totals.

    - Always sums per-repo `repos[*].instances_count` for Step 6/7 and never trusts
      the stale top-level totals (`871,149` / `210,748`).
    - Treats `step5_gdrive_manifest.json` `task_count` as Step 3 task count.
    - Separates repos excluded from Step 6 into tiny (non-Python/0-pair) vs mega.
    """
    items5 = _repo_items((m5 or {}).get("repos"))
    items6 = _repo_items((m6 or {}).get("repos"))
    items7 = _repo_items((m7 or {}).get("repos"))
    d5, d6, d7 = dict(items5), dict(items6), dict(items7)
    keys5, keys6, keys7 = (set(d) for d in (d5, d6, d7))

    tasks5 = sum(_entry_task_count(v) for v in d5.values())
    with_tasks5 = sum(1 for v in d5.values() if _entry_task_count(v) > 0)
    inst6 = sum(_entry_instances(v) for v in d6.values())
    inst7 = sum(_entry_instances(v) for v in d7.values())

    excluded = sorted(keys5 - keys6)
    tiny = [k for k in excluded if _entry_size(d5[k]) < TINY_EXCLUDE_MAX_BYTES]
    mega = [k for k in excluded if _entry_size(d5[k]) >= MEGA_EXCLUDE_MIN_BYTES]
    other = [k for k in excluded if k not in set(tiny) | set(mega)]

    return {
        "step5": {
            "repo_count": len(items5),
            "repos_with_tasks": with_tasks5,
            "repos_zero_tasks": len(items5) - with_tasks5,
            "total_tasks": tasks5,  # Step 3 tasks carried in the Step 5 manifest
            "total_size_bytes": sum(_entry_size(v) for v in d5.values()),
        },
        "step6": {
            "repo_count": len(items6),
            "repos_with_instances": sum(1 for v in d6.values() if _entry_instances(v) > 0),
            "repos_zero_instances": sum(1 for v in d6.values() if _entry_instances(v) == 0),
            "total_instances": inst6,
            "stale_top_level_total_instances": (m6 or {}).get("total_instances_mined"),
        },
        "step7": {
            "repo_count": len(items7),
            "repos_with_instances": sum(1 for v in d7.values() if _entry_instances(v) > 0),
            "repos_zero_instances": sum(1 for v in d7.values() if _entry_instances(v) == 0),
            "total_instances": inst7,
            "stale_top_level_total_instances": (m7 or {}).get("total_instances_filtered"),
        },
        "excluded_from_step6": {"count": len(excluded), "repos": excluded, "tiny": sorted(tiny), "mega": sorted(mega), "other": other},
        "attrition": {
            "step5_to_step6_repo_loss": len(excluded),
            "step6_to_step7_repo_loss": len(keys6 - keys7),
            "step5_tasks_to_step6_instances_ratio": (inst6 / tasks5) if tasks5 else None,
            "step6_to_step7_instance_retention_pct": (100.0 * inst7 / inst6) if inst6 else None,
        },
    }


# --- Robust statistics & sensitivity --------------------------------------------------------


def compute_gini(values) -> float:
    """Gini coefficient of a finite sample (0 = perfectly equal, ->1 = concentrated).
    Non-finite values are dropped; empty or all-zero input returns 0.0."""
    arr = np.asarray(list(values), dtype="float64") if not isinstance(values, np.ndarray) else values.astype("float64")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or arr.sum() <= 0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    cum = np.cumsum(arr)
    return float((n + 1 - 2.0 * (cum / cum[-1]).sum()) / n)


def assign_repo_tier(count: int) -> str:
    """Tier by instance count: zero (0), small (1-5), medium (6-30), large (31-100), heavy (>100)."""
    try:
        count = int(count)
    except (TypeError, ValueError):
        return "zero"
    if count <= 0:
        return "zero"
    if count <= 5:
        return "small"
    if count <= 30:
        return "medium"
    if count <= 100:
        return "large"
    return "heavy"


def summarize_distribution(values, name: str = "metric") -> dict:
    """Classical (mean, SD) + robust (median, IQR, MAD, p10/p90/p99) statistics with
    outlier-sensitivity views (5% trimmed mean, log1p median). Safe on empty/all-null
    input (returns `None` statistics instead of raising)."""
    if isinstance(values, pd.Series):
        series = values
    else:
        series = pd.Series(list(values) if values is not None else [])
    numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64")
    total = int(numeric.size)
    arr = numeric[np.isfinite(numeric)]
    stats = {
        "name": name,
        "n": int(arr.size),
        "missing_n": total - int(arr.size),
        "mean": None,
        "sd": None,
        "median": None,
        "iqr": None,
        "mad": None,
        "p10": None,
        "p90": None,
        "p99": None,
        "trimmed_mean_5pct": None,
        "log1p_median": None,
    }
    if arr.size == 0:
        return stats
    q1, q3 = (float(x) for x in np.percentile(arr, [25, 75]))
    median = float(np.median(arr))
    k = int(math.floor(0.05 * arr.size))
    trimmed = np.sort(arr)[k : arr.size - k] if arr.size - 2 * k > 0 else arr
    stats.update(
        mean=float(arr.mean()),
        sd=float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        median=median,
        iqr=float(q3 - q1),
        mad=float(np.median(np.abs(arr - median))),
        p10=float(np.percentile(arr, 10)),
        p90=float(np.percentile(arr, 90)),
        p99=float(np.percentile(arr, 99)),
        trimmed_mean_5pct=float(trimmed.mean()),
        log1p_median=float(np.median(np.log1p(arr))),
    )
    return stats


# --- Data quality & scope-bounds helpers -----------------------------------------------------


def summarize_table_quality(df: pd.DataFrame, max_cols: int = 20) -> pd.DataFrame:
    """Data Overview / Quality table: column, dtype, non-null count/pct, unique count."""
    rows = []
    for col in list(df.columns)[:max_cols]:
        s = df[col]
        non_null = int(s.notna().sum())
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "non_null_count": non_null,
                "non_null_pct": round(100.0 * non_null / len(df), 1) if len(df) else 0.0,
                "unique_count": int(s.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows, columns=["column", "dtype", "non_null_count", "non_null_pct", "unique_count"])


def format_scope_banner(stage: str, observational_unit: str, coverage_note: str, exact_full_corpus: bool) -> str:
    """Explicit Scope & Bounds banner — never silently extrapolate a partial scan."""
    data_status = "EXACT FULL CORPUS" if exact_full_corpus else "PARTIAL SCAN / UPSTREAM REFERENCE"
    return "\n".join(
        [
            "=" * 78,
            f"=== Scope & Bounds | {stage}",
            f"=== Observational unit : {observational_unit}",
            f"=== Coverage          : {coverage_note}",
            f"=== Data status       : {data_status} — exploratory, non-causal, read-only",
            "=" * 78,
        ]
    )


# --- Theme & chart helpers --------------------------------------------------------------------


def apply_eda_theme() -> None:
    """Colorblind-safe seaborn/matplotlib theme: whitegrid, 150 DPI, clean spines.
    Falls back to the Agg backend in headless environments so PNGs render cleanly."""
    if not os.environ.get("MPLBACKEND") and not os.environ.get("DISPLAY"):
        matplotlib.use("Agg", force=True)
    sns.set_theme(style="whitegrid", context="notebook")
    sns.set_palette(sns.color_palette("colorblind"))
    plt.rcParams.update(
        {
            "savefig.dpi": 150,
            "figure.titlesize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 13,
            "axes.labelsize": 10.5,
            "axes.titleweight": "bold",
            "grid.alpha": 0.35,
            "legend.frameon": False,
            "font.size": 10.5,
        }
    )


def set_insight_title(ax, title: str, subtitle: str) -> None:
    """Insight-led bold title + grey scope subtitle (`source | N scanned | filter`)."""
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=16)
    if subtitle:
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=9.0, color=MUTED_TEXT, ha="left", va="bottom")


def format_compact_number(val) -> str:
    """Compact human-readable numbers for direct labels: 878373 -> '878.4K'."""
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "0"
        v = float(val)
    except (TypeError, ValueError):
        return "0"
    sign = "-" if v < 0 else ""
    a = abs(v)

    def _fmt(x: float, suffix: str) -> str:
        s = f"{x:.1f}"
        if s.endswith(".0"):
            s = s[:-2]
        return f"{sign}{s}{suffix}"

    if a >= 1e9:
        return _fmt(a / 1e9, "B")
    if a >= 1e6:
        return _fmt(a / 1e6, "M")
    if a >= 1e3:
        return _fmt(a / 1e3, "K")
    return _fmt(a, "")


def format_bytes(num) -> str:
    """Human-readable byte size (1686 -> '1686 B', 3.97e9 -> '3.70 GiB')."""
    try:
        num = float(num)
    except (TypeError, ValueError):
        return "0 B"
    if num <= 0:
        return "0 B"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if num < 1024 or unit == "GiB":
            return f"{num:.2f} {unit}" if unit != "B" else f"{int(num)} B"
        num /= 1024
    return f"{num:.2f} GiB"


def _save_figure(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --- Stage cache helper -------------------------------------------------------------------------


def load_or_compute_stage(cache_path, force: bool, compute_fn):
    """Read a cached stage Parquet, or compute via `compute_fn` and cache it.
    Falls back to recompute if the cache file is corrupt."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            pass  # corrupt cache -> recompute below
    result = compute_fn()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(cache_path, index=False)
    return result


# %% [markdown id=stage0_section]
# ## Stage 0 — Setup, Local Path Discovery & Rigor System
#
# Resolve read-only `data/` paths (env override `EDA_DATA_DIR`), cache dir and asset dir,
# then print the Analysis Status & Observational Hierarchy card and report which pipeline
# stages are available locally vs pending `rclone copy`.

# %% [code id=stage0_discovery]
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("EDA_DATA_DIR", str(REPO_ROOT / "data")))
CACHE_DIR = DATA_DIR / "eda_cache"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"

FORCE_RECOMPUTE = {"stage1": False, "stage2": False, "stage3": False, "stage4": False, "stage5": False}
MAX_WORKERS = 4  # bounded parallelism for later per-repo scans

DISCOVERY_FOLDERS = [
    "step1_output",
    "step2_output",
    "step3_output",
    "step5_output",
    "step6_output",
    "step7_output",
    "output_step7",
]


def discover_local_data(data_dir=None) -> dict:
    """Inventory local manifests + raw step*_output folders (no scanning of contents)."""
    data_dir = Path(data_dir or DATA_DIR)
    manifests = {f"step{n}": data_dir / f"step{n}_gdrive_manifest.json" for n in (5, 6, 7)}
    return {
        "data_dir": data_dir,
        "manifests": {k: p for k, p in manifests.items() if p.exists()},
        "missing_manifests": [k for k, p in manifests.items() if not p.exists()],
        "folders": {name: (data_dir / name).is_dir() for name in DISCOVERY_FOLDERS},
        "cache_dir": data_dir / "eda_cache",
        "cache_files": sorted((data_dir / "eda_cache").glob("*.parquet")) if (data_dir / "eda_cache").is_dir() else [],
    }


def run_stage0(data_dir=None) -> dict:
    """Print the Analysis Status card, observational hierarchy and local data discovery."""
    apply_eda_theme()
    inventory = discover_local_data(data_dir)
    print(
        format_scope_banner(
            "EDA — read-only, exploratory, non-causal",
            "Repo > PR > Task/instance_id > Modified-Function Pair (never conflated)",
            f"data root: {inventory['data_dir']} | zero automatic deletion or imputation | raw data read-only",
            exact_full_corpus=True,
        )
    )
    print("\nAnalysis Status & Observational Hierarchy Card")
    print("-" * 78)
    print("  - Raw data under data/ is strictly READ-ONLY; outputs go to data/eda_cache/ and notebooks/eda/assets/.")
    print("  - Observational units: repo (aggregation) > PR > task/instance_id > modified-function pair.")
    print("  - All findings are exploratory and non-causal; no model training happens here.")
    print("  - Structural absence (repo never mined) != true zero (mined, 0 instances) != filter attrition.")
    print("\nLocal data discovery (pending rclone copy is reported, never silently extrapolated):")
    print("-" * 78)
    for name, path in sorted(inventory["manifests"].items()):
        print(f"  manifest  {name}: {path}")
    for name in inventory["missing_manifests"]:
        print(f"  manifest  {name}: MISSING locally")
    for name, present in inventory["folders"].items():
        print(f"  folder    {name}: {'available locally' if present else 'not downloaded yet (rclone copy pending)'}")
    print(f"  cache     {inventory['cache_dir']}: {len(inventory['cache_files'])} parquet file(s)")
    for f in inventory["cache_files"]:
        print(f"    - {f.name}")
    if not inventory["folders"]["step1_output"]:
        print(
            f"\n  NOTE: step1_output/step2_output absent locally — upstream counts "
            f"({UPSTREAM_PYPI_COUNT:,} PyPI packages, {UPSTREAM_GITHUB_COUNT:,} GitHub repos) are shown as UPSTREAM REFERENCE only."
        )
    return inventory


# %% [markdown id=stage1_section]
# ## Stage 1 — Pipeline Funnel & Repository Skew
#
# **Setup.** Build one row per repository (`stage1_repo_funnel.parquet`) from the local
# manifests, summing per-repo `instances_count` (never the stale top-level totals) and
# treating Step 5 `task_count` as Step 3 tasks.
#
# **Conflict.** 14 repos never reach Step 6 mining (7 tiny non-Python/0-pair + 7 multi-GB
# Python mega-repos), and the mined pool is extraordinarily concentrated per repo.
#
# **Resolution.** Quantify attrition (Chart 1A), concentration (Chart 1B) and the excluded
# repos anatomy (Chart 1C), each with a printed companion table.

# %% [code id=stage1_build]


def _read_manifest(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Required manifest not found: {path}")
    with open(path) as f:
        return json.load(f)


def build_stage1_repo_funnel(data_dir=None) -> tuple[pd.DataFrame, dict]:
    """One row per repository (union of manifest keys) with normalized per-stage counts.

    Columns: repo_stem, step5_task_count, step5_size_bytes, step6_instances,
    step7_instances, in_step5, in_step6, in_step7, excluded_from_step6,
    excluded_reason ("tiny_or_non_python" | "mega_repo" | None), repo_tier
    (tier basis: Step 6 mined instances per repo).
    """
    data_dir = Path(data_dir or DATA_DIR)
    m5 = _read_manifest(data_dir / "step5_gdrive_manifest.json")
    m6 = _read_manifest(data_dir / "step6_gdrive_manifest.json")
    m7 = _read_manifest(data_dir / "step7_gdrive_manifest.json")
    d5 = dict(_repo_items(m5.get("repos")))
    d6 = dict(_repo_items(m6.get("repos")))
    d7 = dict(_repo_items(m7.get("repos")))

    rows = []
    for key in sorted(set(d5) | set(d6) | set(d7)):
        e5, e6, e7 = d5.get(key, {}), d6.get(key, {}), d7.get(key, {})
        in5, in6, in7 = key in d5, key in d6, key in d7
        size = _entry_size(e5) or _entry_size(e6) or _entry_size(e7)
        excluded_from_step6 = in5 and not in6
        if excluded_from_step6:
            if 0 < size < TINY_EXCLUDE_MAX_BYTES:
                reason = "tiny_or_non_python"
            elif size >= MEGA_EXCLUDE_MIN_BYTES:
                reason = "mega_repo"
            else:
                reason = "other_unclassified"
        else:
            reason = None
        step6_instances = _entry_instances(e6)
        rows.append(
            {
                "repo_stem": key,
                "step5_task_count": _entry_task_count(e5),
                "step5_size_bytes": size,
                "step6_instances": step6_instances,
                "step7_instances": _entry_instances(e7),
                "in_step5": in5,
                "in_step6": in6,
                "in_step7": in7,
                "excluded_from_step6": excluded_from_step6,
                "excluded_reason": reason,
                "repo_tier": assign_repo_tier(step6_instances),
            }
        )
    df = pd.DataFrame(rows, columns=FUNNEL_COLUMNS)
    return df, summarize_manifests(m5, m6, m7)


def build_funnel_overview_table(summary: dict) -> pd.DataFrame:
    """Funnel Data Overview: repo + item counts per stage with survival vs previous stage."""
    s5, s6, s7 = summary["step5"], summary["step6"], summary["step7"]
    att = summary["attrition"]
    rows = [
        ("Upstream (reference)", "PyPI packages scanned", UPSTREAM_PYPI_COUNT, None, "upstream reference — step1_output not local"),
        ("Upstream (reference)", "GitHub candidate repos", UPSTREAM_GITHUB_COUNT, UPSTREAM_GITHUB_COUNT / UPSTREAM_PYPI_COUNT, "upstream reference — step2_output not local"),
        ("Step 5 manifest", "repos", s5["repo_count"], s5["repo_count"] / UPSTREAM_GITHUB_COUNT, f"{s5['repos_zero_tasks']:,} repos with 0 tasks (structural zero)"),
        ("Step 5 manifest", "Step 3 tasks (task_count)", s5["total_tasks"], None, "task_count = Step 3 tasks, NOT Step 5 pairs"),
        ("Step 6 manifest", "repos", s6["repo_count"], s6["repo_count"] / s5["repo_count"], f"{summary['excluded_from_step6']['count']} repos excluded (7 tiny + 7 mega)"),
        ("Step 6 manifest", "mined instances (per-repo sum)", s6["total_instances"], s6["total_instances"] / s5["total_tasks"], f"stale header {s6['stale_top_level_total_instances']:,} ignored"),
        ("Step 7 manifest", "repos", s7["repo_count"], s7["repo_count"] / s6["repo_count"], "perfect match with Step 6"),
        ("Step 7 manifest", "filtered instances (per-repo sum)", s7["total_instances"], att["step6_to_step7_instance_retention_pct"] / 100.0, f"stale header {s7['stale_top_level_total_instances']:,} ignored"),
    ]
    return pd.DataFrame(rows, columns=["stage", "metric", "value", "survival_vs_previous", "note"])


def build_sensitivity_table(df: pd.DataFrame) -> pd.DataFrame:
    """Robust Distribution Sensitivity: per-repo distributions at Steps 5/6/7."""
    sources = {
        "step5_task_count": "Step 5: tasks/repo",
        "step6_instances": "Step 6: mined/repo",
        "step7_instances": "Step 7: filtered/repo",
    }
    metrics = ["n", "missing_n", "mean", "sd", "median", "iqr", "mad", "p10", "p90", "p99", "trimmed_mean_5pct", "log1p_median"]
    table = {}
    for source, label in sources.items():
        stats = summarize_distribution(df[source], name=label)
        table[label] = {m: stats[m] for m in metrics}
    return pd.DataFrame(table)[list(sources.values())].loc[metrics]


def build_tier_table(df: pd.DataFrame) -> pd.DataFrame:
    """Repo tier composition (basis: Step 6 mined instances) with excluded-repo separation."""
    rows = []
    for tier in TIER_ORDER:
        sub = df[df["repo_tier"] == tier]
        rows.append(
            {
                "tier": TIER_LABELS[tier],
                "repos": int(len(sub)),
                "repo_pct": round(100.0 * len(sub) / len(df), 2) if len(df) else 0.0,
                "step6_instances": int(sub["step6_instances"].sum()),
                "step7_instances": int(sub["step7_instances"].sum()),
                "excluded_repos": int(sub["excluded_from_step6"].sum()),
            }
        )
    return pd.DataFrame(rows)


def build_excluded_table(df: pd.DataFrame) -> pd.DataFrame:
    """The repos excluded from Step 6 mining, split tiny vs mega."""
    excl = df[df["excluded_from_step6"]].copy()
    excl = excl.sort_values(["excluded_reason", "step5_size_bytes"], ascending=[True, False])
    return pd.DataFrame(
        {
            "repo_stem": excl["repo_stem"].values,
            "excluded_reason": excl["excluded_reason"].values,
            "size_bytes": excl["step5_size_bytes"].values,
            "size_gib": (excl["step5_size_bytes"] / 1024**3).round(3).values,
            "step5_task_count": excl["step5_task_count"].values,
        }
    )


# %% [code id=stage1_charts]


def _top_share(values, fraction: float) -> float:
    """Share of total held by the top `fraction` of repos (by value, descending)."""
    arr = np.sort(np.asarray(values, dtype="float64"))[::-1]
    total = arr.sum()
    if arr.size == 0 or total <= 0:
        return 0.0
    k = max(1, int(math.ceil(fraction * arr.size)))
    return float(arr[:k].sum() / total)


def _chart_1a_funnel(summary: dict, out_path: Path) -> Path:
    """Chart 1A — narrative funnel: repo + item attrition with survival annotations."""
    apply_eda_theme()
    s5, s6, s7 = summary["step5"], summary["step6"], summary["step7"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), layout="constrained")

    # Left panel: repositories
    repo_rows = [
        ("PyPI packages", UPSTREAM_PYPI_COUNT, GREY_BASELINE, "upstream ref"),
        ("GitHub repos", UPSTREAM_GITHUB_COUNT, GREY_BASELINE, "upstream ref"),
        ("Step 5 manifest", s5["repo_count"], PRIMARY_BLUE, "local"),
        ("Step 6 mining", s6["repo_count"], PRIMARY_BLUE, "local"),
        ("Step 7 filtering", s7["repo_count"], PRIMARY_BLUE, "local"),
    ]
    ax = axes[0]
    labels = [r[0] for r in repo_rows]
    values = [r[1] for r in repo_rows]
    y = np.arange(len(repo_rows))[::-1]
    for yi, (_, val, color, kind) in zip(y, repo_rows):
        ax.barh(yi, val, color=color, alpha=0.55 if kind == "upstream ref" else 0.95,
                hatch="//" if kind == "upstream ref" else None, edgecolor="white")
    prev = None
    for yi, (_, val, _, _) in zip(y, repo_rows):
        pct = f" ({100 * val / prev:.1f}% of prev)" if prev else ""
        ax.text(val + max(values) * 0.015, yi, f"{val:,}{pct}", va="center", fontsize=9, color=MUTED_TEXT)
        prev = val
    ax.set_yticks(y, labels=labels)
    ax.set_xlim(0, max(values) * 1.42)
    ax.set_xlabel("repositories (count)")
    set_insight_title(
        ax,
        "Repository funnel: 7,661 repos reach Step 5; only 14 are lost before Step 6",
        "source: data/step{5,6,7}_gdrive_manifest.json | hatched = upstream reference (not local) | unit: repo",
    )

    # Right panel: items (tasks -> mined -> filtered)
    item_rows = [
        ("Step 5 manifest tasks\n(= Step 3 task_count)", s5["total_tasks"], GREY_BASELINE),
        ("Step 6 mined instances", s6["total_instances"], ACCENT),
        ("Step 7 filtered instances", s7["total_instances"], ACCENT_RED),
    ]
    ax = axes[1]
    labels_i = [r[0] for r in item_rows]
    values_i = [r[1] for r in item_rows]
    y_i = np.arange(len(item_rows))[::-1]
    ax.barh(y_i, values_i, color=[r[2] for r in item_rows], edgecolor="white")
    prev = None
    for yi, val in zip(y_i, values_i):
        if prev is None:
            note = ""
        elif val > prev:
            note = f"  (+x{val / prev:.2f} pair expansion)"
        else:
            note = f"  ({100 * val / prev:.1f}% retained)"
        ax.text(val + max(values_i) * 0.015, yi, f"{val:,}{note}", va="center", fontsize=9, color=MUTED_TEXT)
        prev = val
    ax.set_yticks(y_i, labels=labels_i)
    ax.set_xlim(0, max(values_i) * 1.55)
    ax.set_xlabel("tasks / instances (count)")
    set_insight_title(
        ax,
        "Item funnel: 263K tasks expand to 878K mined pairs; Step 7 keeps 24.1%",
        "source: per-repo manifest sums (stale top-level totals ignored) | unit: task -> instance",
    )
    return _save_figure(fig, out_path)


def _chart_1b_skew(funnel_df: pd.DataFrame, out_path: Path) -> Path:
    """Chart 1B — Lorenz curve + repo tier composition (Step 6 mined instances basis)."""
    apply_eda_theme()
    values = funnel_df["step6_instances"].to_numpy(dtype="float64")
    n = values.size
    total = float(values.sum())
    gini = compute_gini(values)
    top1, top10 = _top_share(values, 0.01), _top_share(values, 0.10)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), layout="constrained")

    # Left panel: Lorenz curve
    ax = axes[0]
    sorted_vals = np.sort(values)
    cum = np.concatenate([[0.0], np.cumsum(sorted_vals) / total if total > 0 else np.zeros(n)])
    x = np.linspace(0.0, 1.0, n + 1)
    ax.plot(x * 100, cum * 100, color=ACCENT, lw=2.2, label="Lorenz curve (Step 6 instances)")
    ax.fill_between(x * 100, cum * 100, x * 100, color=ACCENT, alpha=0.15)
    ax.plot([0, 100], [0, 100], ls="--", color="#777777", lw=1.2, label="perfect equality")
    ax.text(
        0.97, 0.06,
        f"Gini = {gini:.3f}\ntop 1% of repos: {top1 * 100:.1f}% of instances\ntop 10% of repos: {top10 * 100:.1f}% of instances",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#CCCCCC"),
    )
    ax.set_xlabel("cumulative % of repos (sorted ascending)")
    ax.set_ylabel("cumulative % of mined instances")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.legend(loc="center right", fontsize=9)
    set_insight_title(
        ax,
        "The mined pool is extremely concentrated across repositories",
        f"source: stage1_repo_funnel | N = {n:,} repos | basis: Step 6 mined instances/repo | exact manifest corpus",
    )

    # Right panel: tier composition (zero tier split into mined-zero vs excluded)
    ax = axes[1]
    tier_counts = [int((funnel_df["repo_tier"] == t).sum()) for t in TIER_ORDER]
    excluded_per_tier = [int(((funnel_df["repo_tier"] == t) & funnel_df["excluded_from_step6"]).sum()) for t in TIER_ORDER]
    y = np.arange(len(TIER_ORDER))[::-1]
    tier_colors = {"zero": GREY_BASELINE, "small": PRIMARY_BLUE, "medium": ACCENT_GREEN, "large": PRIMARY_BLUE, "heavy": ACCENT}
    for yi, tier, count, excl in zip(y, TIER_ORDER, tier_counts, excluded_per_tier):
        mined_zero = count - excl
        ax.barh(yi, mined_zero, color=tier_colors[tier], edgecolor="white")
        if excl:
            ax.barh(yi, excl, left=mined_zero, color=ACCENT_RED, alpha=0.9, hatch="//", edgecolor="white")
        pct = 100.0 * count / n
        ax.text(count + max(tier_counts) * 0.015, yi, f"{count:,} ({pct:.1f}%)", va="center", fontsize=9, color=MUTED_TEXT)
    ax.set_yticks(y, labels=[TIER_LABELS[t] for t in TIER_ORDER])
    ax.set_xlim(0, max(tier_counts) * 1.25)
    ax.set_xlabel("repositories (count)")
    ax.legend(
        handles=[Patch(fc=ACCENT_RED, alpha=0.9, hatch="//", label="excluded before Step 6 (14 repos)")],
        loc="lower right", fontsize=9,
    )
    set_insight_title(
        ax,
        f"{tier_counts[0] + excluded_per_tier[0]:,} repos contribute zero mined instances",
        f"source: stage1_repo_funnel | N = {n:,} repos | tier basis: Step 6 instances | structural zero split from excluded",
    )
    return _save_figure(fig, out_path)


def _chart_1c_excluded(funnel_df: pd.DataFrame, out_path: Path) -> Path:
    """Chart 1C — anatomy of the 14 repos excluded from Step 6 mining (log-scale sizes)."""
    apply_eda_theme()
    excl = funnel_df[funnel_df["excluded_from_step6"]].copy()
    excl["size"] = excl["step5_size_bytes"].clip(lower=1)
    excl = excl.sort_values("size", ascending=False)  # largest at top, tiny repos bottom-left
    fig, ax = plt.subplots(figsize=(10.5, 6.2), layout="constrained")
    y = np.arange(len(excl))[::-1]
    colors = [ACCENT_RED if r == "mega_repo" else GREY_BASELINE for r in excl["excluded_reason"]]
    ax.barh(y, excl["size"], color=colors, edgecolor="white")
    for yi, size, tasks, reason in zip(y, excl["size"], excl["step5_task_count"], excl["excluded_reason"]):
        label = f"{format_bytes(size)} · {tasks:,} tasks · {'mega' if reason == 'mega_repo' else 'tiny'}"
        ax.text(size * 1.35, yi, label, va="center", fontsize=8.8, color=MUTED_TEXT)
    ax.set_yticks(y, labels=list(excl["repo_stem"]))
    ax.set_xscale("log")
    ax.set_xlim(5e2, 5e11)
    ax.set_xlabel("Step 5 manifest size (bytes, log scale)")
    set_insight_title(
        ax,
        "The 14 excluded repos: 7 tiny non-Python/0-pair repos vs 7 multi-GB Python mega-repos",
        "source: step5 manifest size_bytes | N = 14 repos | log scale (bar base not zero) | unit: repo",
    )
    ax.text(
        0.98, 0.04,
        "ML-team split decision pinned: all 14 excluded from Step 6 mining —\n"
        "7 tiny repos (~1,686 B each) and 7 Python mega-repos (2.05–4.26 GiB)\n"
        "deferred to a dedicated pass",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.45", fc="#FFF7ED", ec=ACCENT_RED),
    )
    return _save_figure(fig, out_path)


def make_stage1_charts(funnel_df: pd.DataFrame, summary: dict, assets_dir) -> list[Path]:
    """Render all Stage 1 figures at 150 DPI into `assets_dir`; returns saved paths."""
    assets_dir = Path(assets_dir)
    return [
        _chart_1a_funnel(summary, assets_dir / "chart_1a_pipeline_funnel.png"),
        _chart_1b_skew(funnel_df, assets_dir / "chart_1b_repo_skew_lorenz_tiers.png"),
        _chart_1c_excluded(funnel_df, assets_dir / "chart_1c_excluded_repos.png"),
    ]


# %% [code id=stage1_run]


def run_stage1(data_dir=None, assets_dir=None, cache_dir=None, force: bool = False) -> tuple[pd.DataFrame, dict]:
    """Execute Stage 1: build/cache the funnel table, print overview + sensitivity +
    tier + excluded tables, and render Charts 1A/1B/1C."""
    apply_eda_theme()
    data_dir = Path(data_dir or DATA_DIR)
    assets_dir = Path(assets_dir or ASSETS_DIR)
    cache_dir = Path(cache_dir or CACHE_DIR)
    cache_path = cache_dir / "stage1_repo_funnel.parquet"

    print(
        format_scope_banner(
            "Stage 1 — Pipeline Funnel & Repository Skew",
            "repository (per-repo aggregates of Step 3 tasks and mined/filtered instances)",
            f"local manifests only: {data_dir}/step{{5,6,7}}_gdrive_manifest.json | "
            "upstream 11,000 PyPI / 7,773 GitHub repos tagged as reference (step1/step2 outputs absent locally)",
            exact_full_corpus=True,
        )
    )

    df = load_or_compute_stage(cache_path, force=force, compute_fn=lambda: build_stage1_repo_funnel(data_dir)[0])
    summary = summarize_manifests(*(_read_manifest(data_dir / f"step{n}_gdrive_manifest.json") for n in (5, 6, 7)))

    print("\n(1) Funnel Data Overview (per-repo manifest sums; stale top-level totals ignored)")
    print("-" * 78)
    overview = build_funnel_overview_table(summary)
    overview_out = overview.copy()
    overview_out["value"] = overview_out["value"].map(lambda v: f"{v:,}")
    overview_out["survival_vs_previous"] = overview_out["survival_vs_previous"].map(
        lambda p: "-" if p is None or pd.isna(p) else f"{p * 100:.1f}%"
    )
    print(overview_out.to_string(index=False))

    print("\n(2) Data Overview / Quality — stage1_repo_funnel columns")
    print("-" * 78)
    print(summarize_table_quality(df).to_string(index=False))

    print("\n(3) Robust Distribution Sensitivity — per-repo distributions (classical vs robust)")
    print("-" * 78)
    print(build_sensitivity_table(df).round(2).to_string())

    print("\n(4) Repo tier composition (basis: Step 6 mined instances/repo)")
    print("-" * 78)
    print(build_tier_table(df).to_string(index=False))

    print("\n(5) Repos excluded from Step 6 mining (tiny vs mega)")
    print("-" * 78)
    print(build_excluded_table(df).to_string(index=False))

    charts = make_stage1_charts(df, summary, assets_dir)
    print("\n(6) Figures saved (150 DPI)")
    print("-" * 78)
    for p in charts:
        print(f"  - {p} ({p.stat().st_size:,} bytes)")
    print(f"\nCache written: {cache_path}")
    print(f"Stage 1 complete: {len(df):,} repos | Step 6 instances {summary['step6']['total_instances']:,} | "
          f"Step 7 instances {summary['step7']['total_instances']:,} | excluded {summary['excluded_from_step6']['count']}")
    return df, summary


# %% [code id=main]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="EDA notebook CLI — Stage 0 discovery + Stage 1 funnel & repo skew")
    parser.add_argument("--stage", type=int, default=0, choices=(0, 1), help="0 = discovery/status card, 1 = funnel & repo skew")
    parser.add_argument("--force", action="store_true", help="force cache recompute for the requested stage")
    args = parser.parse_args(argv)
    if args.stage == 0:
        run_stage0()
    else:
        run_stage1(force=args.force or FORCE_RECOMPUTE["stage1"])


if __name__ == "__main__":
    main()
