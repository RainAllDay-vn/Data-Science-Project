"""One-call driver that runs the full EDA pipeline (Stages 1-6) on demand.

:func:`run_all_stages` orchestrates the five stage loaders plus the
cross-stage recommendations writer over any (partial) pipeline ``data/``
checkout — missing intermediate stage directories degrade to empty stage
results instead of raising — and returns the on-disk artifacts each stage
wrote or verified. Importing this module has zero side effects: no charts,
no Colab, no cache directories. Work happens only inside
:func:`run_all_stages` or when executing ``python -m eda_helpers.driver``.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .charts import (
    make_stage1_charts,
    make_stage2_charts,
    make_stage3_charts,
    make_stage4_charts,
    make_stage5_charts,
)
from .loaders import (
    build_stage1_repo_funnel,
    load_or_compute_stage2_audit,
    load_or_compute_stage3_task_metrics,
    load_or_compute_stage4_pool_stats,
    load_or_compute_stage5_audits,
    load_or_compute_upstream_counts,
    normalize_repo_stem,
    resolve_data_dir,
    summarize_corpus_funnel,
)
from .metrics import build_recommendations, summarize_task_metric_frame

# Set False by default so module import remains completely side-effect free.
_RUN_NOTEBOOK: bool = False

_UPSTREAM_STEPS = ("step1", "step2", "step3", "step4")


def _resolve_data_root(data_dir: Path | None) -> Path:
    """Explicit ``data_dir`` wins; otherwise resolve the pipeline data directory."""
    return Path(data_dir) if data_dir is not None else resolve_data_dir()


def _resolve_cache_dir(data_root: Path, out_dir: Path | None) -> Path:
    """Explicit ``out_dir`` wins; otherwise the data dir's ``eda_cache``."""
    if out_dir is not None:
        return Path(out_dir)
    env_cache = os.environ.get("EDA_CACHE_DIR")
    if env_cache:
        return Path(env_cache)
    return data_root / "eda_cache"


def _existing_unique(paths: list[Path]) -> list[Path]:
    """Deduplicated ``paths`` restricted to files that exist on disk."""
    unique: dict[Path, None] = {}
    for path in paths:
        unique.setdefault(Path(path), None)
    return [path for path in unique if path.exists()]


def _run_stage1(
    data_root: Path,
    out_root: Path,
    charts_root: Path,
    *,
    force: bool,
    max_ram_mb: int | None,
    target_repos: set[str] | None,
) -> tuple[list[Path], dict]:
    """Stage 1: upstream counts + repository funnel, cached and charted."""
    paths: list[Path] = []
    upstream_df = None
    upstream_cache = out_root / "stage_upstream_counts.parquet"
    has_upstream_inputs = any(
        (data_root / f"{step}_output").is_dir() for step in _UPSTREAM_STEPS
    )
    if has_upstream_inputs or upstream_cache.exists():
        try:
            upstream_df = load_or_compute_upstream_counts(
                data_root, cache_dir=out_root, force=force
            )
        except Exception as exc:
            warnings.warn(f"Upstream stage counts failed; continuing without them ({exc})")
        if upstream_cache.exists():
            paths.append(upstream_cache)

    funnel_df = pd.DataFrame()
    summary: dict = {}
    try:
        funnel_df, whole_summary = build_stage1_repo_funnel(
            data_root, cache_dir=out_root, force=force, max_ram_mb=max_ram_mb
        )
        funnel_cache = out_root / "stage1_repo_funnel.parquet"
        if funnel_cache.exists():
            paths.append(funnel_cache)
    except FileNotFoundError:
        pass
    else:
        if target_repos is not None:
            if "repo_stem" in funnel_df.columns:
                funnel_df = funnel_df[funnel_df["repo_stem"].isin(target_repos)]
            summary = summarize_corpus_funnel(funnel_df)
        elif upstream_df is not None and len(upstream_df):
            summary = summarize_corpus_funnel(funnel_df, upstream_df)
        else:
            summary = whole_summary

    paths.extend(make_stage1_charts(funnel_df, summary, charts_root))
    return paths, summary


def _run_stage2(
    data_root: Path, out_root: Path, charts_root: Path, *, force: bool
) -> tuple[list[Path], dict]:
    """Stage 2: PyPI link audit + repository collisions, cached and charted."""
    stage2 = load_or_compute_stage2_audit(data_root, cache_dir=out_root, force=force)
    paths: list[Path] = []
    collisions = stage2.get("collisions") if isinstance(stage2, dict) else None
    collisions_cache = out_root / "stage2_collisions.parquet"
    if (
        isinstance(collisions, pd.DataFrame)
        and len(collisions)
        and collisions_cache.exists()
    ):
        paths.append(collisions_cache)
    audit = stage2.get("audit") if isinstance(stage2, dict) else {}
    paths.extend(make_stage2_charts(audit, collisions, charts_root))
    return paths, stage2 if isinstance(stage2, dict) else {}


def _run_stage3(
    data_root: Path,
    out_root: Path,
    charts_root: Path,
    *,
    force: bool,
    max_ram_mb: int | None,
) -> tuple[list[Path], dict | None]:
    """Stage 3: compact task metrics, cached and charted (empty-safe)."""
    task_df = load_or_compute_stage3_task_metrics(
        data_root, cache_dir=out_root, force=force, max_ram_mb=max_ram_mb
    )
    task_df = pd.DataFrame(task_df)
    paths: list[Path] = []
    metrics_cache = out_root / "stage3_task_metrics.parquet"
    if len(task_df) and metrics_cache.exists():
        paths.append(metrics_cache)
    task_summary = summarize_task_metric_frame(task_df) if len(task_df) else None
    paths.extend(make_stage3_charts(task_df, charts_root))
    return paths, task_summary


def _run_stage4(
    data_root: Path,
    out_root: Path,
    charts_root: Path,
    *,
    force: bool,
    max_ram_mb: int | None,
) -> tuple[list[Path], dict]:
    """Stage 4: function-pool statistics, cached and charted."""
    pool_stats = load_or_compute_stage4_pool_stats(
        data_root, cache_dir=out_root, force=force, max_ram_mb=max_ram_mb
    )
    paths: list[Path] = []
    stats_cache = out_root / "stage4_pool_stats.json"
    if pool_stats and stats_cache.exists():
        paths.append(stats_cache)
    paths.extend(make_stage4_charts(pool_stats, charts_root))
    return paths, pool_stats if isinstance(pool_stats, dict) else {}


def _run_stage5(
    data_root: Path,
    out_root: Path,
    charts_root: Path,
    *,
    force: bool,
    max_ram_mb: int | None,
) -> tuple[list[Path], dict]:
    """Stage 5: mining/leakage audits, cached and charted."""
    audits = load_or_compute_stage5_audits(
        data_root, cache_dir=out_root, force=force, max_ram_mb=max_ram_mb
    )
    paths: list[Path] = []
    audits_cache = out_root / "stage5_audits.json"
    if audits and audits_cache.exists():
        paths.append(audits_cache)
    paths.extend(make_stage5_charts(audits, charts_root))
    return paths, audits if isinstance(audits, dict) else {}


def _write_stage6_recommendations(stage_inputs: dict, out_root: Path) -> Path:
    """Stage 6: cross-stage recommendations as newline-joined UTF-8 text."""
    recommendations = build_recommendations(stage_inputs)
    rec_path = out_root / "stage6_recommendations.txt"
    text = "\n".join(recommendations)
    if text:
        text += "\n"
    rec_path.write_text(text, encoding="utf-8")
    return rec_path


def run_all_stages(
    data_dir: Path | None = None,
    repos: Sequence[str] | None = None,
    out_dir: Path | None = None,
    *,
    chart_dir: Path | None = None,
    force: bool = False,
    max_ram_mb: int | None = None,
) -> dict[str, list[Path]]:
    """Run Stages 1-6 over ``data_dir`` and return each stage's artifacts.

    ``data_dir`` defaults to the resolved pipeline ``data/`` directory and
    ``out_dir`` to its ``eda_cache`` (or ``EDA_CACHE_DIR``). Charts land in
    ``out_dir / 'charts'`` when the default (or an explicitly equal) cache
    dir is used — mirroring the presentation notebook layout — and directly
    in a custom ``out_dir`` otherwise; ``chart_dir`` always wins. ``repos``
    subsets the Stage 1 funnel (normalized ``owner/repo`` stems) for
    charting and recommendations without rewriting the shared whole-corpus
    caches. Every stage tolerates a partial checkout: absent inputs yield
    empty results instead of raising.
    """
    data_root = _resolve_data_root(data_dir)
    out_root = _resolve_cache_dir(data_root, out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if chart_dir is not None:
        charts_root = Path(chart_dir)
    elif out_dir is None or out_root == _resolve_cache_dir(data_root, None):
        charts_root = out_root / "charts"
    else:
        charts_root = out_root
    charts_root.mkdir(parents=True, exist_ok=True)

    target_repos: set[str] | None = None
    if repos is not None:
        target_repos = {
            stem for stem in (normalize_repo_stem(repo) for repo in repos) if stem
        }

    stage1_paths, summary = _run_stage1(
        data_root,
        out_root,
        charts_root,
        force=force,
        max_ram_mb=max_ram_mb,
        target_repos=target_repos,
    )
    stage2_paths, stage2 = _run_stage2(data_root, out_root, charts_root, force=force)
    stage3_paths, task_summary = _run_stage3(
        data_root, out_root, charts_root, force=force, max_ram_mb=max_ram_mb
    )
    stage4_paths, pool_stats = _run_stage4(
        data_root, out_root, charts_root, force=force, max_ram_mb=max_ram_mb
    )
    stage5_paths, audits = _run_stage5(
        data_root, out_root, charts_root, force=force, max_ram_mb=max_ram_mb
    )

    stage_inputs: dict = {}
    if summary:
        stage_inputs["stage1"] = summary
    if stage2:
        stage_inputs["stage2"] = stage2
    if task_summary:
        stage_inputs["stage3"] = task_summary
    if pool_stats:
        stage_inputs["stage4"] = pool_stats
    if audits:
        stage_inputs["stage5"] = audits
    rec_path = _write_stage6_recommendations(stage_inputs, out_root)

    return {
        "stage1": _existing_unique(stage1_paths),
        "stage2": _existing_unique(stage2_paths),
        "stage3": _existing_unique(stage3_paths),
        "stage4": _existing_unique(stage4_paths),
        "stage5": _existing_unique(stage5_paths),
        "stage6": _existing_unique([rec_path]),
    }


if __name__ == "__main__" or _RUN_NOTEBOOK:
    _RESULTS = run_all_stages()
