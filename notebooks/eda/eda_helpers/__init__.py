"""Reusable helpers for the EDA notebooks.

Public API: data discovery + stage loaders (:mod:`eda_helpers.loaders`), pure
analysis metrics (:mod:`eda_helpers.metrics`), and the Matplotlib theme + Stage 1
charts (:mod:`eda_helpers.charts`). Importing this package has zero side effects:
no filesystem I/O beyond ``Path.exists()`` probes, no ``google.colab``, and no
``matplotlib`` import.
"""

from .charts import (
    COLORBLIND_PALETTE,
    TIER_LABELS,
    apply_eda_theme,
    format_compact_number,
    make_stage1_charts,
    set_insight_title,
)
from .loaders import (
    DATA_DIR,
    EDA_CACHE_DIR,
    MEGA_EXCLUDE_MIN_BYTES,
    SELECTED_REPOS,
    TINY_EXCLUDE_MAX_BYTES,
    assign_repo_tier,
    build_stage1_repo_funnel,
    decode_step5_compact_fallback,
    format_corpus_summary_table,
    load_manifests,
    load_or_compute_stage,
    load_stage_data,
    normalize_repo_stem,
    resolve_data_dir,
    step5_codec,
    summarize_manifests,
)
from .metrics import (
    compute_gini,
    format_scope_banner,
    summarize_distribution,
    summarize_table_quality,
)

__all__ = [
    "COLORBLIND_PALETTE",
    "DATA_DIR",
    "EDA_CACHE_DIR",
    "MEGA_EXCLUDE_MIN_BYTES",
    "SELECTED_REPOS",
    "TIER_LABELS",
    "TINY_EXCLUDE_MAX_BYTES",
    "apply_eda_theme",
    "assign_repo_tier",
    "build_stage1_repo_funnel",
    "compute_gini",
    "decode_step5_compact_fallback",
    "format_compact_number",
    "format_corpus_summary_table",
    "format_scope_banner",
    "load_manifests",
    "load_or_compute_stage",
    "load_stage_data",
    "make_stage1_charts",
    "normalize_repo_stem",
    "resolve_data_dir",
    "set_insight_title",
    "step5_codec",
    "summarize_distribution",
    "summarize_manifests",
    "summarize_table_quality",
]
