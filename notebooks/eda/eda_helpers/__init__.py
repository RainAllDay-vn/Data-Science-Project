"""Reusable helpers for the EDA notebooks.

Public API: data discovery + stage loaders (:mod:`eda_helpers.loaders`), pure
analysis metrics (:mod:`eda_helpers.metrics`), the Matplotlib theme + Stage 1
charts (:mod:`eda_helpers.charts`), and the strict RAM-budget helpers
(:mod:`eda_helpers.memory`). Every Stage 1 statistic is computed directly
from the Parquet shards on disk — no gdrive manifests are read anywhere.
Importing this package has zero side effects: no filesystem I/O beyond
``Path.exists()`` probes, no ``google.colab``, and no ``matplotlib`` import.
"""

from .charts import (
    COLORBLIND_PALETTE,
    TIER_LABELS,
    apply_eda_theme,
    chart_source_line,
    format_compact_number,
    make_stage1_charts,
    set_insight_title,
)
from .loaders import (
    DATA_DIR,
    EDA_CACHE_DIR,
    SELECTED_REPOS,
    assign_repo_tier,
    build_stage1_repo_funnel,
    decode_step5_compact_fallback,
    format_corpus_summary_table,
    format_presentation_funnel_table,
    load_or_compute_stage,
    load_or_compute_upstream_counts,
    load_representative_step7_sample,
    load_stage_data,
    normalize_repo_stem,
    presentation_dirs,
    resolve_data_dir,
    scan_stage_shards,
    scan_upstream_stage_counts,
    step5_codec,
    summarize_corpus_funnel,
)
from .memory import (
    DEFAULT_MAX_RAM_MB,
    ENV_MAX_RAM_MB,
    MemoryBudgetExceeded,
    check_ram_budget,
    configure_memory_cap,
    get_active_ram_cap_mb,
    get_process_rss_mb,
    trim_memory,
)
from .metrics import (
    compute_gini,
    format_distribution_table,
    format_dropped_repos_table,
    format_example_preview,
    format_schema_quality_table,
    format_scope_banner,
    format_tier_table,
    format_top_repos_table,
    summarize_distribution,
    summarize_table_quality,
)

__all__ = [
    "COLORBLIND_PALETTE",
    "DATA_DIR",
    "DEFAULT_MAX_RAM_MB",
    "EDA_CACHE_DIR",
    "ENV_MAX_RAM_MB",
    "MemoryBudgetExceeded",
    "SELECTED_REPOS",
    "TIER_LABELS",
    "apply_eda_theme",
    "assign_repo_tier",
    "build_stage1_repo_funnel",
    "chart_source_line",
    "check_ram_budget",
    "compute_gini",
    "configure_memory_cap",
    "decode_step5_compact_fallback",
    "format_compact_number",
    "format_corpus_summary_table",
    "format_distribution_table",
    "format_dropped_repos_table",
    "format_example_preview",
    "format_presentation_funnel_table",
    "format_schema_quality_table",
    "format_scope_banner",
    "format_tier_table",
    "format_top_repos_table",
    "get_active_ram_cap_mb",
    "get_process_rss_mb",
    "load_or_compute_stage",
    "load_or_compute_upstream_counts",
    "load_representative_step7_sample",
    "load_stage_data",
    "make_stage1_charts",
    "normalize_repo_stem",
    "presentation_dirs",
    "resolve_data_dir",
    "scan_stage_shards",
    "scan_upstream_stage_counts",
    "set_insight_title",
    "step5_codec",
    "summarize_corpus_funnel",
    "summarize_distribution",
    "summarize_table_quality",
    "trim_memory",
]
