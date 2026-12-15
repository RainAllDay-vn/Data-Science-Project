"""
Unit tests for the EDA notebook package — `notebooks/eda/eda_helpers/` (data
discovery + stage loaders, analysis metrics, theme + Stage 1 charts) and the
`notebooks/eda/eda.py` notebook itself (Sections 1-3).

The eda_helpers package must be importable with zero top-level side effects (no
filesystem I/O beyond ``Path.exists()`` probes, no ``google.colab`` import, no
``matplotlib`` import at module import time). These tests import the package,
exercise every helper and loader interface against synthetic fixtures, run a
headless Matplotlib chart smoke test, and verify that the notebook is readable
(no dev jargon, short def-free cells) and executes top-to-bottom in a
subprocess over a synthetic fixture.

All Stage 1 funnel statistics are computed directly from Parquet shards on
disk — the gdrive manifests are never read anywhere in `eda_helpers` or
`eda.py` (several tests plant corrupt manifest files to prove this).
"""

import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import matplotlib

matplotlib.use("Agg", force=True)

REPO_ROOT = Path(__file__).resolve().parents[1]
EDA_DIR = REPO_ROOT / "notebooks" / "eda"
EDA_PY = EDA_DIR / "eda.py"
EDA_HELPERS_INIT = EDA_DIR / "eda_helpers" / "__init__.py"


def _load_eda_helpers():
    """Import the `eda_helpers` package from notebooks/eda (zero side effects required)."""
    eda_dir = str(EDA_DIR)
    if eda_dir not in sys.path:
        sys.path.insert(0, eda_dir)
    import eda_helpers

    return eda_helpers


eda = _load_eda_helpers()


# ---------------------------------------------------------------------------
# Synthetic Parquet-shard fixtures (mirror the real stage-output layout)
# ---------------------------------------------------------------------------

EXPECTED_FUNNEL_COLUMNS = [
    "repo_stem",
    "step5_size_bytes",
    "step6_size_bytes",
    "step7_size_bytes",
    "step5_pairs",
    "step5_distinct_instances",
    "step6_pairs",
    "step6_distinct_instances",
    "step7_pairs",
    "step7_distinct_instances",
    "in_step5",
    "in_step6",
    "in_step7",
    "dropped_after_step5",
    "repo_tier",
]

PAIR_PLAIN_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("repo", pa.string()),
        ("query", pa.string()),
    ]
)

# Compact step5 codec layout (column NAMES must match; dtypes are irrelevant
# to the scanners, which only read row-group statistics + index columns).
PAIR_COMPACT_SCHEMA = pa.schema(
    [
        ("kind", pa.uint8()),
        ("str_val", pa.string()),
        ("neg_id_idxs", pa.list_(pa.int32())),
        ("neg_code_idxs", pa.list_(pa.int32())),
        ("query_idx", pa.int32()),
        ("pos_id_idx", pa.int32()),
        ("pos_code_idx", pa.int32()),
        ("neg_pool_idx", pa.int32()),
        ("repo_idx", pa.int32()),
        ("commit_idx", pa.int32()),
        ("inst_idx", pa.int32()),
    ]
)


def _plain_pairs_table(rows):
    return pa.Table.from_pylist(rows, schema=PAIR_PLAIN_SCHEMA)


def _write_synthetic_stage_shards(data_dir: Path) -> None:
    """Tiny step5/6/7 Parquet-shard corpus covering funnel edge cases.

    step5: alpha (3 pairs / 2 instances), beta (2 / 1), gamma (1 / 1) plus a
    Drive upload duplicate `gamma-pairs (1).parquet` (folded into gamma),
    `late_repo` (empty 0-row shard), and stray non-parquet artifacts.
    step6: alpha (4 / 2), beta (0 / 0); gamma and late_repo absent (dropped).
    step7: alpha (2 / 2), beta (0 / 0).
    """
    step5 = data_dir / "step5_output"
    step5.mkdir(parents=True)
    pq.write_table(
        _plain_pairs_table(
            [
                {"instance_id": "alpha-1", "repo": "alpha", "query": "q1"},
                {"instance_id": "alpha-1", "repo": "alpha", "query": "q2"},
                {"instance_id": "alpha-2", "repo": "alpha", "query": "q3"},
            ]
        ),
        step5 / "alpha-pairs.parquet",
    )
    pq.write_table(
        _plain_pairs_table(
            [
                {"instance_id": "beta-1", "repo": "beta", "query": "q1"},
                {"instance_id": "beta-1", "repo": "beta", "query": "q2"},
            ]
        ),
        step5 / "beta-pairs.parquet",
    )
    pq.write_table(
        _plain_pairs_table([{"instance_id": "gamma-1", "repo": "gamma", "query": "q1"}]),
        step5 / "gamma-pairs.parquet",
    )
    # Drive upload duplicate: folded into gamma's canonical shard counts.
    pq.write_table(
        _plain_pairs_table([{"instance_id": "gamma-1", "repo": "gamma", "query": "q1"}]),
        step5 / "gamma-pairs (1).parquet",
    )
    # Zero-pair latecomer: empty shard, dropped before step 6.
    pq.write_table(_plain_pairs_table([]), step5 / "late_repo-pairs.parquet")
    # Stray non-parquet artifacts must be ignored.
    (step5 / "revoltg_runner.zip").write_bytes(b"PK\x03\x04")
    (step5 / "repo_contrastive_mined_filtered.jsonl").write_text("{}\n")

    step6 = data_dir / "step6_output"
    step6.mkdir(parents=True)
    pq.write_table(
        _plain_pairs_table(
            [
                {"instance_id": "alpha-1", "repo": "alpha", "query": "q1"},
                {"instance_id": "alpha-1", "repo": "alpha", "query": "q2"},
                {"instance_id": "alpha-2", "repo": "alpha", "query": "q3"},
                {"instance_id": "alpha-2", "repo": "alpha", "query": "q4"},
            ]
        ),
        step6 / "alpha-mined.parquet",
    )
    pq.write_table(_plain_pairs_table([]), step6 / "beta-mined.parquet")

    step7 = data_dir / "step7_output"
    step7.mkdir(parents=True)
    pq.write_table(
        _plain_pairs_table(
            [
                {"instance_id": "alpha-1", "repo": "alpha", "query": "q1"},
                {"instance_id": "alpha-2", "repo": "alpha", "query": "q3"},
            ]
        ),
        step7 / "alpha-filtered.parquet",
    )
    pq.write_table(_plain_pairs_table([]), step7 / "beta-filtered.parquet")


def _write_corrupt_manifests(data_dir: Path) -> None:
    """Plant fake/corrupt gdrive manifest files that must NEVER be read."""
    for name in ("step5", "step6", "step7"):
        path = data_dir / f"{name}_gdrive_manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{this is not valid json!!")


def _synthetic_funnel_df():
    return pd.DataFrame(
        [
            ["alpha", 1000, 900, 800, 120, 40, 120, 40, 40, 40, True, True, True, False, "heavy"],
            ["beta", 2000, 1900, 1800, 300, 90, 300, 90, 90, 90, True, True, True, False, "heavy"],
            ["mid_repo", 1500, 1400, 1300, 20, 8, 20, 8, 8, 8, True, True, True, False, "medium"],
            ["small_repo", 800, 700, 600, 3, 1, 3, 1, 1, 1, True, True, True, False, "small"],
            ["zero_repo", 3000, 2900, 2800, 0, 0, 0, 0, 0, 0, True, True, True, False, "zero"],
            ["late_repo", 1686, 0, 0, 0, 0, 0, 0, 0, 0, True, False, False, True, "zero"],
        ],
        columns=EXPECTED_FUNNEL_COLUMNS,
    )


# ---------------------------------------------------------------------------
# Helper unit tests (metrics, tiers, summaries)
# ---------------------------------------------------------------------------


class TestNormalizeRepoStem(unittest.TestCase):
    def test_owner_slash_repo_maps_to_double_underscore(self):
        self.assertEqual(eda.normalize_repo_stem("wxWidgets/Phoenix"), "wxWidgets__Phoenix")
        self.assertEqual(eda.normalize_repo_stem("brightdata/sdk-python"), "brightdata__sdk-python")

    def test_unrelated_repos_stay_distinct(self):
        self.assertNotEqual(
            eda.normalize_repo_stem("brightdata/sdk-python"),
            eda.normalize_repo_stem("browserbase/sdk-python"),
        )

    def test_filename_with_pairs_suffix_and_extension(self):
        self.assertEqual(eda.normalize_repo_stem("wxWidgets__Phoenix-pairs.parquet"), "wxWidgets__Phoenix")

    def test_mined_filtered_task_instances_suffixes(self):
        self.assertEqual(eda.normalize_repo_stem("ray-mined.parquet"), "ray")
        self.assertEqual(eda.normalize_repo_stem("ray-filtered.parquet"), "ray")
        self.assertEqual(eda.normalize_repo_stem("ray-task-instances.parquet"), "ray")
        self.assertEqual(eda.normalize_repo_stem("ray-task-instances.jsonl"), "ray")

    def test_all_extension_stripped(self):
        self.assertEqual(eda.normalize_repo_stem("ray.all"), "ray")
        self.assertEqual(eda.normalize_repo_stem("ray.jsonl"), "ray")

    def test_path_prefix_is_stripped(self):
        self.assertEqual(eda.normalize_repo_stem("data/step5_output/ray-pairs.parquet"), "ray")

    def test_dotted_repo_key_preserved(self):
        self.assertEqual(eda.normalize_repo_stem(".github-pairs.parquet"), ".github")
        self.assertEqual(eda.normalize_repo_stem(".github"), ".github")

    def test_idempotent_on_already_normalized_stems(self):
        for raw in ["wxWidgets/Phoenix", "ray-pairs.parquet", ".github-mined.parquet"]:
            self.assertEqual(eda.normalize_repo_stem(eda.normalize_repo_stem(raw)), eda.normalize_repo_stem(raw))

    def test_empty_and_none_inputs(self):
        self.assertEqual(eda.normalize_repo_stem(""), "")
        self.assertEqual(eda.normalize_repo_stem(None), "")


class TestGiniAndTiers(unittest.TestCase):
    def test_gini_equal_values_is_zero(self):
        self.assertAlmostEqual(eda.compute_gini([1, 1, 1, 1]), 0.0, places=9)
        self.assertAlmostEqual(eda.compute_gini(np.array([5.0, 5.0, 5.0])), 0.0, places=9)

    def test_gini_maximal_single_holder(self):
        # Finite-sample ceiling for one holder among n: (n - 1) / n.
        self.assertAlmostEqual(eda.compute_gini([0, 0, 0, 10]), 0.75, places=9)
        self.assertAlmostEqual(eda.compute_gini([0.0] * 9 + [100.0]), 0.9, places=9)

    def test_gini_bounded_and_order_insensitive(self):
        vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000]
        g = eda.compute_gini(vals)
        self.assertGreater(g, 0.0)
        self.assertLess(g, 1.0)
        self.assertAlmostEqual(g, eda.compute_gini(list(reversed(vals))), places=9)

    def test_gini_degenerate_inputs(self):
        self.assertEqual(eda.compute_gini([]), 0.0)
        self.assertEqual(eda.compute_gini([0, 0, 0]), 0.0)
        self.assertEqual(eda.compute_gini(np.array([np.nan, 1.0])), 0.0)

    def test_assign_repo_tier_boundaries(self):
        expected = {
            0: "zero",
            1: "small",
            5: "small",
            6: "medium",
            30: "medium",
            31: "large",
            100: "large",
            101: "heavy",
            5000: "heavy",
        }
        for count, tier in expected.items():
            self.assertEqual(eda.assign_repo_tier(count), tier, msg=f"count={count}")

    def test_tier_labels_pair_key_with_range(self):
        labels = eda.TIER_LABELS
        self.assertEqual(labels["zero"], "zero (0)")
        self.assertEqual(labels["small"], "small (1-5)")
        self.assertEqual(labels["medium"], "medium (6-30)")
        self.assertEqual(labels["large"], "large (31-100)")
        self.assertEqual(labels["heavy"], "heavy (>100)")
        self.assertEqual(list(labels.keys()), ["zero", "small", "medium", "large", "heavy"])


class TestSummarizeDistribution(unittest.TestCase):
    def test_skewed_distribution_classical_vs_robust(self):
        values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000]
        stats = eda.summarize_distribution(values, name="skewed")
        self.assertEqual(stats["name"], "skewed")
        self.assertEqual(stats["n"], 10)
        self.assertEqual(stats["missing_n"], 0)
        self.assertGreater(stats["mean"], stats["median"])  # right-skew sensitivity
        self.assertAlmostEqual(stats["mean"], 104.5, places=9)
        self.assertAlmostEqual(stats["median"], 5.5, places=9)
        self.assertAlmostEqual(stats["mad"], 2.5, places=9)  # median(|x - 5.5|)
        self.assertAlmostEqual(stats["p90"], 108.1, places=9)
        self.assertAlmostEqual(stats["p99"], 910.81, places=9)
        # Even n: median of log1p-transformed values (log1p is applied elementwise first).
        self.assertAlmostEqual(stats["log1p_median"], (math.log1p(5) + math.log1p(6)) / 2, places=9)
        # n = 10 -> floor(5%) = 0 elements trimmed per tail, so trimmed mean == mean.
        self.assertAlmostEqual(stats["trimmed_mean_5pct"], 104.5, places=9)

    def test_trimmed_mean_5pct_drops_tail(self):
        values = list(range(1, 20)) + [10000]  # n = 20 -> floor(5%) = 1 per tail
        stats = eda.summarize_distribution(values)
        self.assertAlmostEqual(stats["trimmed_mean_5pct"], 10.5, places=9)  # mean of 2..19
        self.assertLess(stats["trimmed_mean_5pct"], stats["mean"])  # outlier sensitivity

    def test_trimmed_mean_5pct_unsorted_input(self):
        # Unsorted input must trim value-order extremes, not array-position ends.
        values = [10000] + list(reversed(range(2, 20))) + [1]
        stats = eda.summarize_distribution(values)
        self.assertAlmostEqual(stats["trimmed_mean_5pct"], 10.5, places=9)

    def test_expected_keys_present(self):
        stats = eda.summarize_distribution([1.0, 2.0, 3.0])
        for key in [
            "name",
            "n",
            "missing_n",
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
        ]:
            self.assertIn(key, stats)

    def test_simple_distribution_stats(self):
        stats = eda.summarize_distribution([1, 2, 3, 4, 5])
        self.assertAlmostEqual(stats["mean"], 3.0, places=9)
        self.assertAlmostEqual(stats["sd"], np.std([1, 2, 3, 4, 5], ddof=1), places=9)
        self.assertAlmostEqual(stats["median"], 3.0, places=9)
        self.assertAlmostEqual(stats["iqr"], 2.0, places=9)
        self.assertAlmostEqual(stats["mad"], 1.0, places=9)

    def test_empty_and_all_null_handled_safely(self):
        for bad in ([], pd.Series([np.nan, np.nan]), np.array([]), [None, None]):
            stats = eda.summarize_distribution(bad, name="empty")
            self.assertEqual(stats["n"], 0)
            self.assertIsNone(stats["mean"])
            self.assertIsNone(stats["median"])

    def test_missing_counted(self):
        stats = eda.summarize_distribution([1.0, np.nan, 3.0, None])
        self.assertEqual(stats["n"], 2)
        self.assertEqual(stats["missing_n"], 2)

    def test_single_value(self):
        stats = eda.summarize_distribution([7.0])
        self.assertEqual(stats["n"], 1)
        self.assertAlmostEqual(stats["mean"], 7.0, places=9)
        self.assertEqual(stats["sd"], 0.0)


class TestTableQualityAndBanner(unittest.TestCase):
    def test_summarize_table_quality_columns_and_values(self):
        df = pd.DataFrame(
            {
                "a": [1, 2, None, 4],
                "b": ["x", "y", "z", "z"],
            }
        )
        quality = eda.summarize_table_quality(df)
        self.assertEqual(
            list(quality.columns),
            ["column", "dtype", "non_null_count", "non_null_pct", "unique_count"],
        )
        row_a = quality.loc[quality["column"] == "a"].iloc[0]
        self.assertEqual(row_a["non_null_count"], 3)
        self.assertAlmostEqual(row_a["non_null_pct"], 75.0, places=6)
        self.assertEqual(row_a["unique_count"], 3)
        row_b = quality.loc[quality["column"] == "b"].iloc[0]
        self.assertEqual(row_b["non_null_count"], 4)
        self.assertAlmostEqual(row_b["non_null_pct"], 100.0, places=6)
        self.assertEqual(row_b["unique_count"], 3)

    def test_summarize_table_quality_respects_max_cols(self):
        df = pd.DataFrame({f"c{i}": [1, 2] for i in range(30)})
        quality = eda.summarize_table_quality(df, max_cols=10)
        self.assertEqual(len(quality), 10)

    def test_summarize_table_quality_handles_unhashable_list_and_array_columns(self):
        df = pd.DataFrame(
            {
                "lists": [[1, 2], [3], [1, 2], None],
                "arrays": [np.array([1, 2]), np.array([1, 2]), np.array([4]), None],
            }
        )
        quality = eda.summarize_table_quality(df)
        row_lists = quality.loc[quality["column"] == "lists"].iloc[0]
        self.assertEqual(row_lists["non_null_count"], 3)
        self.assertAlmostEqual(row_lists["non_null_pct"], 75.0, places=6)
        self.assertEqual(row_lists["unique_count"], 2)
        row_arrays = quality.loc[quality["column"] == "arrays"].iloc[0]
        self.assertEqual(row_arrays["non_null_count"], 3)
        self.assertEqual(row_arrays["unique_count"], 2)

    def test_format_scope_banner_full_corpus(self):
        banner = eda.format_scope_banner(
            "Stage 1 — Funnel", "repository", "N = 7,661 repos (local shards)", exact_full_corpus=True
        )
        self.assertIn("Stage 1 — Funnel", banner)
        self.assertIn("repository", banner)
        self.assertIn("N = 7,661 repos (local shards)", banner)
        self.assertIn("EXACT FULL CORPUS", banner)
        self.assertNotIn("UPSTREAM REFERENCE", banner)

    def test_format_scope_banner_partial_or_upstream(self):
        banner = eda.format_scope_banner(
            "Stage 1 — Funnel", "repository", "step5_output absent locally", exact_full_corpus=False
        )
        self.assertIn("UPSTREAM REFERENCE", banner)
        self.assertNotIn("EXACT FULL CORPUS", banner)


class TestThemeTitleAndNumberFormat(unittest.TestCase):
    def test_apply_eda_theme_sets_expected_style(self):
        eda.apply_eda_theme()
        import matplotlib.pyplot as plt

        self.assertEqual(plt.rcParams["axes.spines.top"], False)
        self.assertEqual(plt.rcParams["axes.spines.right"], False)
        self.assertEqual(plt.rcParams["savefig.dpi"], 150)
        self.assertEqual(
            [c.upper() for c in eda.COLORBLIND_PALETTE[:3]],
            ["#4C72B0", "#DD8452", "#55A868"],
        )

    def test_set_insight_title(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        try:
            eda.set_insight_title(ax, "Insight title", "source: local data shards | N = 7,661 repos | filter: none")
            self.assertIn("Insight title", ax.get_title(loc="left"))
            all_text = " ".join(t.get_text() for t in ax.texts)
            self.assertIn("source: local data shards | N = 7,661 repos | filter: none", all_text)
        finally:
            plt.close(fig)

    def test_format_compact_number(self):
        cases = {
            0: "0",
            999: "999",
            1000: "1K",
            1500: "1.5K",
            878373: "878.4K",
            211863: "211.9K",
            1234567: "1.2M",
            2500000000: "2.5B",
            -1500: "-1.5K",
            None: "0",
            float("nan"): "0",
            999.96: "1K",
            999_999: "1M",
            -0.4: "0",
            float("inf"): "inf",
        }
        for value, expected in cases.items():
            self.assertEqual(eda.format_compact_number(value), expected, msg=f"value={value}")


class TestLoadOrComputeStage(unittest.TestCase):
    def test_computes_once_then_reads_cache(self):
        calls = {"n": 0}

        def compute_fn():
            calls["n"] += 1
            return pd.DataFrame({"repo_stem": ["a", "b"], "val": [1, 2]})

        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "cache" / "stage_test.parquet"
            df1 = eda.load_or_compute_stage(cache_path, force=False, compute_fn=compute_fn)
            df2 = eda.load_or_compute_stage(cache_path, force=False, compute_fn=compute_fn)
            self.assertEqual(calls["n"], 1)
            self.assertTrue(cache_path.exists())
            pd.testing.assert_frame_equal(df1, df2)

    def test_force_recomputes(self):
        calls = {"n": 0}

        def compute_fn():
            calls["n"] += 1
            return pd.DataFrame({"v": [calls["n"]]})

        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "stage_force.parquet"
            eda.load_or_compute_stage(cache_path, force=False, compute_fn=compute_fn)
            df = eda.load_or_compute_stage(cache_path, force=True, compute_fn=compute_fn)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(df["v"].iloc[0], 2)

    def test_corrupt_cache_falls_back_to_recompute(self):
        calls = {"n": 0}

        def compute_fn():
            calls["n"] += 1
            return pd.DataFrame({"v": [1]})

        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "corrupt.parquet"
            cache_path.write_bytes(b"not-a-parquet-file")
            df = eda.load_or_compute_stage(cache_path, force=False, compute_fn=compute_fn)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(df["v"].iloc[0], 1)
            self.assertTrue(cache_path.exists())


# ---------------------------------------------------------------------------
# Shard scanners (Stage 1 funnel inputs, computed from disk — no manifests)
# ---------------------------------------------------------------------------


class TestScanStageShards(unittest.TestCase):
    def test_counts_canonical_shards_folds_duplicates_ignores_strays(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            df = eda.scan_stage_shards(data_dir, "step5")
            self.assertEqual(list(df.columns), ["repo_stem", "size_bytes", "pairs", "distinct_instances"])
            self.assertEqual(sorted(df["repo_stem"]), ["alpha", "beta", "gamma", "late_repo"])
            by_repo = df.set_index("repo_stem")
            self.assertEqual(int(by_repo.at["alpha", "pairs"]), 3)
            self.assertEqual(int(by_repo.at["alpha", "distinct_instances"]), 2)
            self.assertEqual(int(by_repo.at["beta", "pairs"]), 2)
            self.assertEqual(int(by_repo.at["beta", "distinct_instances"]), 1)
            # Drive duplicate copy is skipped when the canonical shard exists:
            # gamma reports ONLY the canonical shard's counts, never a sum.
            self.assertEqual(int(by_repo.at["gamma", "pairs"]), 1)
            self.assertEqual(int(by_repo.at["gamma", "distinct_instances"]), 1)
            self.assertGreater(int(by_repo.at["alpha", "size_bytes"]), 0)
            # Empty 0-row shard reports zeros, not NaN.
            self.assertEqual(int(by_repo.at["late_repo", "pairs"]), 0)
            self.assertEqual(int(by_repo.at["late_repo", "distinct_instances"]), 0)

    def test_step6_step7_scans(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            df6 = eda.scan_stage_shards(data_dir, "step6")
            self.assertEqual(sorted(df6["repo_stem"]), ["alpha", "beta"])
            by6 = df6.set_index("repo_stem")
            self.assertEqual(int(by6.at["alpha", "pairs"]), 4)
            self.assertEqual(int(by6.at["alpha", "distinct_instances"]), 2)
            self.assertEqual(int(by6.at["beta", "pairs"]), 0)
            df7 = eda.scan_stage_shards(data_dir, "step7")
            by7 = df7.set_index("repo_stem")
            self.assertEqual(int(by7.at["alpha", "pairs"]), 2)
            self.assertEqual(int(by7.at["alpha", "distinct_instances"]), 2)

    def test_missing_stage_dir_returns_empty_frame(self):
        with tempfile.TemporaryDirectory() as td:
            df = eda.scan_stage_shards(Path(td), "step7")
            self.assertTrue(df.empty)
            self.assertEqual(list(df.columns), ["repo_stem", "size_bytes", "pairs", "distinct_instances"])

    def test_unknown_stage_raises(self):
        with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
            eda.scan_stage_shards(Path(td), "step4")

    def test_scan_accepts_max_ram_mb(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            df = eda.scan_stage_shards(data_dir, "step5", max_ram_mb=1536)
            self.assertEqual(sorted(df["repo_stem"]), ["alpha", "beta", "gamma", "late_repo"])

    def test_compact_codec_shard_pair_counts(self):
        from src.process.helpers.step5_codec import encode_pairs_file
        from src.process.step5_get_train_by_repo import PAIRS_SCHEMA

        with tempfile.TemporaryDirectory() as td:
            rows = [
                {"query": "q1", "positive_id": "a.py/f1", "positive_code": "def p1(): pass",
                 "negative_ids": ["b.py/g1"], "negative_codes": ["def g(): pass"],
                 "repo": "org/repo", "base_commit": "c1", "instance_id": "org__repo-1"},
                {"query": "q2", "positive_id": "a.py/f2", "positive_code": "def p2(): pass",
                 "negative_ids": ["b.py/g2"], "negative_codes": ["def g2(): pass"],
                 "repo": "org/repo", "base_commit": "c2", "instance_id": "org__repo-2"},
                {"query": "q3", "positive_id": "a.py/f3", "positive_code": "def p3(): pass",
                 "negative_ids": ["b.py/g3"], "negative_codes": ["def g3(): pass"],
                 "repo": "org/repo", "base_commit": "c2", "instance_id": "org__repo-2"},
            ]
            raw = Path(td) / "raw-pairs.parquet"
            pq.write_table(pa.Table.from_pylist(rows, schema=PAIRS_SCHEMA), raw)
            compact = Path(td) / "compact-pairs.parquet"
            encode_pairs_file(str(raw), str(compact))
            stats = eda.loaders._count_shard_pairs(compact)
            self.assertEqual(stats, (3, 2))  # 3 pair rows, 2 distinct instances

    def test_mixed_kind_row_group_counts_pair_rows(self):
        with tempfile.TemporaryDirectory() as td:
            shard = Path(td) / "mixed-pairs.parquet"
            rows = [
                {"kind": 0, "str_val": "inst-a", "neg_id_idxs": None, "neg_code_idxs": None,
                 "query_idx": None, "pos_id_idx": None, "pos_code_idx": None, "neg_pool_idx": None,
                 "repo_idx": None, "commit_idx": None, "inst_idx": None},
                {"kind": 1, "str_val": None, "neg_id_idxs": [1, 2], "neg_code_idxs": [3],
                 "query_idx": None, "pos_id_idx": None, "pos_code_idx": None, "neg_pool_idx": None,
                 "repo_idx": None, "commit_idx": None, "inst_idx": None},
                {"kind": 2, "str_val": None, "neg_id_idxs": None, "neg_code_idxs": None,
                 "query_idx": 5, "pos_id_idx": 6, "pos_code_idx": 7, "neg_pool_idx": 0,
                 "repo_idx": 8, "commit_idx": 9, "inst_idx": 0},
            ]
            pq.write_table(pa.Table.from_pylist(rows, schema=PAIR_COMPACT_SCHEMA), shard)
            stats = eda.loaders._count_shard_pairs(shard)
            self.assertEqual(stats, (1, 1))  # 1 pair row with inst_idx=0


class TestScanUpstreamStageCounts(unittest.TestCase):
    def _fixtures(self, d: Path) -> None:
        s1 = d / "step1_output"
        s1.mkdir(parents=True)
        (s1 / "pypi_rankings.jsonl").write_text(
            json.dumps({"rank": 0, "name": "a"}) + "\n" + json.dumps({"rank": 1, "name": "b"}) + "\n"
        )
        s2 = d / "step2_output"
        s2.mkdir(parents=True)
        (s2 / "valid_top_pypi_gitrepos.jsonl").write_text(json.dumps(["o/r1", "o/r2", "o/r3"]))
        tasks = d / "step3_output" / "tasks"
        tasks.mkdir(parents=True)
        pq.write_table(
            pa.table({"instance_id": ["i1", "i2", "i3", "i4"]}), tasks / "a-task-instances.parquet"
        )
        pq.write_table(
            pa.table({"instance_id": ["i5", "i6"]}), tasks / ".github-task-instances.parquet"
        )
        prs = d / "step3_output" / "prs"
        prs.mkdir(parents=True)
        pq.write_table(pa.table({"number": [1, 2, 3, 4, 5]}), prs / "a-prs.parquet")
        part_dir_a = d / "step4_output" / "tasks" / "o" / "r1"
        part_dir_b = d / "step4_output" / "tasks" / "o" / "r2"
        part_dir_a.mkdir(parents=True)
        part_dir_b.mkdir(parents=True)
        pq.write_table(pa.table({"instance_id": ["i1", "i2"]}), part_dir_a / "part-000000.parquet")
        pq.write_table(pa.table({"instance_id": ["i3"]}), part_dir_b / "part-000000.parquet")
        pq.write_table(pa.table({"instance_id": ["i4", "i5"]}), part_dir_b / "part-000001.parquet")

    def test_counts_every_upstream_stage(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._fixtures(d)
            df = eda.scan_upstream_stage_counts(d)
            self.assertEqual(list(df.columns), ["stage", "metric", "value"])
            got = {(row.stage, row.metric): int(row.value) for row in df.itertuples()}
            self.assertEqual(got[("step1", "packages ranked")], 2)
            self.assertEqual(got[("step2", "valid github repos")], 3)
            self.assertEqual(got[("step3", "task-instance shards")], 2)
            self.assertEqual(got[("step3", "task-instance rows")], 6)
            self.assertEqual(got[("step3", "PR shards")], 1)
            self.assertEqual(got[("step3", "PR rows")], 5)
            self.assertEqual(got[("step4", "repos with task instances")], 2)
            self.assertEqual(got[("step4", "task-instance rows")], 5)

    def test_missing_dirs_yield_empty_frame(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            df = eda.scan_upstream_stage_counts(Path(td))
            self.assertTrue(df.empty)
            self.assertEqual(list(df.columns), ["stage", "metric", "value"])


class TestMemoryCap(unittest.TestCase):
    """Strict RAM-cap helpers (`eda_helpers/memory.py`) and streaming enforcement."""

    def setUp(self):
        self._saved_env = os.environ.pop("EDA_MAX_RAM_MB", None)
        self._saved_cap = eda.memory._active_cap_mb
        eda.memory._active_cap_mb = None  # isolate from configure_memory_cap in other tests

    def tearDown(self):
        eda.memory._active_cap_mb = self._saved_cap
        if self._saved_env is None:
            os.environ.pop("EDA_MAX_RAM_MB", None)
        else:
            os.environ["EDA_MAX_RAM_MB"] = self._saved_env

    def test_memory_budget_exceeded_is_memory_error(self):
        self.assertTrue(issubclass(eda.memory.MemoryBudgetExceeded, MemoryError))

    def test_get_active_ram_cap_mb_env_override_and_validation(self):
        self.assertEqual(eda.memory.get_active_ram_cap_mb(), eda.memory.DEFAULT_MAX_RAM_MB)
        os.environ["EDA_MAX_RAM_MB"] = "2048"
        self.assertEqual(eda.memory.get_active_ram_cap_mb(), 2048)
        self.assertEqual(eda.memory.get_active_ram_cap_mb(512), 512)  # explicit arg wins
        for bad in ("0", "-5", "not-a-number"):
            os.environ["EDA_MAX_RAM_MB"] = bad
            with self.assertRaises(ValueError):
                eda.memory.get_active_ram_cap_mb()
        with self.assertRaises(ValueError):
            eda.memory.get_active_ram_cap_mb(0)

    def test_get_process_rss_mb_positive_and_plausible(self):
        rss = eda.memory.get_process_rss_mb()
        self.assertGreater(rss, 0.0)
        self.assertLess(rss, 64 * 1024)  # a pytest process stays far below 64 GiB

    def test_configure_memory_cap_caps_pyarrow_threads_and_returns_cap(self):
        import pyarrow as pa

        cap = eda.memory.configure_memory_cap(1536)
        self.assertEqual(cap, 1536)
        self.assertEqual(eda.memory.get_active_ram_cap_mb(), 1536)
        self.assertLessEqual(pa.cpu_count(), 2)
        self.assertLessEqual(pa.io_thread_count(), 2)

    def test_configure_memory_cap_reads_env_when_no_arg(self):
        os.environ["EDA_MAX_RAM_MB"] = "1024"
        self.assertEqual(eda.memory.configure_memory_cap(), 1024)

    def test_check_ram_budget_raises_when_cap_below_live_rss(self):
        rss = eda.memory.get_process_rss_mb()
        with self.assertRaises(eda.memory.MemoryBudgetExceeded):
            eda.memory.check_ram_budget(max_ram_mb=max(1, int(rss) // 2), context="unit test")
        # Generous cap must never raise and must return the live RSS.
        self.assertGreater(eda.memory.check_ram_budget(max_ram_mb=max(64, int(rss * 10))), 0.0)

    def test_scan_stage_shards_skips_duplicate_copies_instead_of_summing(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            df = eda.scan_stage_shards(data_dir, "step5")
            by_repo = df.set_index("repo_stem")
            # gamma canonical shard holds 1 pair / 1 instance; the ` (1)` Drive
            # copy must be ignored, never summed onto the canonical counts.
            self.assertEqual(int(by_repo.at["gamma", "pairs"]), 1)
            self.assertEqual(int(by_repo.at["gamma", "distinct_instances"]), 1)

    def test_scan_stage_shards_falls_back_to_one_duplicate_when_canonical_missing(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            (data_dir / "step5_output" / "gamma-pairs.parquet").unlink()
            df = eda.scan_stage_shards(data_dir, "step5")
            by_repo = df.set_index("repo_stem")
            self.assertEqual(int(by_repo.at["gamma", "pairs"]), 1)
            self.assertEqual(int(by_repo.at["gamma", "distinct_instances"]), 1)

    def test_load_stage_data_raises_memory_budget_exceeded_with_tiny_cap(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            for stage in ("step5", "step6", "step7"):
                with self.assertRaises(eda.memory.MemoryBudgetExceeded):
                    eda.load_stage_data(data_dir, stage, max_ram_mb=1)

    def test_load_stage_data_honors_env_cap_when_arg_missing(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            os.environ["EDA_MAX_RAM_MB"] = "1"
            try:
                with self.assertRaises(eda.memory.MemoryBudgetExceeded):
                    eda.load_stage_data(data_dir, "step6")
            finally:
                os.environ.pop("EDA_MAX_RAM_MB", None)


# ---------------------------------------------------------------------------
# Stage 1 funnel & summary (data-driven; manifests never read)
# ---------------------------------------------------------------------------


class TestBuildStage1Funnel(unittest.TestCase):
    def test_build_from_synthetic_shard_files(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            _write_corrupt_manifests(data_dir)

            df, summary = eda.build_stage1_repo_funnel(data_dir=data_dir)

            self.assertEqual(list(df.columns), EXPECTED_FUNNEL_COLUMNS)
            self.assertEqual(len(df), 4)  # union of shard stems
            by_repo = df.set_index("repo_stem")
            alpha = by_repo.loc["alpha"]
            self.assertTrue(alpha["in_step5"] and alpha["in_step6"] and alpha["in_step7"])
            self.assertFalse(alpha["dropped_after_step5"])
            self.assertEqual(int(alpha["step5_pairs"]), 3)
            self.assertEqual(int(alpha["step6_pairs"]), 4)
            self.assertEqual(int(alpha["step7_pairs"]), 2)
            self.assertEqual(alpha["repo_tier"], "small")  # tier from step6_pairs (4)
            beta = by_repo.loc["beta"]
            self.assertTrue(beta["in_step6"])  # shard exists even though 0 pairs
            self.assertFalse(beta["dropped_after_step5"])
            self.assertEqual(beta["repo_tier"], "zero")
            gamma = by_repo.loc["gamma"]
            self.assertTrue(gamma["in_step5"])
            self.assertFalse(gamma["in_step6"])
            self.assertFalse(gamma["in_step7"])
            self.assertTrue(gamma["dropped_after_step5"])
            self.assertEqual(int(gamma["step6_pairs"]), 0)
            late = by_repo.loc["late_repo"]
            self.assertTrue(late["in_step5"])
            self.assertFalse(late["in_step6"])
            self.assertTrue(late["dropped_after_step5"])
            self.assertEqual(int(late["step5_pairs"]), 0)

            self.assertEqual(summary["step5"]["shards"], 4)
            self.assertEqual(summary["step5"]["repos_with_pairs"], 3)
            self.assertEqual(summary["step5"]["total_pairs"], 6)  # gamma dup skipped
            self.assertEqual(summary["step5"]["total_distinct_instances"], 4)
            self.assertEqual(summary["step6"]["shards"], 2)
            self.assertEqual(summary["step6"]["total_pairs"], 4)
            self.assertEqual(summary["step6"]["total_distinct_instances"], 2)
            self.assertEqual(summary["step7"]["shards"], 2)
            self.assertEqual(summary["step7"]["total_pairs"], 2)
            att = summary["attrition"]
            self.assertEqual(att["repos_dropped_step5_to_step6"], 2)
            self.assertEqual(att["repos_dropped_step5_to_step6_names"], ["gamma", "late_repo"])
            self.assertEqual(att["repos_lost_step6_to_step7"], 0)
            self.assertEqual(att["pair_retention_pct_step6_to_step7"], 50.0)
            self.assertEqual(att["instance_retention_pct_step6_to_step7"], 100.0)

    def test_missing_stage_dirs_raise_file_not_found(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                eda.build_stage1_repo_funnel(data_dir=Path(td))

    def test_partial_data_dir_is_missing_safe(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            (data_dir / "step5_output").mkdir(parents=True)
            pq.write_table(
                _plain_pairs_table([{"instance_id": "i1", "repo": "r", "query": "q"}]),
                data_dir / "step5_output" / "alpha-pairs.parquet",
            )
            df, summary = eda.build_stage1_repo_funnel(data_dir=data_dir)
            self.assertEqual(len(df), 1)
            self.assertEqual(summary["step5"]["total_pairs"], 1)
            self.assertEqual(summary["step6"]["shards"], 0)
            self.assertEqual(summary["step7"]["shards"], 0)

    def test_no_cache_dir_writes_no_cache(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            eda.build_stage1_repo_funnel(data_dir=data_dir)
            self.assertFalse((data_dir / "eda_cache").exists())

    def test_cache_dir_reuses_funnel_without_rescan_and_force_rebuilds(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            cache_dir = Path(td) / "cache"
            df1, _ = eda.build_stage1_repo_funnel(data_dir, cache_dir=cache_dir)
            self.assertTrue((cache_dir / "stage1_repo_funnel.parquet").exists())
            pq.write_table(
                _plain_pairs_table([{"instance_id": "delta-1", "repo": "delta", "query": "q"}]),
                data_dir / "step5_output" / "delta-pairs.parquet",
            )
            df2, _ = eda.build_stage1_repo_funnel(data_dir, cache_dir=cache_dir)
            self.assertEqual(len(df2), len(df1))  # served from cache
            self.assertNotIn("delta", set(df2["repo_stem"]))
            df3, summary3 = eda.build_stage1_repo_funnel(data_dir, cache_dir=cache_dir, force=True)
            self.assertIn("delta", set(df3["repo_stem"]))
            self.assertEqual(summary3["step5"]["shards"], 5)

    def test_summary_table_contains_no_manifest_wording(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            _write_corrupt_manifests(data_dir)
            _, summary = eda.build_stage1_repo_funnel(data_dir)
            table = eda.format_corpus_summary_table(summary)
            self.assertEqual(list(table.columns), ["stage", "metric", "value"])
            blob = " ".join(str(cell) for cell in table.to_numpy().ravel())
            self.assertNotIn("manifest", blob.lower())


class TestSummarizeCorpusFunnel(unittest.TestCase):
    def setUp(self):
        self.summary = eda.summarize_corpus_funnel(_synthetic_funnel_df())

    def test_per_stage_counts(self):
        self.assertEqual(self.summary["step5"]["shards"], 6)
        self.assertEqual(self.summary["step5"]["repos_with_pairs"], 4)
        self.assertEqual(self.summary["step5"]["repos_zero_pairs"], 2)
        self.assertEqual(self.summary["step5"]["total_pairs"], 443)
        self.assertEqual(self.summary["step5"]["total_distinct_instances"], 139)
        self.assertEqual(self.summary["step6"]["shards"], 5)
        self.assertEqual(self.summary["step6"]["repos_with_pairs"], 4)
        self.assertEqual(self.summary["step6"]["total_pairs"], 443)
        self.assertEqual(self.summary["step7"]["shards"], 5)
        self.assertEqual(self.summary["step7"]["total_pairs"], 139)

    def test_attrition_and_retention(self):
        att = self.summary["attrition"]
        self.assertEqual(att["repos_dropped_step5_to_step6"], 1)
        self.assertEqual(att["repos_dropped_step5_to_step6_names"], ["late_repo"])
        self.assertEqual(att["repos_lost_step6_to_step7"], 0)
        self.assertEqual(att["pair_retention_pct_step6_to_step7"], round(100.0 * 139 / 443, 1))
        self.assertEqual(att["instance_retention_pct_step6_to_step7"], 100.0)

    def test_zero_denominators_are_safe(self):
        empty = eda.summarize_corpus_funnel(pd.DataFrame(columns=EXPECTED_FUNNEL_COLUMNS))
        self.assertEqual(empty["step5"]["total_pairs"], 0)
        att = empty["attrition"]
        self.assertEqual(att["pair_retention_pct_step6_to_step7"], 0.0)
        self.assertEqual(att["instance_retention_pct_step6_to_step7"], 0.0)

    def test_upstream_counts_included_when_supplied(self):
        upstream = pd.DataFrame(
            [
                {"stage": "step1", "metric": "packages ranked", "value": 11000},
                {"stage": "step2", "metric": "valid github repos", "value": 7766},
            ]
        )
        summary = eda.summarize_corpus_funnel(_synthetic_funnel_df(), upstream)
        self.assertEqual(len(summary["upstream"]), 2)
        table = eda.format_corpus_summary_table(summary)
        blob = " ".join(str(cell) for cell in table.to_numpy().ravel())
        self.assertIn("packages ranked", blob)
        self.assertIn(11000, set(table["value"].tolist()))
        self.assertNotIn("manifest", blob.lower())


class TestRealDataFunnel(unittest.TestCase):
    """Exact funnel counts against the real local corpus.

    Empirical totals verified by execution over `data/` (Dec 2026):
    step5 7,661 shards / 893,467 pairs / 131,895 distinct instances;
    step6 7,654 / 890,725 / 131,887; step7 7,654 / 214,489 / 93,755.
    (Ten ` (1).parquet` Drive duplicate copies totalling 644 pairs / +83
    instances existed when the first scan was authored but were removed from
    `data/step5_output` mid-task; the scanner folds such duplicates into their
    canonical shard when present, so both corpus states are handled.)
    """

    def test_real_corpus_funnel_counts(self):
        data_dir = REPO_ROOT / "data"
        if not (data_dir / "step5_output").exists():
            self.skipTest("real step5_output not available locally")
        df, summary = eda.build_stage1_repo_funnel(data_dir)
        self.assertEqual(len(df), 7661)
        s5, s6, s7 = summary["step5"], summary["step6"], summary["step7"]
        self.assertEqual(s5["shards"], 7661)
        self.assertEqual(s5["total_pairs"], 893467)
        self.assertEqual(s5["total_distinct_instances"], 131895)
        self.assertEqual(s5["repos_with_pairs"], 4548)
        self.assertEqual(s6["shards"], 7654)
        self.assertEqual(s6["total_pairs"], 890725)
        self.assertEqual(s6["total_distinct_instances"], 131887)
        self.assertEqual(s6["repos_with_pairs"], 4548)
        self.assertEqual(s7["shards"], 7654)
        self.assertEqual(s7["total_pairs"], 214489)
        self.assertEqual(s7["total_distinct_instances"], 93755)
        self.assertEqual(s7["repos_with_pairs"], 4323)
        att = summary["attrition"]
        self.assertEqual(att["repos_dropped_step5_to_step6"], 7)
        self.assertEqual(
            set(att["repos_dropped_step5_to_step6_names"]),
            {"ripgrep", "scalar", "sccache", "sentry-cli", "strict-kwargs", "typos", "zizmor"},
        )
        self.assertEqual(att["repos_lost_step6_to_step7"], 0)
        self.assertEqual(att["pair_retention_pct_step6_to_step7"], 24.1)
        self.assertEqual(att["instance_retention_pct_step6_to_step7"], 71.1)


class TestStage1ChartsSmoke(unittest.TestCase):
    def test_make_stage1_charts_writes_three_non_empty_pngs(self):
        import matplotlib.pyplot as plt

        funnel_df = _synthetic_funnel_df()
        summary = eda.summarize_corpus_funnel(funnel_df)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            paths = eda.make_stage1_charts(funnel_df, summary, out_dir)
            self.assertEqual(len(paths), 3)
            names = {p.name for p in paths}
            self.assertTrue(any("1a" in n for n in names))
            self.assertTrue(any("1b" in n for n in names))
            self.assertTrue(any("1c" in n for n in names))
            for p in paths:
                self.assertTrue(p.exists(), msg=f"missing {p}")
                self.assertGreater(p.stat().st_size, 0, msg=f"empty {p}")
        plt.close("all")

    def test_chart_source_lines_have_no_manifest_attribution(self):
        import matplotlib.pyplot as plt

        source = eda.charts.chart_source_line(n_repos=7661)
        self.assertIn("local", source.lower())
        self.assertNotIn("manifest", source.lower())
        self.assertNotIn("parquet", source.lower())
        self.assertIn("7,661", source)
        plt.close("all")

    def test_set_insight_title_sits_strictly_above_subtitle(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        try:
            ax.bar([0, 1], [1, 2], color=eda.COLORBLIND_PALETTE[0])
            ax.set_ylim(bottom=0)
            eda.set_insight_title(
                ax,
                "1a — Corpus Funnel: Pairs & Distinct Instances",
                "Filtering retains 24.1% of pairs (N = 7,661 repos)",
            )
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            title_text = getattr(ax, "_left_title", None)
            if title_text is None or not title_text.get_text():
                title_text = ax.title
            subtitle_text = next(
                t for t in ax.texts if t.get_text().startswith("Filtering retains")
            )
            title_bbox = title_text.get_window_extent(renderer)
            sub_bbox = subtitle_text.get_window_extent(renderer)
            self.assertGreater(
                title_bbox.y0,
                sub_bbox.y1,
                msg=(
                    f"title bbox bottom ({title_bbox.y0:.2f}) must sit strictly "
                    f"above subtitle bbox top ({sub_bbox.y1:.2f})"
                ),
            )
        finally:
            plt.close(fig)

    def test_headless_figure_smoke_with_theme_and_title(self):
        import matplotlib.pyplot as plt

        eda.apply_eda_theme()
        fig, ax = plt.subplots(figsize=(6, 4))
        try:
            ax.bar(["a", "b"], [1, 2], color=eda.COLORBLIND_PALETTE[0])
            ax.set_ylim(bottom=0)  # zero-based bar baseline
            eda.set_insight_title(ax, "Smoke chart", "headless Agg | N = 2 bars")
            with tempfile.TemporaryDirectory() as td:
                png = Path(td) / "smoke.png"
                fig.savefig(png, dpi=150, bbox_inches="tight")
                self.assertGreater(png.stat().st_size, 0)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# Import-safety, data-dir resolution, and stage loaders
# ---------------------------------------------------------------------------


class TestZeroSideEffectImport(unittest.TestCase):
    def test_import_has_no_io_and_no_colab(self):
        import subprocess, tempfile, os
        with tempfile.TemporaryDirectory() as td:
            probe = (
                "import sys, json, os;"
                "os.chdir(%r);"
                "sys.path.insert(0, %r);"
                "import eda_helpers;"
                "print(json.dumps({"
                "'colab': any(k.startswith('google.colab') for k in sys.modules),"
                "'matplotlib': 'matplotlib' in sys.modules}))"
                % (td, str(EDA_DIR))
            )
            r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('"colab": false', r.stdout)
            self.assertIn('"matplotlib": false', r.stdout)
            self.assertFalse((Path(td) / "eda_cache").exists())
            self.assertTrue(EDA_HELPERS_INIT.exists())


class TestResolveDataDirOrder(unittest.TestCase):
    def _call(self, monkeypatch_env, chdir):
        import os, importlib
        saved_sys_path = list(sys.path)
        for key in ("DATA_DIR", "DS_DATA_DIR"):
            os.environ.pop(key, None)
        os.environ.update(monkeypatch_env)
        try:
            os.chdir(chdir)
            importlib.reload(eda.loaders)  # re-runs resolve_data_dir() at module level
            importlib.reload(eda)  # re-exports the recomputed DATA_DIR
            return eda.DATA_DIR
        finally:
            sys.path[:] = saved_sys_path
            for key in ("DATA_DIR", "DS_DATA_DIR"):
                os.environ.pop(key, None)
            os.chdir(REPO_ROOT)

    def test_env_and_fallback_order(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(self._call({"DATA_DIR": "/tmp/envdir"}, td), Path("/tmp/envdir"))
            self.assertEqual(self._call({"DS_DATA_DIR": "/tmp/dsdir"}, td), Path("/tmp/dsdir"))
            (Path(td) / "data").mkdir()
            self.assertEqual(self._call({}, td), Path(td) / "data")
            self.assertEqual(self._call({}, REPO_ROOT / "tests"), REPO_ROOT / "data")  # local ./data exists


class TestLoadStageStep1Step2(unittest.TestCase):
    def _fixtures(self, d):
        (d / "step1_output").mkdir(parents=True)
        recs = [
            {"rank": 0, "name": "pkg-a", "url": "https://pypi.org/project/pkg-a", "github": "https://github.com/alpha/beta", "stars": 10, "pulls": 1},
            {"rank": 1, "name": "pkg-b", "url": "https://pypi.org/project/pkg-b", "github": None, "stars": None, "pulls": None},
        ]
        with open(d / "step1_output" / "pypi_rankings.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        (d / "step2_output").mkdir(parents=True)
        # real file is written via json.dump(repo_names, f, indent=2) — a line-delimited
        # reader sees 4 garbage lines; the loader must parse ONE array
        (d / "step2_output" / "valid_top_pypi_gitrepos.jsonl").write_text(
            json.dumps(["alpha/beta", "gamma/delta"], indent=2))

    def test_step1_fields_and_unfiltered_by_repos(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            df = eda.load_stage_data(Path(td), "step1", repos=["alpha/beta"])
            self.assertEqual(list(df.columns), ["rank", "name", "url", "github", "stars", "pulls"])
            self.assertEqual(len(df), 2)  # step1 returned UNFILTERED

    def test_step2_array_not_jsonl(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            df = eda.load_stage_data(Path(td), "step2")
            self.assertEqual(len(df), 2)                      # single JSON array, not 2 lines->records crash
            self.assertEqual(sorted(df["owner_repo"]), ["alpha/beta", "gamma/delta"])
            sub = eda.load_stage_data(Path(td), "step2", repos="alpha/beta")  # str repos accepted
            self.assertEqual(list(sub["owner_repo"]), ["alpha/beta"])


class TestLoadStageStep3Step4(unittest.TestCase):
    def _fixtures(self, d):
        t = d / "step3_output" / "tasks"; t.mkdir(parents=True)
        (t / "alpha-task-instances.jsonl").write_text(json.dumps(
            {"instance_id": "i1", "problem_statement": "x" * 60, "hints_text": "", "patch": "", "test_patch": "tp"}) + "\n")
        p4 = d / "step4_output"; p4.mkdir(parents=True)
        (p4 / "alpha-task-instances.jsonl").write_text(json.dumps(
            {"instance_id": "i1", "payload_json": json.dumps({"problem_statement": "y" * 60, "patch": "p"})}) + "\n")

    def test_step4_test_patch_normalized(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            df = eda.load_stage_data(Path(td), "step4", repos=["alpha"])
            self.assertEqual(len(df), 1)
            self.assertIn("test_patch", df.columns)
            self.assertTrue(pd.isna(df["test_patch"].iloc[0]))  # None/NaN, no KeyError

    def test_step3_parquet_shards_loaded(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tasks = d / "step3_output" / "tasks"
            tasks.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "repo": ["alpha"],
                        "pull_number": [1],
                        "instance_id": ["i1"],
                        "base_commit": ["c1"],
                        "patch": ["p"],
                        "test_patch": ["tp"],
                        "problem_statement": ["s" * 60],
                    }
                ),
                tasks / "alpha-task-instances.parquet",
            )
            prs = d / "step3_output" / "prs"
            prs.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "owner": ["alpha"],
                        "repo": ["alpha"],
                        "number": [7],
                        "item": [{"title": "t"}],
                        "resolved_issues": [[]],
                    }
                ),
                prs / "alpha-prs.parquet",
            )
            df = eda.load_stage_data(d, "step3", repos=["alpha"])
            self.assertEqual(len(df), 2)
            self.assertEqual(set(df["repo_stem"]), {"alpha"})
            self.assertIn("instance_id", df.columns)
            self.assertIn("pull_number", df.columns)
            sub = eda.load_stage_data(d, "step3", repos=["other__repo"])
            self.assertTrue(sub.empty)

    def test_step4_nested_tasks_parquet_layout(self):
        import pyarrow as pa, pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            owner, repo = "octocat", "widgets"
            stem = f"{owner}__{repo}"
            part_dir = d / "step4_output" / "tasks" / owner / repo
            part_dir.mkdir(parents=True)
            rows = [
                {"instance_id": f"{stem}-1", "pull_number": 1,
                 "payload_json": json.dumps({"problem_statement": "z" * 60, "patch": "p1"})},
                {"instance_id": f"{stem}-2", "pull_number": 2,
                 "payload_json": json.dumps({"problem_statement": "w" * 60, "patch": "p2", "test_patch": "tp2"})},
            ]
            pq.write_table(pa.Table.from_pylist(rows), part_dir / "part-000000.parquet")
            df = eda.load_stage_data(d, "step4", repos=[stem])
            self.assertEqual(len(df), 2)
            self.assertEqual(set(df["repo_stem"]), {stem})
            self.assertIn("test_patch", df.columns)
            self.assertIn("problem_statement", df.columns)
            self.assertEqual(list(df["patch"]), ["p1", "p2"])
            self.assertTrue(pd.isna(df["test_patch"].iloc[0]))
            self.assertEqual(df["test_patch"].iloc[1], "tp2")
            other = eda.load_stage_data(d, "step4", repos=["other__repo"])
            self.assertTrue(other.empty)

    def test_step4_flat_parquet_shard(self):
        import pyarrow as pa, pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shard = d / "step4_output" / "octocat__widgets-task-instances.parquet"
            shard.parent.mkdir(parents=True)
            rows = [{"repo": "octocat/widgets", "instance_id": "r-1", "pull_number": 7,
                     "patch": "p1", "problem_statement": "q" * 60, "test_patch": "tp1"}]
            pq.write_table(pa.Table.from_pylist(rows), shard)
            df = eda.load_stage_data(d, "step4", repos=["octocat/widgets"])
            self.assertEqual(len(df), 1)
            self.assertEqual(df["repo_stem"].iloc[0], "octocat__widgets")
            self.assertEqual(df["instance_id"].iloc[0], "r-1")
            self.assertEqual(df["test_patch"].iloc[0], "tp1")


class TestScalarFirstStep6Step7(unittest.TestCase):
    def _fixtures(self, d):
        import pyarrow as pa, pyarrow.parquet as pq
        out = d / "step7_output"; out.mkdir(parents=True)
        nested = pa.array([["n1", "n2"], None, []], type=pa.large_list(pa.large_string()))
        tbl = pa.table({"instance_id": pa.array(["a", "b", "c"]), "rank": pa.array([1, 2, 3]),
                        "negative_codes": nested})
        pq.write_table(tbl, out / "alpha-filtered.parquet")

    def test_default_load_avoids_large_list_read(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            df = eda.load_stage_data(Path(td), "step7", repos=["alpha"])
            self.assertEqual(list(df["instance_id"]), ["a", "b", "c"])
            self.assertNotIn("negative_codes", df.columns)

    def test_opt_in_nested_read(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            df = eda.load_stage_data(Path(td), "step7", repos=["alpha"], include_nested=True)
            self.assertEqual(df["negative_codes"].iloc[0], ["n1", "n2"])

    def test_nested_column_without_opt_in_raises(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            with self.assertRaises(ValueError):
                eda.load_stage_data(Path(td), "step7", repos=["alpha"], columns=["negative_codes"])


class TestStep5Decode(unittest.TestCase):
    def _fixtures(self, d):
        import pyarrow as pa, pyarrow.parquet as pq
        from src.process.helpers.step5_codec import encode_pairs_file
        from src.process.step5_get_train_by_repo import PAIRS_SCHEMA
        rows = [{"query": "q1", "positive_id": "a.py/f1", "positive_code": "def pos(): pass",
                 "negative_ids": ["b.py/g1"], "negative_codes": ["def g(): pass"],
                 "repo": "org/repo", "base_commit": "c1", "instance_id": "org__repo-1"}]
        raw = d / "raw-pairs.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=PAIRS_SCHEMA), raw)
        out = d / "step5_output"; out.mkdir(parents=True)
        encode_pairs_file(str(raw), str(out / "alpha-pairs.parquet"))

    def test_fallback_decodes_compact_fixture(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            df = eda.decode_step5_compact_fallback(Path(td) / "step5_output" / "alpha-pairs.parquet")
            self.assertEqual(df["positive_id"].iloc[0], "a.py/f1")
            self.assertEqual(list(df["negative_ids"].iloc[0]), ["b.py/g1"])

    def test_loader_uses_fallback_when_codec_unavailable(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            saved = eda.loaders.step5_codec
            eda.loaders.step5_codec = None
            try:
                df = eda.load_stage_data(Path(td), "step5", repos=["alpha"])
                self.assertEqual(df["positive_id"].iloc[0], "a.py/f1")
            finally:
                eda.loaders.step5_codec = saved


# ---------------------------------------------------------------------------
# Presentation helpers (rendered notebook tables + representative sample)
# ---------------------------------------------------------------------------


def _presentation_funnel_df():
    return pd.DataFrame(
        [
            ["org__alpha", 0, 0, 0, 120, 40, 120, 40, 60, 40, True, True, True, False, "heavy"],
            ["beta", 0, 0, 0, 0, 0, 0, 0, 0, 0, True, True, True, True, "zero"],
            ["gamma", 100, 0, 0, 0, 0, 0, 0, 0, 0, True, False, False, True, "zero"],
            ["delta", 0, 0, 0, 3, 1, 3, 1, 1, 1, True, True, True, False, "small"],
        ],
        columns=EXPECTED_FUNNEL_COLUMNS,
    )


def _sample_training_df():
    return pd.DataFrame(
        {
            "instance_id": ["i1", "i2", None],
            "repo": ["org/alpha", "org/alpha", "org/alpha"],
            "base_commit": ["abc", "def", "ghi"],
            "query": [
                "Fix the broken parser when handling empty input files gracefully",
                "Add caching",
                "Third example",
            ],
            "positive_id": ["src/parser.py/parse_file", "src/cache.py/get", None],
            "positive_code": ["def parse(): pass", "def get(): pass", "def x(): pass"],
            "positive_code_score": [12.3456, 3.0, np.nan],
            "positive_code_rank": [0, 2, 1],
        }
    )


class TestPresentationHelpersExported(unittest.TestCase):
    def test_new_presentation_helpers_are_exported_and_callable(self):
        for name in (
            "presentation_dirs",
            "load_or_compute_upstream_counts",
            "load_representative_step7_sample",
            "format_presentation_funnel_table",
            "format_schema_quality_table",
            "format_example_preview",
            "format_distribution_table",
            "format_tier_table",
            "format_top_repos_table",
            "format_dropped_repos_table",
        ):
            self.assertIn(name, eda.__all__, msg=name)
            self.assertTrue(callable(getattr(eda, name)), msg=name)

    def test_presentation_dirs_returns_module_locations(self):
        data_dir, cache_dir = eda.presentation_dirs()
        self.assertEqual(data_dir, eda.loaders.DATA_DIR)
        self.assertEqual(cache_dir, eda.loaders.EDA_CACHE_DIR)


class TestLoadOrComputeUpstreamCounts(unittest.TestCase):
    def test_without_cache_on_empty_dir_returns_empty_frame(self):
        with tempfile.TemporaryDirectory() as td:
            df = eda.load_or_compute_upstream_counts(Path(td))
            self.assertTrue(df.empty)
            self.assertEqual(list(df.columns), ["stage", "metric", "value"])

    def test_caches_counts_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / "cache"
            df1 = eda.load_or_compute_upstream_counts(root, cache_dir=cache_dir)
            self.assertTrue((cache_dir / "stage_upstream_counts.parquet").exists())
            df2 = eda.load_or_compute_upstream_counts(root, cache_dir=cache_dir)
            pd.testing.assert_frame_equal(df1, df2)


class TestLoadRepresentativeStep7Sample(unittest.TestCase):
    def _write_step7(self, d: Path) -> None:
        step7 = d / "step7_output"
        step7.mkdir(parents=True)
        pq.write_table(
            _plain_pairs_table([{"instance_id": "alpha-1", "repo": "org/alpha", "query": "q1"}]),
            step7 / "alpha-filtered.parquet",
        )
        pq.write_table(
            _plain_pairs_table(
                [
                    {"instance_id": "beta-1", "repo": "org/beta", "query": "q2"},
                    {"instance_id": "beta-2", "repo": "org/beta", "query": "q3"},
                ]
            ),
            step7 / "beta-filtered.parquet",
        )

    def test_picks_largest_filtered_shard(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._write_step7(d)
            df = eda.load_representative_step7_sample(d)
            self.assertEqual(list(df["instance_id"]), ["beta-1", "beta-2"])
            self.assertEqual(set(df["repo"]), {"org/beta"})

    def test_explicit_repos_loads_only_those_repositories(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._write_step7(d)
            df = eda.load_representative_step7_sample(d, repos=["alpha"])
            self.assertEqual(list(df["instance_id"]), ["alpha-1"])

    def test_missing_step7_dir_returns_empty_frame(self):
        with tempfile.TemporaryDirectory() as td:
            df = eda.load_representative_step7_sample(Path(td) / "missing")
            self.assertTrue(df.empty)


class TestFormatPresentationFunnelTable(unittest.TestCase):
    def test_maps_upstream_and_stage_labels_with_formatted_values(self):
        upstream = pd.DataFrame(
            [
                {"stage": "step1", "metric": "packages ranked", "value": 11000},
                {"stage": "step3", "metric": "PR rows", "value": 42},
            ]
        )
        summary = eda.summarize_corpus_funnel(_presentation_funnel_df(), upstream)
        table = eda.format_presentation_funnel_table(summary)
        self.assertEqual(list(table.columns), ["Pipeline Stage", "Metric", "Value"])
        rows = {
            (str(r["Pipeline Stage"]), str(r["Metric"])): str(r["Value"])
            for _, r in table.iterrows()
        }
        self.assertEqual(rows[("1. PyPI Package Ranking", "Packages ranked")], "11,000")
        self.assertEqual(rows[("3. PR & Issue Scraping", "Pull requests collected")], "42")
        self.assertEqual(rows[("5. Function-Level Pair Mining", "Mined query-function pairs")], "123")
        self.assertEqual(rows[("7. Quality Filtering", "Filtered training pairs")], "61")
        self.assertEqual(
            rows[("Stage Attrition", "Pair retention (Step 6 -> Step 7)")], "49.6%"
        )
        # No raw snake/step keys leak into the stage column.
        stage_blob = " ".join(table["Pipeline Stage"].astype(str)).lower()
        for raw in ("step1", "step2", "step3", "step4", "step5", "step6", "step7"):
            self.assertNotIn(raw, stage_blob)

    def test_empty_summary_yields_zero_filled_stage_rows(self):
        table = eda.format_presentation_funnel_table({})
        self.assertEqual(len(table), 20)  # 3 stages x 5 metrics + 5 attrition rows
        self.assertEqual(set(table["Value"]), {"0", "0.0%"})


class TestFormatSchemaQualityTable(unittest.TestCase):
    def test_friendly_labels_types_and_completeness(self):
        table = eda.format_schema_quality_table(_sample_training_df())
        self.assertEqual(
            list(table.columns),
            ["Field", "Description", "Type", "Completeness", "Unique Values"],
        )
        by_field = table.set_index("Field")
        self.assertIn("Task Instance ID", by_field.index)
        self.assertEqual(by_field.loc["Task Instance ID", "Completeness"], "66.7% (2)")
        self.assertEqual(by_field.loc["Task Instance ID", "Type"], "Text")
        self.assertEqual(by_field.loc["Relevance Score", "Type"], "Decimal")
        self.assertEqual(by_field.loc["Relevance Rank", "Type"], "Integer")
        self.assertEqual(by_field.loc["Repository", "Unique Values"], "1")
        field_blob = " ".join(table["Field"].astype(str))
        for raw in ("instance_id", "positive_code_score", "positive_code_rank", "base_commit"):
            self.assertNotIn(raw, field_blob)

    def test_unknown_column_gets_title_cased_fallback_label(self):
        df = _sample_training_df()
        df["custom_field"] = ["a", "b", "c"]
        table = eda.format_schema_quality_table(df)
        row = table.loc[table["Field"] == "Custom Field"]
        self.assertEqual(len(row), 1)
        self.assertEqual(row.iloc[0]["Description"], "Corpus attribute")

    def test_empty_frame_returns_labelled_empty_table(self):
        table = eda.format_schema_quality_table(pd.DataFrame())
        self.assertTrue(table.empty)
        self.assertEqual(
            list(table.columns),
            ["Field", "Description", "Type", "Completeness", "Unique Values"],
        )


class TestFormatExamplePreview(unittest.TestCase):
    def test_preview_truncates_long_text_and_rounds_score(self):
        df = _sample_training_df()
        df.loc[0, "query"] = (
            "Fix the broken retrieval parser when handling empty or malformed input files"
        )
        df.loc[0, "positive_id"] = "a/very/long/path/to/some/module/function_name_here"
        preview = eda.format_example_preview(df, n=1)
        self.assertEqual(
            list(preview.columns),
            ["Task Instance", "Issue / PR Query (excerpt)", "Target Function", "Score", "Rank"],
        )
        row = preview.iloc[0]
        self.assertEqual(row["Task Instance"], "i1")
        self.assertEqual(row["Score"], 12.35)
        self.assertEqual(row["Rank"], 0)
        excerpt = str(row["Issue / PR Query (excerpt)"])
        self.assertLessEqual(len(excerpt), 68)
        self.assertTrue(excerpt.endswith("..."))
        target_fn = str(row["Target Function"])
        self.assertLessEqual(len(target_fn), 42)
        self.assertTrue(target_fn.endswith("..."))

    def test_preview_handles_missing_score_and_rank(self):
        preview = eda.format_example_preview(_sample_training_df(), n=3)
        third = preview.iloc[2]
        self.assertTrue(pd.isna(third["Score"]))
        self.assertEqual(third["Rank"], 1)

    def test_preview_empty_frame_and_zero_n(self):
        empty = eda.format_example_preview(pd.DataFrame(), n=2)
        self.assertTrue(empty.empty)
        self.assertEqual(
            list(empty.columns),
            ["Task Instance", "Issue / PR Query (excerpt)", "Target Function", "Score", "Rank"],
        )
        self.assertTrue(eda.format_example_preview(_sample_training_df(), n=0).empty)


class TestFormatDistributionTablePresentation(unittest.TestCase):
    def test_presentation_labels_and_values(self):
        table = eda.format_distribution_table(
            {"Stage A": pd.Series([0, 1, 2, 3, 100]), "Stage B": pd.Series([5, 5, 5])}
        )
        self.assertEqual(table.index.name, "Statistic")
        self.assertEqual(list(table.columns), ["Stage A", "Stage B"])
        self.assertIn("Gini coefficient", table.index)
        self.assertIn("5% trimmed mean", table.index)
        self.assertEqual(table.loc["Repositories", "Stage A"], "5")
        self.assertEqual(table.loc["Median", "Stage A"], "2")
        self.assertAlmostEqual(float(table.loc["Gini coefficient", "Stage A"]), 0.762, places=3)
        self.assertAlmostEqual(float(table.loc["Gini coefficient", "Stage B"]), 0.0, places=9)
        blob = table.to_string()
        for raw in ("trimmed_mean_5pct", "missing_n", "row_counts", "7661.0"):
            self.assertNotIn(raw, blob)

    def test_empty_series_uses_dash_placeholder(self):
        table = eda.format_distribution_table({"Empty": pd.Series([], dtype=float)})
        self.assertEqual(table.loc["Repositories", "Empty"], "0")
        self.assertEqual(table.loc["Mean", "Empty"], "—")
        self.assertEqual(table.loc["Gini coefficient", "Empty"], "0.000")


class TestFormatTierTopDroppedTables(unittest.TestCase):
    def test_tier_table_counts_and_shares(self):
        table = eda.format_tier_table(_presentation_funnel_df(), eda.TIER_LABELS)
        self.assertEqual(
            list(table.columns),
            ["Repository Tier (Expanded Pairs)", "Repositories", "Share of Corpus"],
        )
        by_tier = table.set_index("Repository Tier (Expanded Pairs)")
        self.assertEqual(by_tier.loc["Zero (0)", "Repositories"], "2")
        self.assertEqual(by_tier.loc["Zero (0)", "Share of Corpus"], "50.0%")
        self.assertEqual(by_tier.loc["Heavy (>100)", "Repositories"], "1")
        self.assertEqual(by_tier.loc["Medium (6-30)", "Repositories"], "0")
        total_share = sum(float(v.rstrip("%")) for v in table["Share of Corpus"])
        self.assertAlmostEqual(total_share, 100.0, places=9)

    def test_tier_table_empty_frame_zero_shares(self):
        table = eda.format_tier_table(pd.DataFrame())
        self.assertEqual(len(table), 5)
        self.assertEqual(set(table["Share of Corpus"]), {"0.0%"})

    def test_top_repos_orders_by_expanded_pairs_and_formats_retention(self):
        table = eda.format_top_repos_table(_presentation_funnel_df(), n=2)
        self.assertEqual(
            list(table.columns),
            [
                "Repository",
                "Mined Pairs (Step 5)",
                "Expanded Pairs (Step 6)",
                "Filtered Pairs (Step 7)",
                "Step 6 -> 7 Retention",
            ],
        )
        first = table.iloc[0]
        self.assertEqual(first["Repository"], "org/alpha")  # __ rendered as /
        self.assertEqual(first["Expanded Pairs (Step 6)"], "120")
        self.assertEqual(first["Step 6 -> 7 Retention"], "50.0%")
        self.assertEqual(table.iloc[1]["Repository"], "delta")
        self.assertEqual(table.iloc[1]["Step 6 -> 7 Retention"], "33.3%")

    def test_top_repos_empty_frame(self):
        table = eda.format_top_repos_table(pd.DataFrame())
        self.assertTrue(table.empty)
        self.assertEqual(table.columns[0], "Repository")

    def test_dropped_repos_reasons_without_size_leaks(self):
        table = eda.format_dropped_repos_table(_presentation_funnel_df())
        self.assertEqual(
            list(table.columns),
            ["Repository", "Mined Pairs (Step 5)", "Expanded Pairs (Step 6)", "Reason"],
        )
        self.assertEqual(list(table["Repository"]), ["beta", "gamma"])  # sorted by stem
        self.assertEqual(set(table["Reason"]), {"Zero mined pairs to expand"})
        blob = table.to_string().lower()
        for raw in ("kib", "bytes", "size_bytes", ".parquet"):
            self.assertNotIn(raw, blob)

    def test_dropped_repos_nonzero_pairs_reason_and_none_dropped(self):
        df = _presentation_funnel_df()
        df.loc[df["repo_stem"] == "gamma", "step5_pairs"] = 9
        table = eda.format_dropped_repos_table(df)
        gamma = table.loc[table["Repository"] == "gamma"].iloc[0]
        self.assertEqual(gamma["Reason"], "Excluded before expansion")
        none_dropped = df.loc[~df["dropped_after_step5"]]
        self.assertTrue(eda.format_dropped_repos_table(none_dropped).empty)


# ---------------------------------------------------------------------------
# Notebook readability & top-to-bottom execution
# ---------------------------------------------------------------------------


class TestNotebookReadabilityAndExecution(unittest.TestCase):
    @staticmethod
    def _parse_cells(py_text: str) -> list[dict]:
        cells, current = [], None
        for line in py_text.splitlines():
            match = re.match(r"^# %% \[(code|markdown)(?: id=[^\s\]]+)?\]", line)
            if match:
                current = {"kind": match.group(1), "lines": []}
                cells.append(current)
            elif current is not None:
                current["lines"].append(line)
        return cells

    def test_section_headings_present_and_no_dev_jargon(self):
        text = EDA_PY.read_text(encoding="utf-8")
        for heading in ("## 1. ", "## 2. ", "## 3. "):
            self.assertIn(heading, text)
        for banned in (
            "Cell Group",
            "Section 1",
            "Section 2",
            "Section 3",
            "pytest",
            "Task 2",
            "compatibility helpers",
        ):
            self.assertNotIn(banned, text, msg=f"dev jargon leaked into notebook: {banned!r}")

    def test_code_cells_are_short_and_def_free(self):
        cells = self._parse_cells(EDA_PY.read_text(encoding="utf-8"))
        code_cells = [cell for cell in cells if cell["kind"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for cell in code_cells:
            self.assertLessEqual(
                len(cell["lines"]), 35, msg=f"code cell too long: {cell['lines'][:3]}..."
            )
            for line in cell["lines"]:
                self.assertLessEqual(len(line), 100, msg=f"line too long: {line!r}")
                self.assertIsNone(
                    re.match(r"^\s*def\s", line), msg=f"def in notebook cell: {line!r}"
                )

    def test_no_implementation_chatter_in_notebook_or_outputs(self):
        banned = (
            "DATA_DIR",
            "EDA_CACHE_DIR",
            "CHART_DIR",
            "RAM cap",
            "RSS now",
            ".parquet",
            "source: local parquet shards",
            "/home/",
            "missing_n",
            "row_counts",
            "trimmed_mean_5pct",
            "7661.0",
            "1.4 KiB",
        )
        notebook_text = EDA_PY.read_text(encoding="utf-8")
        for term in banned:
            self.assertNotIn(term, notebook_text, msg=f"leaked into eda.py: {term!r}")
        outputs_path = EDA_DIR / "eda.outputs.md"
        if outputs_path.exists():
            outputs_text = outputs_path.read_text(encoding="utf-8")
            for term in banned:
                self.assertNotIn(term, outputs_text, msg=f"leaked into eda.outputs.md: {term!r}")

    def test_executes_top_to_bottom_and_writes_stage1_charts(self):
        import os
        import subprocess

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            _write_synthetic_stage_shards(data_dir)
            _write_corrupt_manifests(data_dir)  # must be ignored end-to-end
            env = dict(os.environ, DATA_DIR=str(data_dir))
            result = subprocess.run(
                [sys.executable, str(EDA_PY)],
                capture_output=True,
                text=True,
                env=env,
                cwd=td,
                timeout=300,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("manifest", result.stdout.lower())
            charts_dir = data_dir / "eda_cache" / "charts"
            written = sorted(p.name for p in charts_dir.glob("*.png")) if charts_dir.exists() else []
            self.assertEqual(
                written,
                [
                    "stage1_1a_funnel.png",
                    "stage1_1b_repo_tiers.png",
                    "stage1_1c_repo_skew.png",
                ],
            )
            for name in written:
                self.assertGreater((charts_dir / name).stat().st_size, 0, msg=name)


if __name__ == "__main__":
    unittest.main()
