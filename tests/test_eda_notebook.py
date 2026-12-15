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
"""

import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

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
# Synthetic manifest fixtures (mirror real gdrive manifest structure)
# ---------------------------------------------------------------------------

GI = 1024**3

EXPECTED_FUNNEL_COLUMNS = [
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


def _entry(file_name, size_bytes, task_count=None, instances=None):
    entry = {"file_name": file_name, "size_bytes": size_bytes}
    if task_count is not None:
        entry["task_count"] = task_count
        entry["num_tasks"] = task_count
    if instances is not None:
        entry["instances_count"] = instances
    return entry


def _synthetic_manifests():
    """5 step5 repos; 2 excluded at step6 (1 tiny 1,686 B + 1 mega >=1 GiB)."""
    m5 = {
        "repos": {
            "alpha": _entry("alpha-pairs.parquet", 1000, task_count=10),
            "beta": _entry("beta-pairs.parquet", 2000, task_count=50),
            "zero_repo": _entry("zero_repo-pairs.parquet", 3000, task_count=0),
            "tiny_repo": _entry("tiny_repo-pairs.parquet", 1686, task_count=7),
            "mega_repo": _entry("mega_repo-pairs.parquet", 2 * GI, task_count=90),
        }
    }
    m6 = {
        # Stale top-level header that MUST be ignored (per-repo sum = 420).
        "total_instances_mined": 999999,
        "repos": {
            "alpha": _entry("alpha-mined.parquet", 1000, instances=120),
            "beta": _entry("beta-mined.parquet", 2000, instances=300),
            "zero_repo": _entry("zero_repo-mined.parquet", 3000, instances=0),
        },
    }
    m7 = {
        # Stale top-level header that MUST be ignored (per-repo sum = 130).
        "total_instances_filtered": 888888,
        "repos": {
            "alpha": _entry("alpha-filtered.parquet", 900, instances=40),
            "beta": _entry("beta-filtered.parquet", 1900, instances=90),
            "zero_repo": _entry("zero_repo-filtered.parquet", 2900, instances=0),
        },
    }
    return m5, m6, m7


def _synthetic_funnel_df():
    return pd.DataFrame(
        [
            ["alpha", 10, 1000, 120, 40, True, True, True, False, None, "heavy"],
            ["beta", 50, 2000, 300, 90, True, True, True, False, None, "heavy"],
            ["mid_repo", 20, 1500, 20, 8, True, True, True, False, None, "medium"],
            ["small_repo", 3, 800, 3, 1, True, True, True, False, None, "small"],
            ["zero_repo", 0, 3000, 0, 0, True, True, True, False, None, "zero"],
            ["tiny_repo", 7, 1686, 0, 0, True, False, False, True, "tiny_or_non_python", "zero"],
            ["mega_repo", 90, 2 * GI, 0, 0, True, False, False, True, "mega_repo", "zero"],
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


class TestSummarizeManifests(unittest.TestCase):
    def setUp(self):
        self.m5, self.m6, self.m7 = _synthetic_manifests()
        self.summary = eda.summarize_manifests(self.m5, self.m6, self.m7)

    def test_step5_counts_and_task_totals(self):
        s5 = self.summary["step5"]
        self.assertEqual(s5["repo_count"], 5)
        self.assertEqual(s5["repos_with_tasks"], 4)
        self.assertEqual(s5["repos_zero_tasks"], 1)
        self.assertEqual(s5["total_tasks"], 157)  # 10 + 50 + 0 + 7 + 90

    def test_ignores_stale_step6_step7_top_level_totals(self):
        self.assertEqual(self.summary["step6"]["total_instances"], 420)  # 120 + 300 + 0
        self.assertEqual(self.summary["step7"]["total_instances"], 130)  # 40 + 90 + 0
        self.assertEqual(self.summary["step6"]["stale_top_level_total_instances"], 999999)
        self.assertEqual(self.summary["step7"]["stale_top_level_total_instances"], 888888)

    def test_step6_step7_repo_counts(self):
        self.assertEqual(self.summary["step6"]["repo_count"], 3)
        self.assertEqual(self.summary["step6"]["repos_with_instances"], 2)
        self.assertEqual(self.summary["step6"]["repos_zero_instances"], 1)
        self.assertEqual(self.summary["step7"]["repo_count"], 3)
        self.assertEqual(self.summary["step7"]["repos_with_instances"], 2)
        self.assertEqual(self.summary["step7"]["repos_zero_instances"], 1)

    def test_excluded_repos_split_tiny_vs_mega(self):
        excl = self.summary["excluded_from_step6"]
        self.assertEqual(excl["count"], 2)
        self.assertEqual(sorted(excl["tiny"]), ["tiny_repo"])
        self.assertEqual(sorted(excl["mega"]), ["mega_repo"])
        self.assertEqual(excl["other"], [])

    def test_attrition_metrics(self):
        att = self.summary["attrition"]
        self.assertEqual(att["step5_to_step6_repo_loss"], 2)
        self.assertEqual(att["step6_to_step7_repo_loss"], 0)
        self.assertAlmostEqual(att["step6_to_step7_instance_retention_pct"], 100.0 * 130 / 420, places=6)

    def test_handles_list_shaped_repos_defensively(self):
        m6_list = {
            "repos": [
                {"repo": name, **entry} for name, entry in self.m6["repos"].items()
            ]
        }
        summary = eda.summarize_manifests(self.m5, m6_list, self.m7)
        self.assertEqual(summary["step6"]["total_instances"], 420)
        self.assertEqual(summary["step6"]["repo_count"], 3)

    def test_real_manifest_verified_facts(self):
        """Against the real local manifests: 7,661 repos; 263,226 tasks; 878,373 / 211,863 instances; 14 excluded (7 tiny + 7 mega)."""
        data_dir = REPO_ROOT / "data"
        m5p = data_dir / "step5_gdrive_manifest.json"
        if not m5p.exists():
            self.skipTest("real manifests not available locally")
        with open(m5p) as f:
            r5 = json.load(f)
        with open(data_dir / "step6_gdrive_manifest.json") as f:
            r6 = json.load(f)
        with open(data_dir / "step7_gdrive_manifest.json") as f:
            r7 = json.load(f)
        summary = eda.summarize_manifests(r5, r6, r7)
        self.assertEqual(summary["step5"]["repo_count"], 7661)
        self.assertEqual(summary["step5"]["total_tasks"], 263226)
        self.assertEqual(summary["step5"]["repos_with_tasks"], 5678)
        self.assertEqual(summary["step5"]["repos_zero_tasks"], 1983)
        self.assertEqual(summary["step6"]["total_instances"], 878373)
        self.assertEqual(summary["step7"]["total_instances"], 211863)
        self.assertNotEqual(summary["step6"]["total_instances"], summary["step6"]["stale_top_level_total_instances"])
        self.assertNotEqual(summary["step7"]["total_instances"], summary["step7"]["stale_top_level_total_instances"])
        excl = summary["excluded_from_step6"]
        self.assertEqual(excl["count"], 14)
        self.assertEqual(len(excl["tiny"]), 7)
        self.assertEqual(len(excl["mega"]), 7)
        self.assertEqual(
            sorted(excl["tiny"]),
            ["ripgrep", "scalar", "sccache", "sentry-cli", "strict-kwargs", "typos", "zizmor"],
        )
        self.assertEqual(
            sorted(excl["mega"]),
            ["ray", "statsmodels", "sympy", "tensorflow", "twisted", "wxWidgets__Phoenix", "xarray"],
        )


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
            "Stage 1 — Funnel", "repository", "N = 7,661 repos (manifest union)", exact_full_corpus=True
        )
        self.assertIn("Stage 1 — Funnel", banner)
        self.assertIn("repository", banner)
        self.assertIn("N = 7,661 repos (manifest union)", banner)
        self.assertIn("EXACT FULL CORPUS", banner)
        self.assertNotIn("UPSTREAM REFERENCE", banner)

    def test_format_scope_banner_partial_or_upstream(self):
        banner = eda.format_scope_banner(
            "Stage 1 — Funnel", "repository", "step1_output absent locally", exact_full_corpus=False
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
            eda.set_insight_title(ax, "Insight title", "source: manifests | N = 7,661 repos | filter: none")
            self.assertIn("Insight title", ax.get_title(loc="left"))
            all_text = " ".join(t.get_text() for t in ax.texts)
            self.assertIn("source: manifests | N = 7,661 repos | filter: none", all_text)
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
# Stage 1 funnel & chart tests
# ---------------------------------------------------------------------------


class TestBuildStage1Funnel(unittest.TestCase):
    def test_build_from_synthetic_manifest_files(self):
        m5, m6, m7 = _synthetic_manifests()
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            (data_dir / "step5_gdrive_manifest.json").write_text(json.dumps(m5))
            (data_dir / "step6_gdrive_manifest.json").write_text(json.dumps(m6))
            (data_dir / "step7_gdrive_manifest.json").write_text(json.dumps(m7))

            df, summary = eda.build_stage1_repo_funnel(data_dir=data_dir)

            self.assertEqual(list(df.columns), EXPECTED_FUNNEL_COLUMNS)
            self.assertEqual(len(df), 5)  # union of manifest repo keys
            self.assertEqual(int(df["step6_instances"].sum()), 420)
            self.assertEqual(int(df["step7_instances"].sum()), 130)
            self.assertEqual(int(df["step5_task_count"].sum()), 157)

            tiny = df.loc[df["repo_stem"] == "tiny_repo"].iloc[0]
            self.assertTrue(tiny["excluded_from_step6"])
            self.assertFalse(tiny["in_step6"])
            self.assertEqual(tiny["excluded_reason"], "tiny_or_non_python")
            mega = df.loc[df["repo_stem"] == "mega_repo"].iloc[0]
            self.assertTrue(mega["excluded_from_step6"])
            self.assertEqual(mega["excluded_reason"], "mega_repo")
            alpha = df.loc[df["repo_stem"] == "alpha"].iloc[0]
            self.assertFalse(alpha["excluded_from_step6"])
            # None in the row dicts; pandas/parquet represent it as NaN/null (same missing marker).
            self.assertTrue(pd.isna(alpha["excluded_reason"]))
            self.assertEqual(alpha["repo_tier"], "heavy")  # 120 step6 instances
            self.assertEqual(
                set(df["in_step5"]), {True}
            )
            self.assertEqual(int(df["in_step6"].sum()), 3)
            self.assertEqual(int(df["in_step7"].sum()), 3)
            self.assertEqual(summary["step6"]["total_instances"], 420)

    def test_missing_manifests_raise_file_not_found(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                eda.build_stage1_repo_funnel(data_dir=Path(td))

    def test_real_manifests_funnel_row_count(self):
        data_dir = REPO_ROOT / "data"
        if not (data_dir / "step5_gdrive_manifest.json").exists():
            self.skipTest("real manifests not available locally")
        df, summary = eda.build_stage1_repo_funnel(data_dir=data_dir)
        self.assertEqual(len(df), 7661)
        self.assertEqual(int(df["step6_instances"].sum()), 878373)
        self.assertEqual(int(df["step7_instances"].sum()), 211863)
        excluded = df[df["excluded_from_step6"]]
        self.assertEqual(len(excluded), 14)
        self.assertEqual((excluded["excluded_reason"] == "tiny_or_non_python").sum(), 7)
        self.assertEqual((excluded["excluded_reason"] == "mega_repo").sum(), 7)


class TestStage1ChartsSmoke(unittest.TestCase):
    def test_make_stage1_charts_writes_three_non_empty_pngs(self):
        import matplotlib.pyplot as plt

        funnel_df = _synthetic_funnel_df()
        m5, m6, m7 = _synthetic_manifests()
        summary = eda.summarize_manifests(m5, m6, m7)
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

    def test_executes_top_to_bottom_and_writes_stage1_charts(self):
        import os
        import subprocess

        m5, m6, m7 = _synthetic_manifests()
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            data_dir.mkdir()
            for name, payload in (
                ("step5_gdrive_manifest.json", m5),
                ("step6_gdrive_manifest.json", m6),
                ("step7_gdrive_manifest.json", m7),
            ):
                (data_dir / name).write_text(json.dumps(payload))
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
