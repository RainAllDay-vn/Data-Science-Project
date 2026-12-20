"""Analysis metrics (Gini, tiers, distribution summaries, table quality,
scope banners) and the rendered-notebook presentation tables/exported
presentation helpers."""

import math
import unittest

import numpy as np
import pandas as pd

try:
    from .helpers import _presentation_funnel_df, _sample_training_df, eda
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import _presentation_funnel_df, _sample_training_df, eda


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


if __name__ == "__main__":
    unittest.main()
