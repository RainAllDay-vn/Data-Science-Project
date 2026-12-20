"""Stage 1 corpus funnel & summary, built directly from Parquet shards
on disk (gdrive manifests are never read — corrupt manifest files are
planted to prove it), plus exact counts over the real local corpus."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

try:
    from .helpers import (
        EXPECTED_FUNNEL_COLUMNS,
        REPO_ROOT,
        _plain_pairs_table,
        _synthetic_funnel_df,
        _write_corrupt_manifests,
        _write_synthetic_stage_shards,
        eda,
    )
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import (
        EXPECTED_FUNNEL_COLUMNS,
        REPO_ROOT,
        _plain_pairs_table,
        _synthetic_funnel_df,
        _write_corrupt_manifests,
        _write_synthetic_stage_shards,
        eda,
    )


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


if __name__ == "__main__":
    unittest.main()
