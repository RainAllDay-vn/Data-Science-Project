"""Stage loaders for steps 5-7: scalar-first nested-column handling,
the compact step5 codec fallback, upstream-count caching, and the
representative step7 sample picker."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

try:
    from .helpers import _plain_pairs_table, eda
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import _plain_pairs_table, eda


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


if __name__ == "__main__":
    unittest.main()
