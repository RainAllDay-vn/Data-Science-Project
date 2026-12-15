"""Shard scanners (Stage 1 funnel inputs, computed from disk — no
gdrive manifests): canonical step5/6/7 shard counts and the
upstream step1-step4 stage counters."""

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .helpers import PAIR_COMPACT_SCHEMA, _write_synthetic_stage_shards, eda
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import PAIR_COMPACT_SCHEMA, _write_synthetic_stage_shards, eda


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


if __name__ == "__main__":
    unittest.main()
