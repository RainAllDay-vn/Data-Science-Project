"""Unit tests for notebooks/archived/compact_step5_gdrive.py optimizations and safety guards."""

import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pyarrow as pa
import pyarrow.parquet as pq

from notebooks.archived import compact_step5_gdrive as compact_mod
from src.process.helpers.step5_codec import decode_compact_table, is_compact_schema
from src.process.step5_get_train_by_repo import PAIRS_SCHEMA


def _sample_rows() -> list[dict]:
    return [
        {
            "query": "Fix αβγ\nline2",
            "positive_id": "a.py/f1",
            "positive_code": "def f1(): return 1",
            "negative_ids": ["b.py/g1", None, "b.py/g2"],
            "negative_codes": ["def g1(): pass", None, "def g2(): pass"],
            "repo": "org/repo",
            "base_commit": "c1",
            "instance_id": "org__repo-1",
        },
        {
            "query": None,
            "positive_id": "a.py/f2",
            "positive_code": None,
            "negative_ids": [],
            "negative_codes": [],
            "repo": "org/repo",
            "base_commit": None,
            "instance_id": "org__repo-2",
        },
        {
            "query": "Fix αβγ\nline2",
            "positive_id": "a.py/f3",
            "positive_code": "def f1(): return 1",
            "negative_ids": None,
            "negative_codes": None,
            "repo": "org/repo",
            "base_commit": "c3",
            "instance_id": "org__repo-3",
        },
    ]


class TestCompactStep5Gdrive(unittest.TestCase):
    def test_compute_runtime_config_scales_by_ram_and_cpus(self) -> None:
        std = compact_mod._compute_runtime_config(mem_total_bytes=int(12.7 * 1024**3), cpu_count=2)
        self.assertEqual(std["large_workers"], 1)
        self.assertEqual(std["xlarge_workers"], 1)

        hi = compact_mod._compute_runtime_config(mem_total_bytes=51 * 1024**3, cpu_count=8)
        self.assertEqual(hi["large_workers"], 3)
        self.assertEqual(hi["xlarge_workers"], 2)
        self.assertGreater(hi["min_mem_available_bytes"], std["min_mem_available_bytes"])

    def test_iter_batches_encode_and_disk_verify_match_codec(self) -> None:
        rows = _sample_rows()
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "sample-pairs.parquet")
            dst = os.path.join(tmp, "sample-compact.parquet")
            with pq.ParquetWriter(src, schema=PAIRS_SCHEMA, compression="zstd") as writer:
                writer.write_table(pa.Table.from_pylist(rows[:1], schema=PAIRS_SCHEMA))
                writer.write_table(pa.Table.from_pylist(rows[1:], schema=PAIRS_SCHEMA))

            total_rows = compact_mod._encode_pairs_file(src, dst, batch_rows=1)
            self.assertEqual(total_rows, 3)
            self.assertTrue(is_compact_schema(pq.ParquetFile(dst).schema_arrow))

            ok, msg = compact_mod._verify_lossless_match_disk(src, dst, tmp)
            self.assertTrue(ok, msg)
            self.assertTrue(decode_compact_table(dst).equals(pq.read_table(src)))

    def test_convert_one_step5_file_stages_verifies_and_skips_reencode(self) -> None:
        rows = _sample_rows()
        with tempfile.TemporaryDirectory() as tmp:
            drive_dir = os.path.join(tmp, "drive")
            stage_dir = os.path.join(tmp, "stage")
            os.makedirs(drive_dir)
            os.makedirs(stage_dir)

            target = os.path.join(drive_dir, "repo-pairs.parquet")
            pq.write_table(pa.Table.from_pylist(rows, schema=PAIRS_SCHEMA), target, compression="zstd")
            orig_table = pq.read_table(target)
            orig_size = os.path.getsize(target)

            with mock.patch.object(
                compact_mod.shutil,
                "disk_usage",
                return_value=mock.Mock(free=100 * 1024**3),
            ):
                res = compact_mod._convert_one_step5_file(
                    (target, orig_size),
                    stage_dir=stage_dir,
                    arrow_threads=2,
                )
            self.assertEqual(res["status"], "converted", res)
            self.assertTrue(res["staged"])
            self.assertTrue(is_compact_schema(pq.ParquetFile(target).schema_arrow))
            self.assertTrue(decode_compact_table(target).equals(orig_table))
            self.assertEqual(os.listdir(stage_dir), [])
            self.assertEqual(os.listdir(drive_dir), ["repo-pairs.parquet"])

            # Second run should skip via schema check
            res2 = compact_mod._convert_one_step5_file(
                (target, os.path.getsize(target)),
                stage_dir=stage_dir,
            )
            self.assertEqual(res2["status"], "skipped")

    def test_stage_source_if_fits_falls_back_when_disk_tight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_usage = mock.Mock(free=100 * 1024 * 1024)
            with mock.patch.object(compact_mod.shutil, "disk_usage", return_value=fake_usage):
                src_path, staged = compact_mod._stage_source_if_fits("/drive/big.parquet", 60 * 1024 * 1024, tmp)
            self.assertEqual(src_path, "/drive/big.parquet")
            self.assertFalse(staged)

    def test_worker_rss_guard_triggers_memory_error_and_stale_drive_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stale = os.path.join(tmp, "repo-pairs.parquet.compact.tmp_999")
            keep = os.path.join(tmp, "repo-pairs.parquet")
            open(stale, "wb").close()
            open(keep, "wb").close()

            removed = compact_mod._cleanup_stale_drive_temps(tmp)
            self.assertEqual(removed, 1)
            self.assertFalse(os.path.exists(stale))
            self.assertTrue(os.path.exists(keep))

            with mock.patch.object(compact_mod, "_get_self_rss_bytes", return_value=500):
                with self.assertRaises(MemoryError):
                    compact_mod._enforce_worker_mem_guard(worker_rss_limit=100)

    def test_adaptive_batch_rows_scales_down_for_dense_files(self) -> None:
        fake_pf = mock.Mock(metadata=mock.Mock(num_rows=2145))
        with mock.patch.object(compact_mod.os.path, "getsize", return_value=40 * 1024**3):
            rows = compact_mod._adaptive_batch_rows(fake_pf, "/tmp/dense.parquet", 128)
        self.assertGreaterEqual(rows, 1)
        self.assertLessEqual(rows, 4)


if __name__ == "__main__":
    unittest.main()
