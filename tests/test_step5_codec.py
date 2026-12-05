"""
Unit tests for the self-contained lossless Step 5 Parquet codec.
"""

import glob
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pyarrow as pa
import pyarrow.parquet as pq

from src.process.helpers.step5_codec import (
    COMPACT_SCHEMA,
    decode_compact_table,
    encode_pairs_file,
    is_compact_schema,
    iter_pairs_batches,
    verify_lossless_match,
)
from src.process.step5_get_train_by_repo import PAIRS_SCHEMA

SAMPLES_DIR = "/home/ubuntu/.gemini/antigravity-cli/brain/38756d66-d30d-487f-8378-5ff8553ac59a/scratch/step5_samples"


def _make_compact_row(**overrides) -> dict:
    base = {
        "kind": 0,
        "str_val": None,
        "neg_id_idxs": None,
        "neg_code_idxs": None,
        "query_idx": None,
        "pos_id_idx": None,
        "pos_code_idx": None,
        "neg_pool_idx": None,
        "repo_idx": None,
        "commit_idx": None,
        "inst_idx": None,
    }
    base.update(overrides)
    return base


def _make_row(
    idx: int,
    query: str = "query",
    pos_code: str = "def pos(): pass",
    neg_ids: list[str | None] | None = None,
    neg_codes: list[str | None] | None = None,
) -> dict:
    return {
        "query": query,
        "positive_id": f"a.py/f{idx}",
        "positive_code": pos_code,
        "negative_ids": ["b.py/g1"] if neg_ids is None else neg_ids,
        "negative_codes": ["def g(): pass"] if neg_codes is None else neg_codes,
        "repo": "org/repo",
        "base_commit": "c1",
        "instance_id": f"org__repo-{idx}",
    }


class TestStep5Codec(unittest.TestCase):
    def test_schema_detection(self):
        self.assertTrue(is_compact_schema(COMPACT_SCHEMA))
        self.assertFalse(is_compact_schema(PAIRS_SCHEMA))
        self.assertEqual(
            COMPACT_SCHEMA.names,
            [
                "kind",
                "str_val",
                "neg_id_idxs",
                "neg_code_idxs",
                "query_idx",
                "pos_id_idx",
                "pos_code_idx",
                "neg_pool_idx",
                "repo_idx",
                "commit_idx",
                "inst_idx",
            ],
        )

    def test_empty_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "empty-pairs.parquet")
            dst = os.path.join(tmp, "empty-compact.parquet")
            pq.write_table(pa.Table.from_batches([], schema=PAIRS_SCHEMA), src, compression="zstd")
            stats = encode_pairs_file(src, dst)
            self.assertEqual(stats["rows"], 0)
            self.assertTrue(is_compact_schema(pq.ParquetFile(dst).schema_arrow))
            ok, msg = verify_lossless_match(src, dst)
            self.assertTrue(ok, msg)
            self.assertTrue(decode_compact_table(dst).equals(pq.read_table(src)))
            self.assertEqual(list(iter_pairs_batches(dst)), [])

    def test_edge_strings_duplicate_codes_and_order_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "edge-pairs.parquet")
            dst = os.path.join(tmp, "edge-compact.parquet")
            rows = [
                {
                    "query": "Fix αβγ\nline2",
                    "positive_id": "a.py/f1",
                    "positive_code": "",
                    "negative_ids": ["b.py/g1", "b.py/g2", "b.py/g1"],
                    "negative_codes": ["def x(): pass", "def x(): pass", ""],
                    "repo": "org/repo",
                    "base_commit": "c1",
                    "instance_id": "org__repo-1",
                },
                {
                    "query": "Fix αβγ\nline2",
                    "positive_id": "a.py/f2",
                    "positive_code": "def x(): pass",
                    "negative_ids": ["b.py/g1", "b.py/g2", "b.py/g1"],
                    "negative_codes": ["def x(): pass", "def x(): pass", ""],
                    "repo": "org/repo",
                    "base_commit": "c1",
                    "instance_id": "org__repo-1",
                },
            ]
            pq.write_table(pa.Table.from_pylist(rows, schema=PAIRS_SCHEMA), src, compression="zstd")
            stats = encode_pairs_file(src, dst, string_rg_bytes=16, pair_rg_rows=1)
            self.assertEqual(stats["rows"], 2)
            ok, msg = verify_lossless_match(src, dst, batch_size=1)
            self.assertTrue(ok, msg)
            batches = list(iter_pairs_batches(dst, batch_size=1))
            self.assertEqual([b.num_rows for b in batches], [1, 1])
            self.assertTrue(decode_compact_table(dst).equals(pq.read_table(src)))

    def test_iter_batches_legacy_and_coalescing_across_row_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "multi-pairs.parquet")
            dst = os.path.join(tmp, "multi-compact.parquet")
            rows = [
                _make_row(i, query=f"q{i}", neg_ids=[f"id{i}", "shared"], neg_codes=[f"code{i}", "shared_c"])
                for i in range(5)
            ]
            # Write source with uneven row groups (1, 2, 2)
            with pq.ParquetWriter(src, schema=PAIRS_SCHEMA, compression="zstd") as writer:
                writer.write_table(pa.Table.from_pylist(rows[:1], schema=PAIRS_SCHEMA))
                writer.write_table(pa.Table.from_pylist(rows[1:3], schema=PAIRS_SCHEMA))
                writer.write_table(pa.Table.from_pylist(rows[3:], schema=PAIRS_SCHEMA))

            legacy_batches = list(iter_pairs_batches(src, batch_size=2))
            self.assertEqual(sum(b.num_rows for b in legacy_batches), 5)

            encode_pairs_file(src, dst, string_rg_bytes=20, pair_rg_rows=1)
            compact_batches = list(iter_pairs_batches(dst, batch_size=2))
            self.assertEqual([b.num_rows for b in compact_batches], [2, 2, 1])

            ok, msg = verify_lossless_match(src, dst, batch_size=2)
            self.assertTrue(ok, msg)
            self.assertTrue(decode_compact_table(dst).equals(pq.read_table(src)))

    def test_null_fields_empty_and_null_lists_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "nulls-pairs.parquet")
            dst = os.path.join(tmp, "nulls-compact.parquet")
            rows = [
                {
                    "query": None,
                    "positive_id": "p1",
                    "positive_code": None,
                    "negative_ids": [],
                    "negative_codes": [],
                    "repo": "org/repo",
                    "base_commit": None,
                    "instance_id": "inst-1",
                },
                {
                    "query": "q2",
                    "positive_id": None,
                    "positive_code": "code",
                    "negative_ids": ["n1", None, "n2"],
                    "negative_codes": [None, "c2", None],
                    "repo": None,
                    "base_commit": "c2",
                    "instance_id": None,
                },
                {
                    "query": "q3",
                    "positive_id": "p3",
                    "positive_code": "c3",
                    "negative_ids": None,
                    "negative_codes": None,
                    "repo": "org/repo",
                    "base_commit": "c3",
                    "instance_id": "inst-3",
                },
            ]
            pq.write_table(pa.Table.from_pylist(rows, schema=PAIRS_SCHEMA), src, compression="zstd")
            encode_pairs_file(src, dst, string_rg_bytes=8, pair_rg_rows=2)
            ok, msg = verify_lossless_match(src, dst, batch_size=1)
            self.assertTrue(ok, msg)
            self.assertTrue(decode_compact_table(dst).equals(pq.read_table(src)))

    def test_verify_detects_mismatches_and_wrong_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "orig.parquet")
            dst = os.path.join(tmp, "compact.parquet")
            mutated_src = os.path.join(tmp, "mutated.parquet")
            short_src = os.path.join(tmp, "short.parquet")

            rows = [_make_row(0, query="q0"), _make_row(1, query="q1")]
            pq.write_table(pa.Table.from_pylist(rows, schema=PAIRS_SCHEMA), src, compression="zstd")
            encode_pairs_file(src, dst)

            # Non-compact target should fail verification
            ok, _ = verify_lossless_match(src, src)
            self.assertFalse(ok)

            # Content mismatch should fail
            mutated_rows = [_make_row(0, query="q0"), _make_row(1, query="TAMPERED")]
            pq.write_table(pa.Table.from_pylist(mutated_rows, schema=PAIRS_SCHEMA), mutated_src, compression="zstd")
            ok, msg = verify_lossless_match(mutated_src, dst)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)

            # Row count mismatch should fail
            pq.write_table(pa.Table.from_pylist(rows[:1], schema=PAIRS_SCHEMA), short_src, compression="zstd")
            ok, msg = verify_lossless_match(short_src, dst)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)

    def test_mixed_kind_no_stats_fallback_and_reencode(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src.parquet")
            mixed = os.path.join(tmp, "mixed-compact.parquet")
            reencoded = os.path.join(tmp, "reencoded.parquet")

            rows = [_make_row(0, query="q0"), _make_row(1, query="q1")]
            pq.write_table(pa.Table.from_pylist(rows, schema=PAIRS_SCHEMA), src, compression="zstd")

            # Construct a valid COMPACT_SCHEMA file with mixed kinds in a single RG and write_statistics=False
            compact_rows = [
                _make_compact_row(kind=0, str_val="q0"),
                _make_compact_row(kind=0, str_val="a.py/f0"),
                _make_compact_row(kind=0, str_val="def pos(): pass"),
                _make_compact_row(kind=0, str_val="b.py/g1"),
                _make_compact_row(kind=0, str_val="def g(): pass"),
                _make_compact_row(kind=0, str_val="org/repo"),
                _make_compact_row(kind=0, str_val="c1"),
                _make_compact_row(kind=0, str_val="org__repo-0"),
                _make_compact_row(kind=1, neg_id_idxs=[3], neg_code_idxs=[4]),
                _make_compact_row(
                    kind=2,
                    query_idx=0,
                    pos_id_idx=1,
                    pos_code_idx=2,
                    neg_pool_idx=0,
                    repo_idx=5,
                    commit_idx=6,
                    inst_idx=7,
                ),
                _make_compact_row(kind=0, str_val="q1"),
                _make_compact_row(kind=0, str_val="a.py/f1"),
                _make_compact_row(kind=0, str_val="org__repo-1"),
                _make_compact_row(
                    kind=2,
                    query_idx=8,
                    pos_id_idx=9,
                    pos_code_idx=2,
                    neg_pool_idx=0,
                    repo_idx=5,
                    commit_idx=6,
                    inst_idx=10,
                ),
            ]
            pq.write_table(
                pa.Table.from_pylist(compact_rows, schema=COMPACT_SCHEMA),
                mixed,
                compression="zstd",
                use_dictionary=False,
                write_statistics=False,
            )

            ok, msg = verify_lossless_match(src, mixed, batch_size=1)
            self.assertTrue(ok, msg)

            # Re-encoding a compact file should also work losslessly
            encode_pairs_file(mixed, reencoded)
            ok2, msg2 = verify_lossless_match(src, reencoded)
            self.assertTrue(ok2, msg2)

    def test_atomic_cleanup_on_failure_and_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "ok.parquet")
            dst = os.path.join(tmp, "ok-compact.parquet")
            pq.write_table(pa.Table.from_pylist([_make_row(0)], schema=PAIRS_SCHEMA), src, compression="zstd")
            encode_pairs_file(src, dst)
            self.assertEqual(glob.glob(os.path.join(tmp, "*.tmp_*")), [])

            bad_src = os.path.join(tmp, "bad.parquet")
            bad_dst = os.path.join(tmp, "bad-compact.parquet")
            pq.write_table(pa.table({"x": [1, 2]}), bad_src)
            with self.assertRaises(ValueError):
                encode_pairs_file(bad_src, bad_dst)
            self.assertFalse(os.path.exists(bad_dst))
            self.assertEqual(glob.glob(os.path.join(tmp, "*.tmp_*")), [])

    @unittest.skipUnless(os.path.isdir(SAMPLES_DIR), "Downloaded Step 5 samples not available")
    def test_real_downloaded_samples(self):
        samples = [
            ("zizmor-pairs.parquet", False),
            ("xrootd-pairs.parquet", True),
            ("starrocks-pairs.parquet", True),
            ("tox-pairs.parquet", True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for filename, expect_smaller in samples:
                src = os.path.join(SAMPLES_DIR, filename)
                self.assertTrue(os.path.exists(src), f"Missing sample: {src}")
                dst = os.path.join(tmp, filename)
                stats = encode_pairs_file(src, dst)
                self.assertTrue(is_compact_schema(pq.ParquetFile(dst).schema_arrow))
                ok, msg = verify_lossless_match(src, dst)
                self.assertTrue(ok, f"{filename}: {msg}")
                if expect_smaller:
                    self.assertLess(
                        stats["out_bytes"],
                        stats["in_bytes"],
                        f"Expected size reduction for {filename}: {stats}",
                    )


if __name__ == "__main__":
    unittest.main()
