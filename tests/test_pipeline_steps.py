"""
Unit and integration tests for Step 5, Step 6, and Step 7.
Tests schemas, extraction, filtering, and end-to-end pipeline integrity.
"""

import os
import sys
import shutil
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pyarrow as pa
import pyarrow.parquet as pq

# Import pipeline components
from src.process.step5_get_train_by_repo import PAIRS_SCHEMA, extract_pairs_from_instance
from src.process.step6_repo_negative_mining import MINED_SCHEMA
from src.process.step7_filter_dataset import FILTERED_SCHEMA, filter_single_record, filter_parquet_file


class TestPipelineSteps(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_step5_pairs_schema(self):
        """Verify PAIRS_SCHEMA contains all required 64-bit string/list columns."""
        field_names = PAIRS_SCHEMA.names
        expected = ["query", "positive_id", "positive_code", "negative_ids", "negative_codes", "repo", "base_commit", "instance_id"]
        for f in expected:
            self.assertIn(f, field_names)

        # Check that types are 64-bit large_string and large_list
        self.assertEqual(PAIRS_SCHEMA.field("query").type, pa.large_string())
        self.assertEqual(PAIRS_SCHEMA.field("negative_ids").type, pa.large_list(pa.large_string()))

    def test_step6_mined_schema(self):
        """Verify MINED_SCHEMA includes ranks and scores for both positive and negatives."""
        field_names = MINED_SCHEMA.names
        expected = [
            "instance_id", "repo", "base_commit", "query",
            "positive_id", "positive_code", "positive_code_score", "positive_code_rank",
            "negative_ids", "negative_codes", "negative_code_scores", "negative_code_rank"
        ]
        for f in expected:
            self.assertIn(f, field_names)

        self.assertEqual(MINED_SCHEMA.field("positive_code_rank").type, pa.int32())
        self.assertEqual(MINED_SCHEMA.field("positive_code_score").type, pa.float32())

    def test_step7_filter_single_record(self):
        """Verify Step 7 filtering rules: pos_rank <= 10, neg_rank in [3, 25], min_negatives >= 1."""
        # 1. Valid instance
        valid_inst = {
            "instance_id": "test__1",
            "repo": "test/repo",
            "base_commit": "abc1234",
            "query": "Fix bug in calculation",
            "positive_id": "math.py/calc",
            "positive_code": "def calc(): return 1",
            "positive_code_score": 0.88,
            "positive_code_rank": 2,
            "negative_ids": ["neg0", "neg1", "neg2", "neg3", "neg4"],
            "negative_codes": ["code0", "code1", "code2", "code3", "code4"],
            "negative_code_scores": [0.90, 0.89, 0.75, 0.60, 0.40],
            "negative_code_rank": [0, 1, 4, 15, 30],
        }

        res = filter_single_record(valid_inst, min_rank=3, max_rank=25, min_negatives=1)
        self.assertIsNotNone(res)
        # Should keep only neg2 (rank 4) and neg3 (rank 15)
        self.assertEqual(res["negative_ids"], ["neg2", "neg3"])
        self.assertEqual(res["negative_code_rank"], [4, 15])
        self.assertEqual(res["negative_code_scores"], [0.75, 0.60])

        # 2. Failed ground-truth rank (> 10)
        invalid_pos = dict(valid_inst)
        invalid_pos["positive_code_rank"] = 12
        self.assertIsNone(filter_single_record(invalid_pos, min_rank=3, max_rank=25, min_negatives=1))

        # 3. Insufficient qualifying negatives (< min_negatives)
        no_qualifying_negs = dict(valid_inst)
        no_qualifying_negs["negative_code_rank"] = [0, 1, 2, 28, 35]  # none in [3, 25]
        self.assertIsNone(filter_single_record(no_qualifying_negs, min_rank=3, max_rank=25, min_negatives=1))

    def test_step7_filter_parquet_file(self):
        """Verify end-to-end parquet reading, filtering, and writing in Step 7."""
        in_parquet = os.path.join(self.test_dir, "test-mined.parquet")
        out_parquet = os.path.join(self.test_dir, "test-filtered.parquet")

        rows = [
            {
                "instance_id": "inst_pass",
                "repo": "demo",
                "base_commit": "c1",
                "query": "query 1",
                "positive_id": "f_pos",
                "positive_code": "def f(): pass",
                "positive_code_score": 0.9,
                "positive_code_rank": 1,
                "negative_ids": ["n1", "n2"],
                "negative_codes": ["def n1(): pass", "def n2(): pass"],
                "negative_code_scores": [0.8, 0.7],
                "negative_code_rank": [5, 10],
            },
            {
                "instance_id": "inst_fail_pos_rank",
                "repo": "demo",
                "base_commit": "c2",
                "query": "query 2",
                "positive_id": "f_pos2",
                "positive_code": "def f2(): pass",
                "positive_code_score": 0.3,
                "positive_code_rank": 15,  # > 10, should be dropped
                "negative_ids": ["n3"],
                "negative_codes": ["def n3(): pass"],
                "negative_code_scores": [0.8],
                "negative_code_rank": [5],
            },
        ]

        table = pa.Table.from_pylist(rows, schema=MINED_SCHEMA)
        pq.write_table(table, in_parquet, compression="zstd")

        retained = filter_parquet_file(in_parquet, out_parquet, min_rank=3, max_rank=25, min_negatives=1)
        self.assertEqual(retained, 1)

        out_table = pq.read_table(out_parquet)
        self.assertEqual(out_table.num_rows, 1)
        out_pylist = out_table.to_pylist()
        self.assertEqual(out_pylist[0]["instance_id"], "inst_pass")
        self.assertEqual(out_pylist[0]["negative_ids"], ["n1", "n2"])


if __name__ == "__main__":
    unittest.main()
