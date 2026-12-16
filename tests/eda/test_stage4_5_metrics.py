"""Stage 4 (function pools & drop-offs) and Stage 5 (score/rank cutoffs,
three-part leakage audit, split feasibility) metrics, the RAM-safe streaming
JSON caches, and their presentation tables."""

import json
import tempfile
import unittest
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .helpers import eda
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import eda

MINED_SCHEMA = pa.schema([
    ("instance_id", pa.large_string()),
    ("repo", pa.large_string()),
    ("base_commit", pa.large_string()),
    ("query", pa.large_string()),
    ("positive_id", pa.large_string()),
    ("positive_code", pa.large_string()),
    ("positive_code_score", pa.float32()),
    ("positive_code_rank", pa.int32()),
    ("negative_ids", pa.large_list(pa.large_string())),
    ("negative_codes", pa.large_list(pa.large_string())),
    ("negative_code_scores", pa.large_list(pa.float32())),
    ("negative_code_rank", pa.large_list(pa.int32())),
])

POOLS_ROWS = [
    {
        "query": "q1", "positive_id": "a.py/f1", "positive_code": "def pos(): pass",
        "negative_ids": ["b.py/g1", "a.py/f1"],
        "negative_codes": ["def g(): pass", "def pos(): pass"],
        "repo": "org/alpha", "base_commit": "c1", "instance_id": "org__alpha-1",
    },
    {
        "query": "q2  spaced", "positive_id": "a.py/f2", "positive_code": "def pos2(): pass",
        "negative_ids": ["c.py/g2"], "negative_codes": ["def g2(): pass"],
        "repo": "org/alpha", "base_commit": "c2", "instance_id": "org__alpha-1",
    },
    {
        "query": "q1", "positive_id": "a.py/f3", "positive_code": "def pos(): pass",
        "negative_ids": [], "negative_codes": [],
        "repo": "org/alpha", "base_commit": "c1", "instance_id": "org__alpha-2",
    },
    {
        "query": "other", "positive_id": "z.py/f9", "positive_code": "def zz(): pass",
        "negative_ids": ["n1", "n2"], "negative_codes": ["aa", "bb"],
        "repo": "org/beta", "base_commit": "c9", "instance_id": "org__beta-1",
    },
]

MINED_ROWS = [
    {
        "instance_id": "org__alpha-1", "repo": "org/alpha", "base_commit": "c1",
        "query": "q1", "positive_id": "a.py/f1", "positive_code": "def pos(): pass",
        "positive_code_score": 10.0, "positive_code_rank": 0,
        "negative_ids": ["n1", "n2", "n3"], "negative_codes": ["c1", "c2", "c3"],
        "negative_code_scores": [1.0, 8.0, 0.5], "negative_code_rank": [1, 7, 30],
    },
    {
        "instance_id": "org__alpha-2", "repo": "org/alpha", "base_commit": "c1",
        "query": "q1", "positive_id": "a.py/f3", "positive_code": "def pos(): pass",
        "positive_code_score": 3.0, "positive_code_rank": 11,
        "negative_ids": ["n1"], "negative_codes": ["c1"],
        "negative_code_scores": [2.5], "negative_code_rank": [5],
    },
]


def _write_compact_step5(data_dir: Path, rows) -> None:
    """Write compact step5 shards via the production codec (fast-path layout)."""
    from src.process.helpers.step5_codec import encode_pairs_file
    from src.process.step5_get_train_by_repo import PAIRS_SCHEMA

    step5 = data_dir / "step5_output"
    step5.mkdir(parents=True, exist_ok=True)
    for name, chunk in (("alpha", rows[:3]), ("beta", rows[3:])):
        raw = data_dir / f"raw-{name}.parquet"
        pq.write_table(pa.Table.from_pylist(chunk, schema=PAIRS_SCHEMA), raw)
        encode_pairs_file(str(raw), str(step5 / f"{name}-pairs.parquet"))
        raw.unlink()
    # Drive upload duplicate and stray artifacts must be ignored.
    from src.process.helpers.step5_codec import encode_pairs_file as encode
    raw = data_dir / "raw-beta.parquet"
    pq.write_table(pa.Table.from_pylist(rows[3:], schema=PAIRS_SCHEMA), raw)
    encode(str(raw), str(step5 / "beta-pairs (1).parquet"))
    raw.unlink()
    (step5 / "stray.zip").write_bytes(b"PK\x03\x04")


def _write_mined_filtered(data_dir: Path, rows) -> None:
    """Write step6/7 shards using the real mined/filtered column names."""
    step6 = data_dir / "step6_output"
    step7 = data_dir / "step7_output"
    step6.mkdir(parents=True, exist_ok=True)
    step7.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=MINED_SCHEMA)
    pq.write_table(table, step6 / "alpha-mined.parquet")
    pq.write_table(table, step7 / "alpha-filtered.parquet")


class TestStage4PoolCounts(unittest.TestCase):
    def test_function_pool_stats(self):
        pairs = pd.DataFrame({
            "repo": ["r", "r", "z"], "instance_id": ["i1", "i1", "i9"],
            "positive_id": ["f1", "f2", "f3"],
            "negative_ids": [["n1", "n2"], ["n1", "n2"], []],
        })
        s = eda.function_pool_stats(pairs)
        self.assertEqual(s["modified_functions_per_instance"]["median"], 1.5)
        self.assertEqual(s["pool_size"]["n"], 3)
        self.assertIn("code_lengths", s)

    def test_function_pool_stats_missing_columns_and_empty(self):
        empty = eda.function_pool_stats(pd.DataFrame())
        self.assertEqual(empty["pool_size"]["n"], 0)
        self.assertIsNone(empty["pool_size"]["median"])
        self.assertEqual(empty["code_lengths"]["positive"]["n"], 0)
        self.assertIsNone(empty["zero_task_repos_pct"])
        self.assertIsNone(empty["zero_pair_repos_pct"])
        # instance_id fallback when the repository column is absent
        no_repo = eda.function_pool_stats(pd.DataFrame({
            "instance_id": ["i1", "i1"], "positive_id": ["f1", "f2"],
        }))
        self.assertEqual(no_repo["modified_functions_per_instance"]["n"], 1)
        # null pools count as size zero, null code lengths are skipped
        partial = eda.function_pool_stats(pd.DataFrame({
            "repo": ["r", "r"], "instance_id": ["i1", "i2"],
            "positive_id": ["f1", None],
            "positive_code": ["abc", None],
            "negative_ids": [None, ["n"]],
            "negative_codes": [None, ["abcd", None]],
        }))
        self.assertEqual(partial["pool_size"]["n"], 2)
        self.assertEqual(partial["pool_size"]["median"], 0.5)
        self.assertEqual(partial["code_lengths"]["positive"]["n"], 1)
        self.assertEqual(partial["code_lengths"]["negative"]["n"], 1)
        # the group whose positive ids are all null still counts (0 uniques)
        self.assertEqual(partial["modified_functions_per_instance"]["median"], 0.5)

    def test_function_pool_stats_dropoffs_from_funnel(self):
        funnel = pd.DataFrame({
            "repo_stem": ["a", "b", "c", "d"],
            "step5_distinct_instances": [3, 0, 0, 7],
            "step6_pairs": [10, 0, 0, 2],
        })
        s = eda.function_pool_stats(pd.DataFrame({"positive_id": ["x"]}), funnel_df=funnel)
        self.assertAlmostEqual(s["zero_task_repos_pct"], 50.0, places=6)
        self.assertAlmostEqual(s["zero_pair_repos_pct"], 50.0, places=6)

    def test_summarize_counter_matches_summarize_distribution(self):
        rng = np.random.default_rng(7)
        values = [int(v) for v in rng.integers(0, 900, size=20_000)]
        reference = eda.summarize_distribution(values)
        histogram = eda.summarize_counter(Counter(values))
        for key, expected in reference.items():
            if key == "name":
                continue
            actual = histogram[key]
            if expected is None:
                self.assertIsNone(actual, msg=key)
            else:
                self.assertAlmostEqual(actual, expected, places=9, msg=key)
        self.assertEqual(eda.summarize_counter({})["n"], 0)
        self.assertIsNone(eda.summarize_counter({})["median"])
        # weighted histograms multiply counts exactly
        weighted = eda.summarize_counter(Counter({3: 4, 5: 2}))
        self.assertEqual(weighted["n"], 6)
        self.assertAlmostEqual(weighted["mean"], (3 * 4 + 5 * 2) / 6, places=9)

    def test_stage4_streaming_cache_matches_pure_on_compact_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            cache_dir = root / "cache"
            _write_compact_step5(data_dir, POOLS_ROWS)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                streamed = eda.load_or_compute_stage4_pool_stats(
                    data_dir, cache_dir=cache_dir
                )
            decoded = pd.concat(
                [
                    eda.decode_step5_compact_fallback(
                        data_dir / "step5_output" / "alpha-pairs.parquet"
                    ),
                    eda.decode_step5_compact_fallback(
                        data_dir / "step5_output" / "beta-pairs.parquet"
                    ),
                ],
                ignore_index=True,
            )
            pure = eda.function_pool_stats(decoded)
            self.assertEqual(streamed["pairs_scanned"], len(decoded))
            self.assertEqual(streamed["repos_scanned"], 2)
            self.assertEqual(
                streamed["pool_size"]["n"], pure["pool_size"]["n"]
            )
            self.assertEqual(
                streamed["pool_size"]["median"], pure["pool_size"]["median"]
            )
            self.assertEqual(
                streamed["code_lengths"]["positive"]["n"],
                pure["code_lengths"]["positive"]["n"],
            )
            self.assertEqual(
                streamed["code_lengths"]["negative"]["n"],
                pure["code_lengths"]["negative"]["n"],
            )
            self.assertEqual(
                streamed["code_lengths"]["negative"]["median"],
                pure["code_lengths"]["negative"]["median"],
            )
            self.assertEqual(
                streamed["modified_functions_per_instance"]["median"],
                pure["modified_functions_per_instance"]["median"],
            )
            # duplicates and strays were not double-counted (4 canonical pairs)
            self.assertEqual(streamed["pool_size"]["n"], 4)
            self.assertTrue((cache_dir / "stage4_pool_stats.json").exists())
            cached = eda.load_or_compute_stage4_pool_stats(data_dir, cache_dir=cache_dir)
            self.assertEqual(cached, streamed)

    def test_stage4_pool_stats_cache_survives_corrupt_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            cache_dir = root / "cache"
            cache_dir.mkdir(parents=True)
            (cache_dir / "stage4_pool_stats.json").write_text("{not json!!")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                stats = eda.load_or_compute_stage4_pool_stats(
                    data_dir, cache_dir=cache_dir
                )
            self.assertTrue(
                any("Corrupt JSON cache" in str(w.message) for w in caught),
                msg=[str(w.message) for w in caught],
            )
            self.assertEqual(stats["pool_size"]["n"], 0)
            self.assertEqual(
                json.loads((cache_dir / "stage4_pool_stats.json").read_text()),
                stats,
            )

    def test_stage4_missing_step5_dir_is_empty_safe(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            data_dir.mkdir()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stats = eda.load_or_compute_stage4_pool_stats(data_dir)
            self.assertEqual(stats["pool_size"]["n"], 0)
            self.assertEqual(stats["pairs_scanned"], 0)
            self.assertIsNone(stats["zero_task_repos_pct"])

    def test_format_stage4_pool_table_human_labels_only(self):
        stats = {
            "repos_scanned": 7660,
            "pairs_scanned": 893467,
            "modified_functions_per_instance": {"median": 6.0, "mean": 7.5, "p90": 12.0},
            "pool_size": {"median": 1150.0, "mean": 1200.0, "p90": 1800.0, "p99": 2500.0},
            "code_lengths": {
                "positive": {"median": 900.0, "p90": 2400.0},
                "negative": {"median": 700.0, "p90": 1900.0},
            },
            "zero_task_repos_pct": 40.6,
            "zero_pair_repos_pct": 40.7,
        }
        table = eda.format_stage4_pool_table(stats)
        self.assertEqual(list(table.columns), ["Measure", "Value"])
        values = table.set_index("Measure")["Value"]
        self.assertEqual(values["Repositories Mined"], "7,660")
        self.assertEqual(values["Training Pairs Scanned"], "893,467")
        self.assertEqual(values["Negative Pool Size — Median"], "1,150")
        self.assertEqual(values["Target Function Code Length — Median (Characters)"], "900")
        self.assertEqual(values["Repositories with No Mined Tasks"], "40.6%")
        blob = table.to_string().lower()
        for raw in (
            "pool_size",
            "modified_functions_per_instance",
            "zero_task_repos_pct",
            "zero_pair_repos_pct",
            "missing_n",
            "code_lengths",
            "repos_scanned",
        ):
            self.assertNotIn(raw, blob, msg=raw)
        empty = eda.format_stage4_pool_table(None)
        self.assertTrue((empty["Value"] == "—").all())


class TestStage5Audits(unittest.TestCase):
    def test_contamination_flags_positive_in_negative(self):
        pairs = pd.DataFrame({
            "repo": ["r"], "instance_id": ["i1"], "query": ["q"],
            "positive_id": ["f1"], "positive_code": ["def a(): pass"],
            "negative_ids": [["f1", "n2"]],
            "negative_codes": [["def a(): pass", "def b(): pass"]],
        })
        s = eda.audit_positive_contamination(pairs)
        self.assertEqual(s["contaminated_pairs"], 1)

    def test_near_duplicates_and_split_overlap(self):
        pairs = pd.DataFrame({
            "repo": ["r", "r"], "instance_id": ["i1", "i2"],
            "query": ["same text", "same   text"],
            "positive_id": ["f1", "f2"], "positive_code": ["def a(): pass", "def a(): pass"],
            "negative_ids": [[], []], "negative_codes": [[], []],
        })
        d = eda.audit_near_duplicates(pairs)
        self.assertEqual(d["query_hash_dups"], 1)
        funnel = pd.DataFrame({
            "repo_stem": ["a", "b"], "repo_tier": ["small", "large"],
            "step7_instances": [1, 2],
        })
        sp = eda.audit_split_feasibility(funnel)
        self.assertEqual(sp["overlap_violations"], 0)

    def test_score_rank_cutoff_retention(self):
        pairs = pd.DataFrame({
            "repo": ["r", "r"], "instance_id": ["i1", "i2"],
            "positive_id": ["f1", "f2"],
            "positive_code_score": [0.9, 0.4], "positive_code_rank": [1, 12],
            "negative_ids": [[], []], "negative_codes": [[], []],
        })
        s = eda.stage5_score_rank_stats(pairs)
        self.assertAlmostEqual(s["rank_le10_pct"], 50.0, places=6)
        self.assertAlmostEqual(s["rank_gt10_pct"], 50.0, places=6)
        self.assertEqual(s["positive_code_rank"]["n"], 2)

    def test_rank_cutoff_is_zero_based_0_to_10(self):
        pairs = pd.DataFrame({
            "repo": ["r"] * 12, "instance_id": [f"i{i}" for i in range(12)],
            "positive_id": [f"f{i}" for i in range(12)],
            "positive_code_rank": list(range(12)),
        })
        s = eda.stage5_score_rank_stats(pairs)
        # ranks 0..10 are within the cutoff; only rank 11 falls beyond it
        self.assertAlmostEqual(s["rank_le10_pct"], 100.0 * 11 / 12, places=6)
        self.assertAlmostEqual(s["rank_gt10_pct"], 100.0 * 1 / 12, places=6)

    def test_hard_negative_band_uses_real_mined_columns(self):
        pairs = pd.DataFrame(MINED_ROWS)
        s = eda.stage5_score_rank_stats(pairs)
        band = s["hard_negative_band"]
        self.assertIsNotNone(band)
        self.assertEqual(band["pairs_with_band"], 2)
        # ranks 1 and 30 are outside [3, 25]; ranks 7 and 5 are inside
        self.assertEqual(band["band_negative_ranks"]["n"], 2)
        self.assertEqual(band["band_negative_scores"]["n"], 2)
        # gap vs hardest band negative: 10.0 - 8.0 and 3.0 - 2.5
        self.assertAlmostEqual(band["score_gap_vs_hardest"]["median"], 1.25, places=6)
        self.assertAlmostEqual(band["band_negatives_per_pair"]["median"], 1.0, places=6)

    def test_hard_negative_band_tolerates_plan_aliases(self):
        pairs = pd.DataFrame({
            "repo": ["r"], "instance_id": ["i1"], "positive_id": ["f1"],
            "positive_code_score": [2.0], "positive_code_rank": [4],
            "negative_ranks": [[3, 26]], "negative_scores": [[1.5, 0.1]],
        })
        band = eda.stage5_score_rank_stats(pairs)["hard_negative_band"]
        self.assertIsNotNone(band)
        self.assertEqual(band["pairs_with_band"], 1)
        self.assertEqual(band["band_negative_ranks"]["n"], 1)

    def test_score_rank_missing_columns_are_safe(self):
        empty = eda.stage5_score_rank_stats(pd.DataFrame())
        self.assertEqual(empty["positive_code_score"]["n"], 0)
        self.assertEqual(empty["positive_code_rank"]["n"], 0)
        self.assertIsNone(empty["rank_le10_pct"])
        self.assertIsNone(empty["rank_gt10_pct"])
        self.assertIsNone(empty["hard_negative_band"])
        # columns present but all null
        nulls = eda.stage5_score_rank_stats(pd.DataFrame({
            "repo": ["r"], "instance_id": ["i1"], "positive_id": ["f1"],
            "positive_code_score": [None], "positive_code_rank": [None],
            "negative_code_rank": [None], "negative_code_scores": [None],
        }))
        self.assertIsNone(nulls["rank_le10_pct"])
        self.assertIsNone(nulls["hard_negative_band"])

    def test_contamination_missing_columns_and_score_separation(self):
        empty = eda.audit_positive_contamination(pd.DataFrame())
        self.assertEqual(empty["contaminated_pairs"], 0)
        self.assertEqual(empty["contamination_pct"], 0.0)
        self.assertIsNone(empty["score_separation"])
        pairs = pd.DataFrame({
            "repo": ["r", "r"], "instance_id": ["i1", "i2"],
            "positive_id": ["f1", "f2"], "positive_code": ["def a()", "def b()"],
            "negative_ids": [["x"], ["y"]],
            "negative_codes": [["def x()"], ["def y()"]],
            "positive_code_score": [5.0, None],
            "negative_code_scores": [[1.0, 2.0], [3.0]],
        })
        s = eda.audit_positive_contamination(pairs)
        self.assertEqual(s["contaminated_pairs"], 0)
        self.assertIsNotNone(s["score_separation"])
        self.assertEqual(s["score_separation"]["positive_minus_strongest"]["n"], 1)
        self.assertAlmostEqual(
            s["score_separation"]["positive_minus_strongest"]["median"], 3.0, places=6
        )
        self.assertAlmostEqual(
            s["score_separation"]["positive_minus_weakest"]["median"], 4.0, places=6
        )

    def test_near_duplicates_missing_repo_column_and_nulls(self):
        pairs = pd.DataFrame({
            "query": ["same", "same  ", None],
            "positive_code": ["def a()", "def a()", "def b()"],
        })
        d = eda.audit_near_duplicates(pairs)
        # "same" vs "same  " differ exactly but collapse after whitespace
        # normalization; the null query never counts as a duplicate
        self.assertEqual(d["query_exact_dups"], 0)
        self.assertEqual(d["query_hash_dups"], 1)
        self.assertEqual(d["positive_code_exact_dups"], 1)

    def test_split_feasibility_step7_distinct_instances_and_dominance(self):
        funnel = pd.DataFrame({
            "repo_stem": ["a", "b", "c"],
            "repo_tier": ["small", "large", "heavy"],
            "step7_distinct_instances": [4, 3, 3],
        })
        sp = eda.audit_split_feasibility(funnel)
        self.assertEqual(sp["tier_balance"], {"small": 1, "large": 1, "heavy": 1})
        self.assertAlmostEqual(sp["large_repo_dominance"], 60.0, places=6)
        self.assertEqual(sp["overlap_violations"], 0)

    def test_split_feasibility_flags_overlap_violations(self):
        funnel = pd.DataFrame({
            "repo_stem": ["a", "a", "b", "b"],
            "repo_tier": ["small", "large", "large", "large"],
            "instance_id": ["i1", "i2", "i2", "i3"],
        })
        sp = eda.audit_split_feasibility(funnel)
        # repo "a" spans two tiers; instance "i2" spans two repositories
        self.assertEqual(sp["overlap_violations"], 2)
        self.assertEqual(sp["overlap_repos_multi_tier"], 1)
        self.assertEqual(sp["overlap_instances_multi_repo"], 1)

    def test_split_feasibility_missing_columns(self):
        sp = eda.audit_split_feasibility(pd.DataFrame())
        self.assertEqual(sp["tier_balance"], {})
        self.assertEqual(sp["overlap_violations"], 0)
        self.assertIsNone(sp["large_repo_dominance"])

    def test_stage5_streaming_caches_match_pure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            cache_dir = root / "cache"
            _write_compact_step5(data_dir, POOLS_ROWS)
            _write_mined_filtered(data_dir, MINED_ROWS)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                audits = eda.load_or_compute_stage5_audits(data_dir, cache_dir=cache_dir)

            decoded = pd.concat(
                [
                    eda.decode_step5_compact_fallback(
                        data_dir / "step5_output" / "alpha-pairs.parquet"
                    ),
                    eda.decode_step5_compact_fallback(
                        data_dir / "step5_output" / "beta-pairs.parquet"
                    ),
                ],
                ignore_index=True,
            )
            step5_payload = audits["step5"]
            pure_contamination = eda.audit_positive_contamination(decoded)
            self.assertEqual(
                step5_payload["contamination"]["contaminated_pairs"],
                pure_contamination["contaminated_pairs"],
            )
            self.assertEqual(
                step5_payload["contamination"]["pairs_audited"], len(decoded)
            )
            self.assertEqual(
                step5_payload["near_duplicates"], eda.audit_near_duplicates(decoded)
            )
            self.assertIsNone(step5_payload["contamination"]["score_separation"])

            mined_df = pd.DataFrame(MINED_ROWS)
            pure_score_rank = eda.stage5_score_rank_stats(mined_df)
            for stage in ("step6", "step7"):
                payload = audits[stage]
                score_rank = payload["score_rank"]
                self.assertEqual(
                    score_rank["rank_le10_pct"], pure_score_rank["rank_le10_pct"],
                    msg=stage,
                )
                self.assertAlmostEqual(
                    score_rank["positive_code_score"]["median"],
                    pure_score_rank["positive_code_score"]["median"],
                    places=6, msg=stage,
                )
                self.assertEqual(
                    score_rank["positive_code_rank"]["n"],
                    pure_score_rank["positive_code_rank"]["n"], msg=stage,
                )
                self.assertEqual(
                    score_rank["hard_negative_band"]["pairs_with_band"],
                    pure_score_rank["hard_negative_band"]["pairs_with_band"],
                    msg=stage,
                )
                self.assertEqual(
                    score_rank["hard_negative_band"]["band_negative_ranks"]["n"],
                    pure_score_rank["hard_negative_band"]["band_negative_ranks"]["n"],
                    msg=stage,
                )
                self.assertAlmostEqual(
                    score_rank["hard_negative_band"]["score_gap_vs_hardest"]["median"],
                    pure_score_rank["hard_negative_band"]["score_gap_vs_hardest"]["median"],
                    places=5, msg=stage,
                )
                self.assertEqual(
                    payload["contamination"]["contaminated_pairs"],
                    pure_contamination["contaminated_pairs"] * 0,  # no leak in mined rows
                    msg=stage,
                )
                self.assertEqual(
                    payload["near_duplicates"], eda.audit_near_duplicates(mined_df),
                    msg=stage,
                )
                self.assertIsNotNone(payload["contamination"]["score_separation"])

            self.assertTrue((cache_dir / "stage5_audits.json").exists())
            cached = eda.load_or_compute_stage5_audits(data_dir, cache_dir=cache_dir)
            self.assertEqual(cached, audits)

    def test_stage5_audits_cache_survives_corrupt_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / "cache"
            cache_dir.mkdir(parents=True)
            (cache_dir / "stage5_audits.json").write_text("[not an object")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                audits = eda.load_or_compute_stage5_audits(root, cache_dir=cache_dir)
            self.assertTrue(
                any("Corrupt JSON cache" in str(w.message) for w in caught),
                msg=[str(w.message) for w in caught],
            )
            self.assertIn("step5", audits)
            self.assertIn("split_feasibility", audits)

    def test_stage5_audits_missing_dirs_and_minimal_columns(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            data_dir.mkdir()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                audits = eda.load_or_compute_stage5_audits(data_dir)
            for stage in ("step5", "step6", "step7"):
                self.assertEqual(audits[stage]["contamination"]["pairs_audited"], 0)
            for stage in ("step6", "step7"):
                self.assertIsNone(audits[stage]["score_rank"]["rank_le10_pct"])
            self.assertEqual(audits["split_feasibility"]["tier_balance"], {})
            # minimal shards (query/repo only) must not crash the stream
            minimal = data_dir / "step7_output"
            minimal.mkdir(parents=True)
            pq.write_table(
                pa.table({"instance_id": ["a-1", "a-1"], "repo": ["a", "a"],
                          "query": ["q1", "q1"]}),
                minimal / "alpha-filtered.parquet",
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                audits = eda.load_or_compute_stage5_audits(data_dir)
            self.assertEqual(audits["step7"]["contamination"]["pairs_audited"], 2)
            self.assertEqual(audits["step7"]["near_duplicates"]["query_exact_dups"], 1)
            self.assertIsNone(audits["step7"]["score_rank"]["rank_le10_pct"])

    def test_format_stage5_cutoff_table_human_labels_only(self):
        band = {
            "pairs_with_band": 2,
            "band_negatives_per_pair": {"median": 1.0},
            "score_gap_vs_hardest": {"median": 1.2},
        }
        audits = {
            "step5": {"score_rank": {}},
            "step6": {
                "score_rank": {
                    "positive_code_score": {"n": 890725, "median": 123.4},
                    "positive_code_rank": {"n": 890725, "median": 3.0},
                    "rank_le10_pct": 55.6,
                    "rank_gt10_pct": 44.4,
                    "hard_negative_band": band,
                }
            },
            "step7": {
                "score_rank": {
                    "positive_code_score": {"n": 214489, "median": 150.0},
                    "positive_code_rank": {"n": 214489, "median": 2.0},
                    "rank_le10_pct": 100.0,
                    "rank_gt10_pct": 0.0,
                    "hard_negative_band": band,
                }
            },
        }
        table = eda.format_stage5_cutoff_table(audits)
        self.assertEqual(
            list(table.columns), ["Measure", "Mined Pairs", "Expanded Pairs", "Filtered Pairs"]
        )
        values = table.set_index("Measure")["Filtered Pairs"]
        self.assertEqual(values["Pairs Scored"], "214,489")
        self.assertEqual(values["Targets Within Cutoff (Rank 0-10)"], "100.0%")
        self.assertEqual(values["Median Target Rank"], "2")
        self.assertEqual(
            table.set_index("Measure")["Mined Pairs"]["Pairs Scored"], "—"
        )
        blob = table.to_string().lower()
        for raw in (
            "positive_code_score",
            "positive_code_rank",
            "rank_le10_pct",
            "rank_gt10_pct",
            "hard_negative_band",
            "missing_n",
        ):
            self.assertNotIn(raw, blob, msg=raw)
        empty = eda.format_stage5_cutoff_table(None)
        self.assertTrue((empty["Mined Pairs"] == "—").all())

    def test_format_leakage_audit_table_human_labels_only(self):
        audits = {
            "step5": {
                "contamination": {
                    "pairs_audited": 893467, "contaminated_pairs": 12,
                    "contamination_pct": 0.0013, "score_separation": None,
                },
                "near_duplicates": {
                    "query_exact_dups": 5, "query_hash_dups": 7,
                    "positive_code_exact_dups": 3, "positive_code_hash_dups": 9,
                },
            },
            "step6": {
                "contamination": {
                    "pairs_audited": 890725, "contaminated_pairs": 0,
                    "contamination_pct": 0.0, "score_separation": None,
                },
                "near_duplicates": {
                    "query_exact_dups": 0, "query_hash_dups": 0,
                    "positive_code_exact_dups": 0, "positive_code_hash_dups": 0,
                },
            },
            "step7": {},
        }
        table = eda.format_leakage_audit_table(audits)
        values = table.set_index("Leakage Check")["Mined Pairs"]
        self.assertEqual(values["Pairs Audited"], "893,467")
        self.assertEqual(values["Positive Found Among Its Negatives"], "12")
        self.assertEqual(values["Duplicate Queries (Whitespace-Insensitive)"], "7")
        self.assertEqual(
            table.set_index("Leakage Check")["Filtered Pairs"]["Pairs Audited"], "—"
        )
        blob = table.to_string().lower()
        for raw in (
            "query_hash_dups",
            "positive_code_exact_dups",
            "contaminated_pairs",
            "contamination_pct",
            "score_separation",
        ):
            self.assertNotIn(raw, blob, msg=raw)
        empty = eda.format_leakage_audit_table({})
        self.assertTrue((empty["Expanded Pairs"] == "—").all())

    def test_format_split_feasibility_table_human_labels_only(self):
        split = {
            "split_feasibility": {
                "tier_balance": {"zero": 3113, "small": 900, "medium": 2000,
                                 "large": 1200, "heavy": 448},
                "overlap_violations": 0,
                "overlap_repos_multi_tier": 0,
                "overlap_instances_multi_repo": 0,
                "large_repo_dominance": 61.2,
            }
        }
        table = eda.format_split_feasibility_table(split)
        values = table.set_index("Split Check")["Value"]
        self.assertEqual(values["Repositories — Heavy (>100) Pairs"], "448")
        self.assertEqual(
            values["Filtered Instances in Large + Heavy Repositories"], "61.2%"
        )
        self.assertEqual(values["Split Overlap Verdict"], "Clean — no overlap violations")
        blob = table.to_string().lower()
        for raw in ("tier_balance", "overlap_violations", "large_repo_dominance", "repo_tier"):
            self.assertNotIn(raw, blob, msg=raw)
        empty = eda.format_split_feasibility_table(None)
        self.assertEqual(
            empty.set_index("Split Check")["Value"]["Split Overlap Verdict"],
            "Clean — no overlap violations",
        )
        self.assertTrue((empty["Value"].str.contains("—")).any())


if __name__ == "__main__":
    unittest.main()
