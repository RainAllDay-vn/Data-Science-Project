"""
Shared fixtures and import plumbing for the `eda_helpers` test suite.

Every module under `tests/eda/` imports from here instead of duplicating
path constants or synthetic Parquet-shard writers. The `eda` package under
test (`notebooks/eda/eda_helpers/`) is imported with zero top-level side
effects guaranteed by `TestZeroSideEffectImport` (in `test_memory.py`).
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

matplotlib.use("Agg", force=True)

REPO_ROOT = Path(__file__).resolve().parents[2]
EDA_DIR = REPO_ROOT / "notebooks" / "eda"
EDA_PY = EDA_DIR / "eda.py"
EDA_HELPERS_INIT = EDA_DIR / "eda_helpers" / "__init__.py"
EDA_OUTPUTS_MD = EDA_DIR / "eda.outputs.md"
DATA_DIR = REPO_ROOT / "data"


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
# Presentation-table fixtures (Stage 1 funnel + representative training rows)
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
