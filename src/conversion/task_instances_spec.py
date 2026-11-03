#!/usr/bin/env python3
"""Lossless JSONL <-> Parquet conversion for task-instance datasets
(data/tasks/*-task-instances.jsonl.all).

Each line is one SWE-bench style task instance written by
``src/collect/helpers/build_dataset.py`` via ``json.dumps(instance)``
(default separators, canonical key order):

    repo, pull_number, instance_id, issue_numbers, base_commit, patch,
    test_patch, problem_statement, hints_text, created_at

One row per line. Fields are stored in typed columns; ``issue_numbers``
(list of strings) is stored as its default-separator JSON encoding. Any
field whose value deviates from its expected type (e.g. ``hints_text``
stored as a list in some django records) is nulled in its column and
preserved verbatim in the ``ovr`` JSON column, so the round trip never
loses information.

Public API
----------
json_to_row(record)   one JSON record (dict, or one raw JSONL line) -> one row dict
row_to_jsonl(row)     one row dict -> one JSONL line

Round-trip contract: for every line ``L`` of the (cleaned) source file,
``row_to_jsonl(json_to_row(L)) == L`` (byte-identical).

CLI
---
  python task_instances_spec.py roundtrip [N]        # verify round trip
  python task_instances_spec.py convert [IN] [OUT]   # JSONL -> Parquet
  python task_instances_spec.py restore [IN] [OUT]   # Parquet -> JSONL
  python task_instances_spec.py drain [IN] [OUT]     # JSONL -> Parquet, then truncate IN
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa

from log_conversion_base import _apply_ovr, _cj, _pj, run_cli

__all__ = ["json_to_row", "row_to_record", "row_to_jsonl", "COLUMNS",
           "SCHEMA"]

DEFAULT_LOG = (Path(__file__).resolve().parents[2] / "data" / "tasks"
               / "aiohttp-task-instances.jsonl.all")

_STR = pa.string()
COLUMNS = [
    "repo", "pull_number", "instance_id", "issue_numbers", "base_commit",
    "patch", "test_patch", "problem_statement", "hints_text", "created_at",
    "ovr",
]
SCHEMA = pa.schema([
    ("repo", _STR), ("pull_number", pa.int64()), ("instance_id", _STR),
    ("issue_numbers", _STR), ("base_commit", _STR), ("patch", _STR),
    ("test_patch", _STR), ("problem_statement", _STR), ("hints_text", _STR),
    ("created_at", _STR), ("ovr", _STR),
])

KEY_ORDER = ("repo", "pull_number", "instance_id", "issue_numbers",
             "base_commit", "patch", "test_patch", "problem_statement",
             "hints_text", "created_at")

_STR_FIELDS = ("repo", "instance_id", "base_commit", "patch", "test_patch",
               "problem_statement", "hints_text", "created_at")


def json_to_row(record):
    """Convert one JSON record (dict or raw JSONL line) into one row dict."""
    if isinstance(record, (str, bytes)):
        record = json.loads(record)
    keys = tuple(record.keys())
    if keys != KEY_ORDER:
        raise ValueError(f"unexpected key order: {keys}")
    ovr = {}
    row = dict.fromkeys(COLUMNS)
    for k in KEY_ORDER:
        v = record[k]
        if k == "pull_number":
            if isinstance(v, int) and not isinstance(v, bool):
                row[k] = v
            else:
                ovr[k] = v
        elif k == "issue_numbers":
            if isinstance(v, list):
                row[k] = json.dumps(v)
            else:
                ovr[k] = v
        elif k in _STR_FIELDS:
            if isinstance(v, str):
                row[k] = v
            else:
                ovr[k] = v
        else:  # pragma: no cover - KEY_ORDER is fully enumerated above
            row[k] = v
    if ovr:
        row["ovr"] = _cj(ovr)
    return row


def row_to_record(row):
    """Convert one row dict (as produced by json_to_row or Parquet) into the record dict."""
    record = {k: row[k] for k in KEY_ORDER if row.get(k) is not None}
    if record.get("issue_numbers") is not None:
        record["issue_numbers"] = json.loads(record["issue_numbers"])
    ovr = _pj(row.get("ovr")) or {}
    for path, value in ovr.items():
        _apply_ovr(record, path, value)
    missing = [k for k in KEY_ORDER if k not in record]
    if missing:
        raise ValueError(f"record is missing fields after restore: {missing}")
    return {k: record[k] for k in KEY_ORDER}


def row_to_jsonl(row):
    """Convert one row dict (as produced by json_to_row or Parquet) into one JSONL line."""
    return json.dumps(row_to_record(row))


if __name__ == "__main__":
    sys.exit(run_cli(sys.argv, sys.modules[__name__]))
