#!/usr/bin/env python3
"""Lossless JSONL <-> Parquet conversion for the GitHub PR-diff logs
(data/logs/pull_diff.jsonl).

Each line records one ``GET https://github.com/{owner}/{repo}/pull/{n}.diff``
request; ``response`` is the raw diff text (or a JSON error object).

Public API
----------
json_to_row(record)   one JSON record (dict, or one raw JSONL line) -> one row dict
row_to_jsonl(row)     one row dict -> one JSONL line

Round-trip contract: for every line ``L`` of the (cleaned) source file,
``row_to_jsonl(json_to_row(L)) == L`` (byte-identical). See
``log_conversion_base.py`` for the shared machinery, the NUL-hole cleaning
and the drain semantics.

CLI
---
  python pull_diff_log_conversion.py roundtrip [N]        # verify round trip (N = first N lines)
  python pull_diff_log_conversion.py convert [IN] [OUT]   # JSONL -> Parquet
  python pull_diff_log_conversion.py restore [IN] [OUT]   # Parquet -> JSONL
  python pull_diff_log_conversion.py drain [IN] [OUT]     # JSONL -> Parquet, then truncate IN
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pyarrow as pa

from log_conversion_base import _apply_ovr, _cj, _pj, run_cli

__all__ = ["json_to_row", "row_to_jsonl", "COLUMNS", "SCHEMA"]

DEFAULT_LOG = Path(__file__).resolve().parents[2] / "data" / "logs" / "pull_diff.jsonl"

DIFF_URL_RE = re.compile(r"^https://github\.com/([^/]+)/([^/]+)/pull/(\d+)\.diff$")
SHAPE_DIFF = 0
ERROR_SHAPE = 1

_STR = pa.string()
COLUMNS = [
    "shape", "timestamp", "owner", "repo", "number", "diff", "ovr",
    "err_message", "err_doc_url", "err_status",
]
SCHEMA = pa.schema([
    ("shape", pa.int16()),
    ("timestamp", _STR), ("owner", _STR), ("repo", _STR),
    ("number", pa.int64()), ("diff", _STR), ("ovr", _STR),
    ("err_message", _STR), ("err_doc_url", _STR), ("err_status", _STR),
])

_ERROR_KEYS = ("message", "documentation_url", "status")


def json_to_row(record):
    """Convert one JSON record (dict or raw JSONL line) into one row dict."""
    if isinstance(record, (str, bytes)):
        record = json.loads(record)
    ovr = {}
    row = dict.fromkeys(COLUMNS)

    if record.get("method") != "GET":
        ovr["method"] = record.get("method")
    if record.get("body") is not None:
        ovr["body"] = record.get("body")
    row["timestamp"] = record["timestamp"]
    url = record.get("url") or ""
    m = DIFF_URL_RE.match(url)
    if m:
        row["owner"], row["repo"], row["number"] = m.group(1), m.group(2), int(m.group(3))
        if f"https://github.com/{row['owner']}/{row['repo']}/pull/{row['number']}.diff" != url:
            ovr["_url"] = url
    else:
        ovr["_url"] = url

    resp = record["response"]
    if isinstance(resp, str):
        row["shape"] = SHAPE_DIFF
        row["diff"] = resp
    elif isinstance(resp, dict) and tuple(resp.keys()) == _ERROR_KEYS:
        row["shape"] = ERROR_SHAPE
        row["err_message"] = resp["message"]
        row["err_doc_url"] = resp["documentation_url"]
        row["err_status"] = resp["status"]
    else:
        row["shape"] = -1
        ovr["_response"] = resp

    if ovr:
        row["ovr"] = _cj(ovr)
    return row


def row_to_jsonl(row):
    """Convert one row dict (as produced by json_to_row or Parquet) into one JSONL line."""
    ovr = _pj(row["ovr"]) or {}
    shape = row["shape"]

    if "_url" in ovr:
        url = ovr["_url"]
    else:
        url = f"https://github.com/{row['owner']}/{row['repo']}/pull/{row['number']}.diff"

    if shape == ERROR_SHAPE:
        resp = {"message": row["err_message"],
                "documentation_url": row["err_doc_url"],
                "status": row["err_status"]}
    elif shape == -1:
        resp = ovr["_response"]
    else:
        resp = row["diff"]

    rec = {"method": "GET", "url": url, "body": None,
           "timestamp": row["timestamp"], "response": resp}
    for path, value in ovr.items():
        if not path.startswith("_"):
            _apply_ovr(rec, path, value)
    if "_response" in ovr:
        rec["response"] = ovr["_response"]
    return json.dumps(rec)


if __name__ == "__main__":
    sys.exit(run_cli(sys.argv, sys.modules[__name__]))
