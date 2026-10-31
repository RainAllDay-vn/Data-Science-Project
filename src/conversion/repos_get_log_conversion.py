#!/usr/bin/env python3
"""Lossless JSONL <-> Parquet conversion for the GitHub repo-fetch logs
(data/logs/repos_get.jsonl).

Each line records one ``GET https://api.github.com/repos/{owner}/{repo}``
request; ``response`` is a repository object (~45 template-derivable URL
fields dropped and rebuilt on the way back), or a 3-key error object.

The residual repository object keeps its original key order; derived URL
blocks are re-inserted at the anchor keys ``description`` / ``created_at`` /
``homepage``. Nested ``owner`` / ``organization`` / ``license`` /
``parent`` / ``source`` objects are compacted recursively.

Public API
----------
json_to_row(record)   one JSON record (dict, or one raw JSONL line) -> one row dict
row_to_jsonl(row)     one row dict -> one JSONL line

Round-trip contract: for every line ``L`` of the (cleaned) source file,
``row_to_jsonl(json_to_row(L)) == L`` (byte-identical). See
``log_conversion_base.py`` for the shared machinery and drain semantics.

CLI
---
  python repos_get_log_conversion.py roundtrip [N]        # verify round trip (N = first N lines)
  python repos_get_log_conversion.py convert [IN] [OUT]   # JSONL -> Parquet
  python repos_get_log_conversion.py restore [IN] [OUT]   # Parquet -> JSONL
  python repos_get_log_conversion.py drain [IN] [OUT]     # JSONL -> Parquet, then truncate IN
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pyarrow as pa

from log_conversion_base import (_apply_ovr, _cj, _compact_repo, _expand_repo,
                                 _pj, run_cli)

__all__ = ["json_to_row", "row_to_jsonl", "COLUMNS", "SCHEMA"]

DEFAULT_LOG = Path(__file__).resolve().parents[2] / "data" / "logs" / "repos_get.jsonl"

REPO_URL_RE = re.compile(r"^https://api\.github\.com/repos/([^/]+)/([^/]+)$")
SHAPE_REPO = 0
ERROR_SHAPE = 1

_STR = pa.string()
COLUMNS = [
    "shape", "timestamp", "owner", "repo", "repo_obj", "ovr",
    "err_message", "err_doc_url", "err_status",
]
SCHEMA = pa.schema([
    ("shape", pa.int16()),
    ("timestamp", _STR), ("owner", _STR), ("repo", _STR),
    ("repo_obj", _STR), ("ovr", _STR),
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
    m = REPO_URL_RE.match(url)
    if m:
        row["owner"], row["repo"] = m.group(1), m.group(2)
        if f"https://api.github.com/repos/{row['owner']}/{row['repo']}" != url:
            ovr["_url"] = url
    else:
        ovr["_url"] = url

    resp = record["response"]
    if isinstance(resp, dict) and tuple(resp.keys()) == _ERROR_KEYS:
        row["shape"] = ERROR_SHAPE
        row["err_message"] = resp["message"]
        row["err_doc_url"] = resp["documentation_url"]
        row["err_status"] = resp["status"]
    elif isinstance(resp, dict) and "id" in resp and "owner" in resp:
        row["shape"] = SHAPE_REPO
        row["repo_obj"] = _cj(_compact_repo(resp, ovr, "response"))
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
        url = f"https://api.github.com/repos/{row['owner']}/{row['repo']}"

    if shape == ERROR_SHAPE:
        resp = {"message": row["err_message"],
                "documentation_url": row["err_doc_url"],
                "status": row["err_status"]}
    elif shape == -1:
        resp = ovr["_response"]
    else:
        resp = _expand_repo(_pj(row["repo_obj"]))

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
