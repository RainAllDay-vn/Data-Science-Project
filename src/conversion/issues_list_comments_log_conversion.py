#!/usr/bin/env python3
"""Lossless JSONL <-> Parquet conversion for the GitHub issue-comment list logs
(data/logs/issues_list_comments.jsonl).

Each line records one paginated
``GET /repos/{owner}/{repo}/issues/{n}/comments?per_page=..&page=..`` request;
``response`` is an array of comment objects (or a 3-key error object).

One row per log line (one page). Comment items are compacted (template URLs
dropped, users compacted, reactions URL derived) into the ``items`` JSON
column with the per-item key order recorded in ``item_shape``; the URL query
string is kept verbatim in ``query``.

Public API
----------
json_to_row(record)   one JSON record (dict, or one raw JSONL line) -> one row dict
row_to_jsonl(row)     one row dict -> one JSONL line

Round-trip contract: for every line ``L`` of the (cleaned) source file,
``row_to_jsonl(json_to_row(L)) == L`` (byte-identical). See
``log_conversion_base.py`` for the shared machinery and drain semantics.

CLI
---
  python issues_list_comments_log_conversion.py roundtrip [N]        # verify round trip
  python issues_list_comments_log_conversion.py convert [IN] [OUT]   # JSONL -> Parquet
  python issues_list_comments_log_conversion.py restore [IN] [OUT]   # Parquet -> JSONL
  python issues_list_comments_log_conversion.py drain [IN] [OUT]     # JSONL -> Parquet, then truncate IN
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pyarrow as pa

from log_conversion_base import (_apply_ovr, _cj, _compact_user, _expand_user,
                                 _pj, run_cli)

__all__ = ["json_to_row", "row_to_jsonl", "COLUMNS", "SCHEMA"]

DEFAULT_LOG = (Path(__file__).resolve().parents[2] / "data" / "logs"
               / "issues_list_comments.jsonl")

ILC_URL_RE = re.compile(
    r"^https://api\.github\.com/repos/([^/]+)/([^/]+)/issues/(\d+)/comments\?(.*)$")
ERROR_SHAPE = 1

_STR = pa.string()
COLUMNS = [
    "shape", "timestamp", "owner", "repo", "number", "query",
    "items", "item_shape", "ovr",
    "err_message", "err_doc_url", "err_status",
]
SCHEMA = pa.schema([
    ("shape", pa.int16()),
    ("timestamp", _STR), ("owner", _STR), ("repo", _STR),
    ("number", pa.int64()), ("query", _STR),
    ("items", _STR), ("item_shape", pa.list_(pa.int16())), ("ovr", _STR),
    ("err_message", _STR), ("err_doc_url", _STR), ("err_status", _STR),
])

_ERROR_KEYS = ("message", "documentation_url", "status")

_ITEM_BASE = ("url", "html_url", "issue_url", "id", "node_id", "user",
              "created_at", "updated_at", "body", "author_association",
              "reactions", "performed_via_github_app", "minimized")
ITEM_SHAPES = {
    0: _ITEM_BASE[:10] + ("pin",) + _ITEM_BASE[10:],
    1: _ITEM_BASE,
}
SHAPE_ID = {v: k for k, v in ITEM_SHAPES.items()}


def _item_urls(base, co, cr, num, cid):
    return {
        "url": f"{base}/issues/comments/{cid}",
        "html_url": f"https://github.com/{co}/{cr}/issues/{num}#issuecomment-{cid}",
        "issue_url": f"{base}/issues/{num}",
    }


def _compact_item(it, i, ovr, base, co, cr, num):
    shape = SHAPE_ID.get(tuple(it.keys()), -1)
    if shape == -1:
        raise ValueError(f"comment item {i} has unknown key order")
    cid = it["id"]
    exp = _item_urls(base, co, cr, num, cid)
    c = {}
    for k, v in it.items():
        if k in exp:
            if v != exp[k]:
                ovr[f"response[{i}].{k}"] = v
        elif k == "user":
            c["user"] = _compact_user(v, ovr, f"response[{i}].user")
        elif k == "reactions":
            rurl = f"{base}/issues/comments/{cid}/reactions"
            if v.get("url") != rurl:
                ovr[f"response[{i}].reactions.url"] = v.get("url")
            c["reactions"] = {kk: vv for kk, vv in v.items() if kk != "url"}
        else:
            c[k] = v
    return shape, c


def _expand_item(shape, c, base, co, cr, num):
    keys = ITEM_SHAPES[shape]
    cid = c["id"]
    v = _item_urls(base, co, cr, num, cid)
    v.update({
        "id": cid,
        "node_id": c["node_id"],
        "user": _expand_user(c.get("user")),
        "created_at": c["created_at"],
        "updated_at": c["updated_at"],
        "body": c["body"],
        "author_association": c["author_association"],
    })
    if "pin" in keys:
        v["pin"] = c.get("pin")
    v["reactions"] = {"url": f"{base}/issues/comments/{cid}/reactions",
                      **c["reactions"]}
    v["performed_via_github_app"] = c.get("performed_via_github_app")
    v["minimized"] = c.get("minimized")
    return {k: v[k] for k in keys}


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
    m = ILC_URL_RE.match(url)
    if m:
        row["owner"], row["repo"], row["number"], row["query"] = (
            m.group(1), m.group(2), int(m.group(3)), m.group(4))
        if (f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
                f"/issues/{row['number']}/comments?{row['query']}") != url:
            ovr["_url"] = url
    else:
        ovr["_url"] = url

    resp = record["response"]
    if isinstance(resp, dict) and tuple(resp.keys()) == _ERROR_KEYS:
        row["shape"] = ERROR_SHAPE
        row["err_message"] = resp["message"]
        row["err_doc_url"] = resp["documentation_url"]
        row["err_status"] = resp["status"]
    elif isinstance(resp, list):
        base = f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
        co, cr, num = row["owner"], row["repo"], row["number"]
        shapes = []
        compact = []
        for i, it in enumerate(resp):
            s, c = _compact_item(it, i, ovr, base, co, cr, num)
            shapes.append(s)
            compact.append(c)
        row["shape"] = 0
        row["items"] = _cj(compact)
        row["item_shape"] = shapes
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
        url = (f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
               f"/issues/{row['number']}/comments?{row['query']}")

    if shape == ERROR_SHAPE:
        resp = {"message": row["err_message"],
                "documentation_url": row["err_doc_url"],
                "status": row["err_status"]}
    elif shape == -1:
        resp = ovr["_response"]
    else:
        base = f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
        co, cr, num = row["owner"], row["repo"], row["number"]
        compact = _pj(row["items"]) or []
        shapes = row["item_shape"] or []
        resp = [_expand_item(s, c, base, co, cr, num)
                for s, c in zip(shapes, compact)]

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
