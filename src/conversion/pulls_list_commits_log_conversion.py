#!/usr/bin/env python3
"""Lossless JSONL <-> Parquet conversion for the GitHub PR-commit list logs
(data/logs/pulls_list_commits.jsonl).

Each line records one paginated
``GET /repos/{owner}/{repo}/pulls/{n}/commits?per_page=..&page=..`` request;
``response`` is an array of commit objects (or a 3-key error object).

One row per log line (one page). Commit items are compacted (item/commit/
tree/parents template URLs dropped, author/committer users compacted) into
the ``items`` JSON column with the per-item key order recorded in
``item_shape``. The potentially large ``verification.signature`` /
``verification.payload`` PGP blocks are preserved verbatim.

Public API
----------
json_to_row(record)   one JSON record (dict, or one raw JSONL line) -> one row dict
row_to_jsonl(row)     one row dict -> one JSONL line

Round-trip contract: for every line ``L`` of the (cleaned) source file,
``row_to_jsonl(json_to_row(L)) == L`` (byte-identical). See
``log_conversion_base.py`` for the shared machinery and drain semantics.

CLI
---
  python pulls_list_commits_log_conversion.py roundtrip [N]        # verify round trip
  python pulls_list_commits_log_conversion.py convert [IN] [OUT]   # JSONL -> Parquet
  python pulls_list_commits_log_conversion.py restore [IN] [OUT]   # Parquet -> JSONL
  python pulls_list_commits_log_conversion.py drain [IN] [OUT]     # JSONL -> Parquet, then truncate IN
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pyarrow as pa

from log_conversion_base import (_apply_ovr, _cj, _compact_user, _expand_user,
                                 _pj, _split_base, run_cli)

__all__ = ["json_to_row", "row_to_jsonl", "COLUMNS", "SCHEMA"]

DEFAULT_LOG = (Path(__file__).resolve().parents[2] / "data" / "logs"
               / "pulls_list_commits.jsonl")

PLC_URL_RE = re.compile(
    r"^https://api\.github\.com/repos/([^/]+)/([^/]+)/pulls/(\d+)/commits\?(.*)$")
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
ITEM_SHAPES = {
    0: ("sha", "node_id", "commit", "url", "html_url", "comments_url",
        "author", "committer", "parents"),
    1: ("sha", "node_id", "commit", "url", "html_url", "comments_url",
        "author", "committer", "parents", "pusher"),
}
SHAPE_ID = {v: k for k, v in ITEM_SHAPES.items()}


def _compact_commit(commit, ovr, path, base, sha):
    if tuple(commit.keys()) not in (
            ("author", "committer", "message", "tree", "url",
             "comment_count", "verification"),
            ("author", "committer", "message", "tree", "url",
             "comment_count", "verification", "pusher")):
        raise ValueError(f"{path} has unexpected key order")
    exp_url = f"{base}/git/commits/{sha}"
    if commit["url"] != exp_url:
        ovr[f"{path}.url"] = commit["url"]
    c = {}
    for k, v in commit.items():
        if k == "url":
            continue
        if k == "tree":
            exp_tree = f"{base}/git/trees/{v['sha']}"
            if tuple(v.keys()) != ("sha", "url"):
                raise ValueError(f"{path}.tree has unexpected key order")
            if v["url"] != exp_tree:
                ovr[f"{path}.tree.url"] = v["url"]
            c["tree"] = {"sha": v["sha"]}
        else:
            c[k] = v
    return c


def _expand_commit(c, base, sha):
    commit = {}
    for k, v in c.items():
        if k == "tree":
            commit["tree"] = {"sha": v["sha"],
                              "url": f"{base}/git/trees/{v['sha']}"}
        elif k == "comment_count":
            commit["url"] = f"{base}/git/commits/{sha}"
            commit["comment_count"] = v
        else:
            commit[k] = v
    return commit


def _compact_item(it, i, ovr, base, co, cr, num):
    shape = SHAPE_ID.get(tuple(it.keys()), -1)
    if shape == -1:
        raise ValueError(f"commit item {i} has unknown key order")
    sha = it["sha"]
    exp = {
        "url": f"{base}/commits/{sha}",
        "html_url": f"https://github.com/{co}/{cr}/commit/{sha}",
        "comments_url": f"{base}/commits/{sha}/comments",
    }
    c = {}
    for k, v in it.items():
        if k in exp:
            if v != exp[k]:
                ovr[f"response[{i}].{k}"] = v
        elif k == "commit":
            c["commit"] = _compact_commit(v, ovr, f"response[{i}].commit", base, sha)
        elif k == "author":
            c["author"] = _compact_user(v, ovr, f"response[{i}].author")
        elif k == "committer":
            c["committer"] = _compact_user(v, ovr, f"response[{i}].committer")
        elif k == "pusher":
            c["pusher"] = _compact_user(v, ovr, f"response[{i}].pusher")
        elif k == "parents":
            c["parents"] = []
            for j, p in enumerate(v):
                if tuple(p.keys()) != ("sha", "url", "html_url"):
                    raise ValueError(
                        f"response[{i}].parents[{j}] has unexpected key order")
                exp_p = {"url": f"{base}/commits/{p['sha']}",
                         "html_url": f"https://github.com/{co}/{cr}/commit/{p['sha']}"}
                if p["url"] != exp_p["url"]:
                    ovr[f"response[{i}].parents[{j}].url"] = p["url"]
                if p["html_url"] != exp_p["html_url"]:
                    ovr[f"response[{i}].parents[{j}].html_url"] = p["html_url"]
                c["parents"].append({"sha": p["sha"]})
        else:
            c[k] = v
    return shape, c


def _expand_item(shape, c, base, co, cr, num):
    sha = c["sha"]
    v = {
        "sha": sha,
        "node_id": c["node_id"],
        "commit": _expand_commit(c["commit"], base, sha),
        "url": f"{base}/commits/{sha}",
        "html_url": f"https://github.com/{co}/{cr}/commit/{sha}",
        "comments_url": f"{base}/commits/{sha}/comments",
        "author": _expand_user(c["author"]),
        "committer": _expand_user(c["committer"]),
        "parents": [{"sha": p["sha"],
                     "url": f"{base}/commits/{p['sha']}",
                     "html_url": f"https://github.com/{co}/{cr}/commit/{p['sha']}"}
                    for p in c["parents"]],
    }
    if "pusher" in c:
        v["pusher"] = _expand_user(c["pusher"])
    return {k: v[k] for k in ITEM_SHAPES[shape]}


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
    m = PLC_URL_RE.match(url)
    if m:
        row["owner"], row["repo"], row["number"], row["query"] = (
            m.group(1), m.group(2), int(m.group(3)), m.group(4))
        if (f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
                f"/pulls/{row['number']}/commits?{row['query']}") != url:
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
        req_base = f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
        item_base = None
        if resp:
            first = resp[0]
            item_base = first["url"].rsplit(f"/commits/{first['sha']}", 1)[0]
        if item_base and item_base != req_base:
            ovr["_base"] = item_base
        base = item_base or req_base
        co, cr = _split_base(base)
        num = row["number"]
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
               f"/pulls/{row['number']}/commits?{row['query']}")

    if shape == ERROR_SHAPE:
        resp = {"message": row["err_message"],
                "documentation_url": row["err_doc_url"],
                "status": row["err_status"]}
    elif shape == -1:
        resp = ovr["_response"]
    else:
        base = ovr.get("_base") or \
            f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
        co, cr = _split_base(base)
        num = row["number"]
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
