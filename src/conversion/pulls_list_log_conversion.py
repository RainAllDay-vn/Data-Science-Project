#!/usr/bin/env python3
"""Lossless JSONL <-> Parquet conversion for the GitHub pull-request list logs
(data/logs/pulls_list.jsonl).

Each line records one paginated
``GET /repos/{owner}/{repo}/pulls?per_page=..&direction=..&sort=..&state=..&page=..``
request; ``response`` is an array of pull-request objects (or a 3-key error
object).

One row per log line (one page). PR items are compacted (10 template URL
fields + the whole ``_links`` object dropped, users/labels/milestone
compacted, ``head``/``base`` reduced to ref/sha/user/repo with ``label``
derived, ``statuses_url`` derived from ``merge_commit_sha`` or ``head.sha``)
into the ``items`` JSON column with the per-item key order recorded in
``item_shape``. Repositories that were renamed redirect to their new name:
when the item URLs use a different repo than the request URL, the item base
is stored once per page in ``ovr["_base"]``.

Public API
----------
json_to_row(record)   one JSON record (dict, or one raw JSONL line) -> one row dict
row_to_jsonl(row)     one row dict -> one JSONL line

Round-trip contract: for every line ``L`` of the (cleaned) source file,
``row_to_jsonl(json_to_row(L)) == L`` (byte-identical). See
``log_conversion_base.py`` for the shared machinery and drain semantics.

CLI
---
  python pulls_list_log_conversion.py roundtrip [N]        # verify round trip
  python pulls_list_log_conversion.py convert [IN] [OUT]   # JSONL -> Parquet
  python pulls_list_log_conversion.py restore [IN] [OUT]   # Parquet -> JSONL
  python pulls_list_log_conversion.py drain [IN] [OUT]     # JSONL -> Parquet, then truncate IN
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pyarrow as pa

from log_conversion_base import (_apply_ovr, _cj, _compact_labels, _compact_milestone,
                                 _compact_repo, _compact_user, _expand_labels,
                                 _expand_milestone, _expand_repo, _expand_user,
                                 _pj, _split_base, run_cli)

__all__ = ["json_to_row", "row_to_jsonl", "COLUMNS", "SCHEMA"]

DEFAULT_LOG = (Path(__file__).resolve().parents[2] / "data" / "logs"
               / "pulls_list.jsonl")

PULLS_URL_RE = re.compile(r"^https://api\.github\.com/repos/([^/]+)/([^/]+)/pulls\?(.*)$")
ERROR_SHAPE = 1

_STR = pa.string()
COLUMNS = [
    "shape", "timestamp", "owner", "repo", "query",
    "items", "item_shape", "ovr",
    "err_message", "err_doc_url", "err_status",
]
SCHEMA = pa.schema([
    ("shape", pa.int16()),
    ("timestamp", _STR), ("owner", _STR), ("repo", _STR), ("query", _STR),
    ("items", _STR), ("item_shape", pa.list_(pa.int16())), ("ovr", _STR),
    ("err_message", _STR), ("err_doc_url", _STR), ("err_status", _STR),
])

_ERROR_KEYS = ("message", "documentation_url", "status")

_KEYS_36 = ("url", "id", "node_id", "html_url", "diff_url", "patch_url",
            "issue_url", "number", "state", "locked", "title", "user", "body",
            "created_at", "updated_at", "closed_at", "merged_at",
            "merge_commit_sha", "assignees", "requested_reviewers",
            "requested_teams", "labels", "milestone", "draft", "commits_url",
            "review_comments_url", "review_comment_url", "comments_url",
            "statuses_url", "head", "base", "_links", "author_association",
            "auto_merge", "assignee", "active_lock_reason")
ITEM_SHAPES = {
    0: _KEYS_36,
    1: _KEYS_36[:32] + ("stack",) + _KEYS_36[32:],
    2: _KEYS_36[:34] + ("stack",) + _KEYS_36[34:],
}
SHAPE_ID = {v: k for k, v in ITEM_SHAPES.items()}


def _compact_head(h, ovr, path):
    if not isinstance(h, dict) or tuple(h.keys()) != ("label", "ref", "sha", "user", "repo"):
        raise ValueError(f"{path} has unexpected key order")
    exp_label = f'{h["user"]["login"]}:{h["ref"]}' if h.get("user") else None
    if h["label"] != exp_label:
        ovr[f"{path}.label"] = h["label"]
    c = {"ref": h["ref"], "sha": h["sha"]}
    if h["user"] is not None or "user" in h and h["user"] is None:
        c["user"] = _compact_user(h["user"], ovr, f"{path}.user")
    if h["repo"] is not None:
        c["repo"] = _compact_repo(h["repo"], ovr, f"{path}.repo")
    else:
        c["repo"] = None
    return c


def _expand_head(c):
    user = _expand_user(c.get("user"))
    label = f'{c["user"]["login"]}:{c["ref"]}' if c.get("user") else None
    v = {"label": label, "ref": c["ref"], "sha": c["sha"], "user": user,
         "repo": _expand_repo(c["repo"]) if c["repo"] is not None else None}
    return v


def _compact_item(it, i, ovr, base, co, cr):
    shape = SHAPE_ID.get(tuple(it.keys()), -1)
    if shape == -1:
        raise ValueError(f"pull item {i} has unknown key order")
    num = it["number"]
    st_sha = it["head"]["sha"]
    exp = {
        "url": f"{base}/pulls/{num}",
        "html_url": f"https://github.com/{co}/{cr}/pull/{num}",
        "diff_url": f"https://github.com/{co}/{cr}/pull/{num}.diff",
        "patch_url": f"https://github.com/{co}/{cr}/pull/{num}.patch",
        "issue_url": f"{base}/issues/{num}",
        "commits_url": f"{base}/pulls/{num}/commits",
        "review_comments_url": f"{base}/pulls/{num}/comments",
        "review_comment_url": f"{base}/pulls/comments{{/number}}",
        "comments_url": f"{base}/issues/{num}/comments",
        "statuses_url": f"{base}/statuses/{st_sha}",
    }
    c = {}
    for k, v in it.items():
        if k in exp:
            if v != exp[k]:
                ovr[f"response[{i}].{k}"] = v
        elif k == "_links":
            exp_links = {
                "self": f"{base}/pulls/{num}",
                "html": f"https://github.com/{co}/{cr}/pull/{num}",
                "issue": f"{base}/issues/{num}",
                "comments": f"{base}/issues/{num}/comments",
                "review_comments": f"{base}/pulls/{num}/comments",
                "review_comment": f"{base}/pulls/comments{{/number}}",
                "commits": f"{base}/pulls/{num}/commits",
                "statuses": f"{base}/statuses/{st_sha}",
            }
            if tuple(v.keys()) != tuple(exp_links):
                raise ValueError(f"pull item {i} _links has unexpected key order")
            for lk, lv in v.items():
                if lv != {"href": exp_links[lk]}:
                    ovr[f"response[{i}]._links.{lk}"] = lv
        elif k == "user":
            c["user"] = _compact_user(v, ovr, f"response[{i}].user")
        elif k == "assignee":
            c["assignee"] = _compact_user(v, ovr, f"response[{i}].assignee")
        elif k == "assignees":
            c["assignees"] = [_compact_user(u, ovr, f"response[{i}].assignees[{j}]")
                              for j, u in enumerate(v)]
        elif k == "requested_reviewers":
            c["requested_reviewers"] = [
                _compact_user(u, ovr, f"response[{i}].requested_reviewers[{j}]")
                for j, u in enumerate(v)]
        elif k == "labels":
            c["labels"] = _compact_labels(v, ovr, base, f"response[{i}].labels")
        elif k == "milestone":
            c["milestone"] = (_compact_milestone(v, ovr, base, co, cr,
                                                 f"response[{i}].milestone")
                              if v is not None else None)
        elif k == "head":
            c["head"] = _compact_head(v, ovr, f"response[{i}].head")
        elif k == "base":
            c["base"] = _compact_head(v, ovr, f"response[{i}].base")
        elif k == "auto_merge":
            if v is None:
                c["auto_merge"] = None
            else:
                am = dict(v)
                am["enabled_by"] = _compact_user(
                    v["enabled_by"], ovr, f"response[{i}].auto_merge.enabled_by")
                c["auto_merge"] = am
        else:
            c[k] = v
    return shape, c


def _expand_item(shape, c, base, co, cr):
    keys = ITEM_SHAPES[shape]
    num = c["number"]
    st_sha = c["head"]["sha"]
    v = {
        "url": f"{base}/pulls/{num}",
        "id": c["id"],
        "node_id": c["node_id"],
        "html_url": f"https://github.com/{co}/{cr}/pull/{num}",
        "diff_url": f"https://github.com/{co}/{cr}/pull/{num}.diff",
        "patch_url": f"https://github.com/{co}/{cr}/pull/{num}.patch",
        "issue_url": f"{base}/issues/{num}",
        "number": num,
        "state": c["state"],
        "locked": c["locked"],
        "title": c["title"],
        "user": _expand_user(c["user"]),
        "body": c["body"],
        "created_at": c["created_at"],
        "updated_at": c["updated_at"],
        "closed_at": c["closed_at"],
        "merged_at": c["merged_at"],
        "merge_commit_sha": c["merge_commit_sha"],
        "assignees": [_expand_user(u) for u in c["assignees"]],
        "requested_reviewers": [_expand_user(u) for u in c["requested_reviewers"]],
        "requested_teams": c["requested_teams"],
        "labels": _expand_labels(c["labels"] or [], base),
        "milestone": (_expand_milestone(c["milestone"], base, co, cr)
                      if c["milestone"] is not None else None),
        "draft": c["draft"],
        "commits_url": f"{base}/pulls/{num}/commits",
        "review_comments_url": f"{base}/pulls/{num}/comments",
        "review_comment_url": f"{base}/pulls/comments{{/number}}",
        "comments_url": f"{base}/issues/{num}/comments",
        "statuses_url": f"{base}/statuses/{st_sha}",
        "head": _expand_head(c["head"]),
        "base": _expand_head(c["base"]),
        "author_association": c["author_association"],
        "auto_merge": (dict(c["auto_merge"], enabled_by=_expand_user(
            c["auto_merge"]["enabled_by"])) if c["auto_merge"] is not None else None),
        "assignee": _expand_user(c["assignee"]),
        "active_lock_reason": c["active_lock_reason"],
        "_links": {
            "self": {"href": f"{base}/pulls/{num}"},
            "html": {"href": f"https://github.com/{co}/{cr}/pull/{num}"},
            "issue": {"href": f"{base}/issues/{num}"},
            "comments": {"href": f"{base}/issues/{num}/comments"},
            "review_comments": {"href": f"{base}/pulls/{num}/comments"},
            "review_comment": {"href": f"{base}/pulls/comments{{/number}}"},
            "commits": {"href": f"{base}/pulls/{num}/commits"},
            "statuses": {"href": f"{base}/statuses/{st_sha}"},
        },
    }
    if "stack" in keys:
        v["stack"] = c.get("stack")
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
    m = PULLS_URL_RE.match(url)
    if m:
        row["owner"], row["repo"], row["query"] = m.group(1), m.group(2), m.group(3)
        if (f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
                f"/pulls?{row['query']}") != url:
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
            item_base = first["url"].rsplit(f"/pulls/{first['number']}", 1)[0]
        if item_base and item_base != req_base:
            ovr["_base"] = item_base
        base = item_base or req_base
        co, cr = _split_base(base)
        shapes = []
        compact = []
        for i, it in enumerate(resp):
            s, c = _compact_item(it, i, ovr, base, co, cr)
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
               f"/pulls?{row['query']}")

    if shape == ERROR_SHAPE:
        resp = {"message": row["err_message"],
                "documentation_url": row["err_doc_url"],
                "status": row["err_status"]}
    elif shape == -1:
        resp = ovr["_response"]
    else:
        req_base = f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
        base = ovr.get("_base") or req_base
        co, cr = _split_base(base)
        compact = _pj(row["items"]) or []
        shapes = row["item_shape"] or []
        resp = [_expand_item(s, c, base, co, cr) for s, c in zip(shapes, compact)]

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
