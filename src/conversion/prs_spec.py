#!/usr/bin/env python3
"""Lossless JSONL <-> Parquet conversion for the collected PR datasets
(data/prs/*-prs.jsonl).

Each line is one raw GitHub pull-request API object enriched by
``src/collect/helpers/print_pulls.py`` with a trailing ``resolved_issues``
key and written via ``json.dumps`` (default separators). Two top-level key
shapes exist (36 canonical keys, or those plus a ``stack`` key after
``auto_merge``), always with ``resolved_issues`` appended last.

One row per record:
  - shape      item key-shape id (0 = canonical, 1 = stack after auto_merge)
  - owner/repo parsed from the record ``url`` (``.../repos/{owner}/{repo}/pulls/N``)
  - number     pull-request number (also kept inside ``item``)
  - item       compacted record: the 10 template URL fields and the whole
               ``_links`` object are dropped (reconstructed from
               ``owner``/``repo``/``number``/``head.sha`` on restore), users,
               labels, milestones and ``head``/``base`` are compacted;
               deviations from the templates are captured in ``ovr``
  - resolved_issues  default-separator JSON encoding of the trailing list
  - ovr        JSON object of deviations applied back on restore (dotted
               paths with optional ``[i]`` indexing); a truncated or
               malformed ``head.repo``/``base.repo`` that cannot be compacted
               is stored raw under ``<path>.repo``

Public API
----------
json_to_row(record)   one JSON record (dict, or one raw JSONL line) -> one row dict
row_to_jsonl(row)     one row dict -> one JSONL line

Round-trip contract: for every line ``L`` of the (cleaned) source file,
``row_to_jsonl(json_to_row(L)) == L`` (byte-identical). Unknown structures
abort conversion (the caller keeps the source JSONL).

CLI
---
  python prs_spec.py roundtrip [N]        # verify round trip
  python prs_spec.py convert [IN] [OUT]   # JSONL -> Parquet
  python prs_spec.py restore [IN] [OUT]   # Parquet -> JSONL
  python prs_spec.py drain [IN] [OUT]     # JSONL -> Parquet, then truncate IN
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pyarrow as pa

from log_conversion_base import (_apply_ovr, _cj, _compact_labels,
                                 _compact_milestone, _compact_repo,
                                 _compact_user, _expand_labels,
                                 _expand_milestone, _expand_repo,
                                 _expand_user, _pj, _split_base, run_cli)
from pulls_list_log_conversion import ITEM_SHAPES

__all__ = ["json_to_row", "row_to_record", "row_to_jsonl", "COLUMNS",
           "SCHEMA"]

DEFAULT_LOG = (Path(__file__).resolve().parents[2] / "data" / "prs"
               / "aiohttp-prs.jsonl")

PR_URL_RE = re.compile(
    r"^(https://api\.github\.com/repos/[^/]+/[^/]+)/pulls/(\d+)$")

# base 36-key shape from pulls_list_log_conversion ITEM_SHAPES, plus the
# trailing resolved_issues key added by print_pulls.
_PRS_SHAPES = {sid: keys + ("resolved_issues",)
               for sid, keys in ITEM_SHAPES.items()}
SHAPE_ID = {keys: sid for sid, keys in _PRS_SHAPES.items()}

_STR = pa.string()
COLUMNS = ["shape", "owner", "repo", "number", "item", "resolved_issues",
           "ovr"]
SCHEMA = pa.schema([
    ("shape", pa.int16()), ("owner", _STR), ("repo", _STR),
    ("number", pa.int64()), ("item", _STR), ("resolved_issues", _STR),
    ("ovr", _STR),
])


def _compact_pull(it, ovr):
    """Compacted residual of one PR record (template URLs / _links dropped).

    Raises ValueError on unknown key orders. ``base``/``head`` repos that
    lack the anchor keys required by ``_compact_repo`` are stored raw in
    ``ovr["<path>.repo"]`` instead of aborting.
    """
    num = it["number"]
    st_sha = it["head"]["sha"]
    base = None
    m = PR_URL_RE.match(it.get("url") or "")
    if m:
        base = m.group(1)
        if int(m.group(2)) != num:
            raise ValueError("url pull number does not match record number")
    if base is None:
        raise ValueError(f"unparseable record url {it.get('url')!r}")
    co, cr = _split_base(base)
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
        if k == "resolved_issues":
            continue
        if k in exp:
            if v != exp[k]:
                ovr[k] = v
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
                raise ValueError("_links has unexpected key order")
            for lk, lv in v.items():
                if lv != {"href": exp_links[lk]}:
                    ovr[f"_links.{lk}"] = lv
        elif k == "user":
            c["user"] = _compact_user(v, ovr, "user")
        elif k == "assignee":
            c["assignee"] = _compact_user(v, ovr, "assignee")
        elif k == "assignees":
            c["assignees"] = None if v is None else [
                _compact_user(u, ovr, f"assignees[{j}]")
                for j, u in enumerate(v)]
        elif k == "requested_reviewers":
            c["requested_reviewers"] = None if v is None else [
                _compact_user(u, ovr, f"requested_reviewers[{j}]")
                for j, u in enumerate(v)]
        elif k == "labels":
            c["labels"] = None if v is None else _compact_labels(
                v, ovr, base, "labels")
        elif k == "milestone":
            c["milestone"] = (_compact_milestone(v, ovr, base, co, cr,
                                                 "milestone")
                              if v is not None else None)
        elif k in ("head", "base"):
            if not isinstance(v, dict) or tuple(v.keys()) != (
                    "label", "ref", "sha", "user", "repo"):
                raise ValueError(f"{k} has unexpected key order")
            exp_label = (f'{v["user"]["login"]}:{v["ref"]}'
                         if v.get("user") else None)
            if v["label"] != exp_label:
                ovr[f"{k}.label"] = v["label"]
            ch = {"ref": v["ref"], "sha": v["sha"]}
            if "user" in v:
                ch["user"] = _compact_user(v["user"], ovr, f"{k}.user")
            if v.get("repo") is None:
                ch["repo"] = None
            else:
                try:
                    ch["repo"] = _compact_repo(v["repo"], ovr, f"{k}.repo")
                except ValueError:
                    ovr[f"{k}.repo"] = v["repo"]
                    ch["repo"] = None
            c[k] = ch
        elif k == "auto_merge":
            if v is None:
                c["auto_merge"] = None
            else:
                am = dict(v)
                am["enabled_by"] = _compact_user(v["enabled_by"], ovr,
                                                 "auto_merge.enabled_by")
                c["auto_merge"] = am
        else:
            c[k] = v
    return c, base


def _expand_head(c, base, co, cr):
    user = _expand_user(c.get("user"))
    label = f'{c["user"]["login"]}:{c["ref"]}' if c.get("user") else None
    repo = c.get("repo")
    return {"label": label, "ref": c["ref"], "sha": c["sha"], "user": user,
            "repo": _expand_repo(repo) if repo is not None else None}


def json_to_row(record):
    """Convert one JSON record (dict or raw JSONL line) into one row dict."""
    if isinstance(record, (str, bytes)):
        record = json.loads(record)
    keys = tuple(record.keys())
    shape = SHAPE_ID.get(keys, -1)
    if shape == -1:
        raise ValueError(f"unknown key order: {keys}")
    ovr = {}
    compact, base = _compact_pull(record, ovr)
    co, cr = _split_base(base)
    row = {
        "shape": shape,
        "owner": co,
        "repo": cr,
        "number": record["number"],
        "item": _cj(compact),
        "resolved_issues": json.dumps(record["resolved_issues"]),
        "ovr": _cj(ovr) if ovr else None,
    }
    return row


def row_to_record(row):
    """Convert one row dict (as produced by json_to_row or Parquet) into the raw record dict."""
    ovr = _pj(row.get("ovr")) or {}
    shape = row["shape"]
    keys = _PRS_SHAPES[shape]
    base = f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
    co, cr = row["owner"], row["repo"]
    c = _pj(row["item"]) or {}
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
        "assignees": (None if c["assignees"] is None
                      else [_expand_user(u) for u in c["assignees"]]),
        "requested_reviewers": (None if c["requested_reviewers"] is None
                                else [_expand_user(u)
                                      for u in c["requested_reviewers"]]),
        "requested_teams": c["requested_teams"],
        "labels": (None if c["labels"] is None
                   else _expand_labels(c["labels"], base)),
        "milestone": (_expand_milestone(c["milestone"], base, co, cr)
                      if c["milestone"] is not None else None),
        "draft": c["draft"],
        "commits_url": f"{base}/pulls/{num}/commits",
        "review_comments_url": f"{base}/pulls/{num}/comments",
        "review_comment_url": f"{base}/pulls/comments{{/number}}",
        "comments_url": f"{base}/issues/{num}/comments",
        "statuses_url": f"{base}/statuses/{st_sha}",
        "head": _expand_head(c["head"], base, co, cr),
        "base": _expand_head(c["base"], base, co, cr),
        "author_association": c["author_association"],
        "auto_merge": (dict(c["auto_merge"], enabled_by=_expand_user(
            c["auto_merge"]["enabled_by"]))
            if c["auto_merge"] is not None else None),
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
        "resolved_issues": json.loads(row["resolved_issues"] or "[]"),
    }
    if "stack" in keys:
        v["stack"] = c.get("stack")
    rec = {k: v[k] for k in keys}
    for path, value in ovr.items():
        _apply_ovr(rec, path, value)
    return rec


def row_to_jsonl(row):
    """Convert one row dict (as produced by json_to_row or Parquet) into one JSONL line."""
    return json.dumps(row_to_record(row))


if __name__ == "__main__":
    sys.exit(run_cli(sys.argv, sys.modules[__name__]))
