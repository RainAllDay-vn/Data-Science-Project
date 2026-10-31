#!/usr/bin/env python3
"""Lossless JSONL <-> Parquet conversion for the GitHub issue-fetch logs
(data/logs/issues_get.jsonl).

Public API
----------
json_to_row(record)   one JSON record (dict, or one raw JSONL line) -> one row dict
row_to_jsonl(row)     one row dict -> one JSONL line
drain_to_parquet(log, parquet)
                      convert a JSONL log into Parquet and remove the drained
                      entries from the log (see contract below)

Round-trip contract: for every line ``L`` of the source file,

    json.loads(row_to_jsonl(json_to_row(L))) == json.loads(L)   # semantic
    row_to_jsonl(json_to_row(L)) == L                           # byte-identical

Round trip goes through a real Parquet write/read (arrow type coercion
included) in the ``roundtrip`` CLI.

Losslessness strategy
---------------------
Dropped from the row and reconstructed on the way back:
  * ``method == "GET"`` and ``body == null``                (request constants)
  * top-level ``url``            -> owner / repo / issue_number columns
  * ``response.*_url`` family    -> templates of ``repository_url`` + number
  * user URL family              -> templates of login / id
                                    (bots: app_slug / app_avatar_id are kept)
  * ``label.url``, milestone urls, ``reactions.url``, pull-request urls
  * ``gravatar_id == ""``, ``user_view_type == "public"``,
    ``issue_field_values == []``

Anything that violates a template is preserved verbatim in the ``ovr``
(overrides) JSON column and re-applied on the way back, so the round trip
never loses information.

Encoding rules
--------------
  * scalars use native Parquet types (int64 / bool / string, nullable)
  * ``title`` / ``body`` are plain strings (Parquet has no one-line limit)
  * nested objects (users, labels, milestone, github_app, ...) stay compact
    JSON strings, preserving key order exactly
  * ``shape`` records the exact key order of the response object, so the
    reconstructed JSONL line is byte-identical to the original

CLI
---
  python issues_get_log_conversion.py roundtrip [N]        # verify round trip (N = first N lines)
  python issues_get_log_conversion.py convert [IN] [OUT]   # JSONL -> Parquet
  python issues_get_log_conversion.py restore [IN] [OUT]   # Parquet -> JSONL
  python issues_get_log_conversion.py drain [IN] [OUT]     # JSONL -> Parquet, then truncate IN

Drain semantics (``drain_to_parquet``)
--------------------------------------
* the log must NOT be appended to while the drain runs (caller guarantees
  quiescence); a malformed line or round-trip mismatch aborts with both
  files untouched
* every batch is round-trip checked (arrow coercion included,
  ``row_to_jsonl(row) == original line``) *before* anything is published
* the parquet is published first — atomic ``os.replace`` of a tmp file; an
  existing parquet is appended to by streaming its row groups into the tmp —
  and the jsonl is truncated to 0 bytes only afterwards: data loss is
  impossible, a crash in the window between publish and truncate can
  re-drain one batch on the next run (duplicate rows, at-least-once)
* the jsonl file itself is never deleted; an empty file means fully
  consumed and future appends land at offset 0
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq

__all__ = ["json_to_row", "row_to_jsonl", "drain_to_parquet", "COLUMNS", "SCHEMA"]

DEFAULT_LOG = Path(__file__).resolve().parents[2] / "data" / "logs" / "issues_get.jsonl"
ROW_GROUP_SIZE = 8192
MAX_BATCH_BYTES = 64 * 2 ** 20

TOP_URL_RE = re.compile(r"^https://api\.github\.com/repos/([^/]+)/([^/]+)/issues/(\d+)$")
REPO_URL_RE = re.compile(r"^https://api\.github\.com/repos/([^/]+)/([^/]+)$")
BOT_HTML_RE = re.compile(r"^https://github\.com/apps/(.+)$")
BOT_AVATAR_RE = re.compile(r"^https://avatars\.githubusercontent\.com/in/(\d+)\?v=4$")

# --------------------------------------------------------------------------
# row schema
# --------------------------------------------------------------------------
COLUMNS = [
    "shape", "timestamp", "owner", "repo", "issue_number", "ovr",
    # issue scalars
    "id", "node_id", "number", "title", "body", "state", "state_reason",
    "locked", "active_lock_reason", "comments", "created_at", "updated_at",
    "closed_at", "author_association", "draft", "parent_issue_url",
    # nested objects (compact JSON columns)
    "user", "labels", "assignee", "assignees", "closed_by", "milestone",
    # reactions (flattened counts)
    "reactions_total", "reactions_plus1", "reactions_minus1",
    "reactions_laugh", "reactions_hooray", "reactions_confused",
    "reactions_heart", "reactions_rocket", "reactions_eyes",
    # sparse extras
    "pr_merged_at", "github_app", "issue_type",
    "sub_total", "sub_completed", "sub_percent",
    "deps_blocked_by", "deps_total_blocked_by", "deps_blocking",
    "deps_total_blocking", "pinned_comment",
    # error responses (404/410/403 rows)
    "err_message", "err_doc_url", "err_status",
]

_STR = pa.string()
_INT = pa.int64()
SCHEMA = pa.schema([
    ("shape", pa.int16()),
    ("timestamp", _STR), ("owner", _STR), ("repo", _STR),
    ("issue_number", _INT), ("ovr", _STR),
    ("id", _INT), ("node_id", _STR), ("number", _INT),
    ("title", _STR), ("body", _STR), ("state", _STR), ("state_reason", _STR),
    ("locked", pa.bool_()), ("active_lock_reason", _STR), ("comments", _INT),
    ("created_at", _STR), ("updated_at", _STR), ("closed_at", _STR),
    ("author_association", _STR), ("draft", pa.bool_()),
    ("parent_issue_url", _STR),
    ("user", _STR), ("labels", _STR), ("assignee", _STR), ("assignees", _STR),
    ("closed_by", _STR), ("milestone", _STR),
    ("reactions_total", _INT), ("reactions_plus1", _INT),
    ("reactions_minus1", _INT), ("reactions_laugh", _INT),
    ("reactions_hooray", _INT), ("reactions_confused", _INT),
    ("reactions_heart", _INT), ("reactions_rocket", _INT),
    ("reactions_eyes", _INT),
    ("pr_merged_at", _STR), ("github_app", _STR), ("issue_type", _STR),
    ("sub_total", _INT), ("sub_completed", _INT), ("sub_percent", _INT),
    ("deps_blocked_by", _STR), ("deps_total_blocked_by", _INT),
    ("deps_blocking", _STR), ("deps_total_blocking", _INT),
    ("pinned_comment", _STR),
    ("err_message", _STR), ("err_doc_url", _STR), ("err_status", _STR),
])

# --------------------------------------------------------------------------
# response key orders (shape ids) — preserve byte-identical key order
# --------------------------------------------------------------------------
_S_URLS = ("url", "repository_url", "labels_url", "comments_url", "events_url", "html_url")
_S_CORE = ("id", "node_id", "number", "title", "user", "labels", "state", "locked",
           "assignees", "milestone", "comments", "created_at", "updated_at",
           "closed_at", "assignee", "author_association")
_S_CLOSED = ("body", "closed_by")
_S_TAIL = ("reactions", "timeline_url", "performed_via_github_app", "state_reason")

RESPONSE_SHAPES = {
    0: _S_URLS + _S_CORE + ("issue_field_values", "type", "active_lock_reason",
                            "sub_issues_summary", "issue_dependencies_summary")
          + _S_CLOSED + _S_TAIL + ("pinned_comment",),
    1: _S_URLS + _S_CORE + ("active_lock_reason", "sub_issues_summary",
                            "issue_dependencies_summary") + _S_CLOSED + _S_TAIL
          + ("pinned_comment",),
    2: _S_URLS + _S_CORE + ("issue_field_values", "type", "active_lock_reason",
                            "draft", "pull_request") + _S_CLOSED + _S_TAIL,
    3: _S_URLS + _S_CORE + ("issue_field_values", "type", "active_lock_reason",
                            "sub_issues_summary", "parent_issue_url",
                            "issue_dependencies_summary") + _S_CLOSED + _S_TAIL
          + ("pinned_comment",),
    4: ("message", "documentation_url", "status"),  # error responses
    5: _S_URLS + _S_CORE + ("active_lock_reason", "draft", "pull_request")
          + _S_CLOSED + _S_TAIL,
    6: _S_URLS + _S_CORE + ("active_lock_reason", "sub_issues_summary",
                            "parent_issue_url", "issue_dependencies_summary")
          + _S_CLOSED + _S_TAIL + ("pinned_comment",),
}
SHAPE_ID = {v: k for k, v in RESPONSE_SHAPES.items()}
ERROR_SHAPE = 4

_REACT_ORDER = ("url", "total_count", "+1", "-1", "laugh", "hooray",
                "confused", "heart", "rocket", "eyes")
_REACT_COLS = {
    "total_count": "reactions_total", "+1": "reactions_plus1",
    "-1": "reactions_minus1", "laugh": "reactions_laugh",
    "hooray": "reactions_hooray", "confused": "reactions_confused",
    "heart": "reactions_heart", "rocket": "reactions_rocket",
    "eyes": "reactions_eyes",
}

# --------------------------------------------------------------------------
# cell helpers
# --------------------------------------------------------------------------
def _cj(v):
    """Compact JSON for nested-object columns (never contains a raw newline)."""
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False)


def _pj(v):
    """Decode a JSON-object column."""
    return None if v is None else json.loads(v)


def _apply_ovr(record, path, value):
    """Set record at a dotted path like response.assignees[2].avatar_url."""
    cur = record
    parts = path.split(".")
    for i, part in enumerate(parts):
        m = re.fullmatch(r"([^\[\]]+)\[(\d+)\]", part)
        if m:
            cur = cur[m.group(1)][int(m.group(2))]
        elif i < len(parts) - 1:
            cur = cur[part]
        else:
            cur[part] = value


# --------------------------------------------------------------------------
# user objects
# --------------------------------------------------------------------------
def _derive_user_urls(u):
    login = u["login"]
    q = quote(str(login), safe="")
    base = f"https://api.github.com/users/{q}"
    if u.get("type") == "Bot":
        html = f"https://github.com/apps/{u['app_slug']}" if "app_slug" in u else None
        avatar = (f"https://avatars.githubusercontent.com/in/{u['app_avatar_id']}?v=4"
                  if "app_avatar_id" in u else None)
    else:
        html = f"https://github.com/{login}"
        avatar = f"https://avatars.githubusercontent.com/u/{u['id']}?v=4"
    return {
        "url": base,
        "html_url": html,
        "avatar_url": avatar,
        "followers_url": f"{base}/followers",
        "following_url": f"{base}/following{{/other_user}}",
        "gists_url": f"{base}/gists{{/gist_id}}",
        "starred_url": f"{base}/starred{{/owner}}{{/repo}}",
        "subscriptions_url": f"{base}/subscriptions",
        "organizations_url": f"{base}/orgs",
        "repos_url": f"{base}/repos",
        "events_url": f"{base}/events{{/privacy}}",
        "received_events_url": f"{base}/received_events",
    }


def _compact_user(u, ovr, path):
    """Compact a GitHub user object; derivable URLs are dropped, the rest checked."""
    c = {"login": u["login"], "id": u["id"], "node_id": u["node_id"],
         "type": u["type"], "site_admin": u["site_admin"]}
    if u["type"] == "Bot":
        m = BOT_HTML_RE.fullmatch(u.get("html_url") or "")
        if m:
            c["app_slug"] = m.group(1)
        m = BOT_AVATAR_RE.fullmatch(u.get("avatar_url") or "")
        if m:
            c["app_avatar_id"] = int(m.group(1))
    if u.get("gravatar_id") != "":
        ovr[f"{path}.gravatar_id"] = u.get("gravatar_id")
    if u.get("user_view_type") != "public":
        ovr[f"{path}.user_view_type"] = u.get("user_view_type")
    for k, exp in _derive_user_urls(u).items():
        if u.get(k) != exp:
            ovr[f"{path}.{k}"] = u.get(k)
    return c


def _expand_user(c):
    if c is None:
        return None
    d = _derive_user_urls(c)
    return {"login": c["login"], "id": c["id"], "node_id": c["node_id"],
            "avatar_url": d["avatar_url"], "gravatar_id": "",
            "url": d["url"], "html_url": d["html_url"],
            "followers_url": d["followers_url"],
            "following_url": d["following_url"],
            "gists_url": d["gists_url"], "starred_url": d["starred_url"],
            "subscriptions_url": d["subscriptions_url"],
            "organizations_url": d["organizations_url"],
            "repos_url": d["repos_url"], "events_url": d["events_url"],
            "received_events_url": d["received_events_url"],
            "type": c["type"], "user_view_type": "public",
            "site_admin": c["site_admin"]}


# --------------------------------------------------------------------------
# labels / milestone
# --------------------------------------------------------------------------
def _compact_labels(labels, ovr, base):
    out = []
    for i, lb in enumerate(labels):
        c = {"id": lb["id"], "name": lb["name"], "node_id": lb["node_id"],
             "color": lb["color"], "default": lb["default"]}
        if lb.get("description") is not None:
            c["description"] = lb["description"]
        if lb.get("archived_at") is not None:
            c["archived_at"] = lb["archived_at"]
        if lb.get("archived_by") is not None:
            c["archived_by"] = _compact_user(lb["archived_by"], ovr,
                                             f"response.labels[{i}].archived_by")
        exp = f"{base}/labels/{quote(str(lb['name']), safe=':/()')}"
        if lb["url"] != exp:
            ovr[f"response.labels[{i}].url"] = lb["url"]
        out.append(c)
    return out


def _expand_labels(cells, base):
    out = []
    for c in cells:
        out.append({
            "id": c["id"], "node_id": c["node_id"],
            "url": f"{base}/labels/{quote(str(c['name']), safe=':/()')}",
            "name": c["name"], "color": c["color"], "default": c["default"],
            "description": c.get("description"),
            "archived_at": c.get("archived_at"),
            "archived_by": _expand_user(c["archived_by"]) if "archived_by" in c else None,
        })
    return out


def _compact_milestone(ms, ovr, base, co, cr):
    c = {k: v for k, v in ms.items() if k not in ("url", "html_url", "labels_url")}
    if c.get("creator") is not None:
        c["creator"] = _compact_user(c["creator"], ovr, "response.milestone.creator")
    num = ms["number"]
    for k, exp in (("url", f"{base}/milestones/{num}"),
                   ("html_url", f"https://github.com/{co}/{cr}/milestone/{num}"),
                   ("labels_url", f"{base}/milestones/{num}/labels{{/name}}")):
        if ms[k] != exp:
            ovr[f"response.milestone.{k}"] = ms[k]
    return c


def _expand_milestone(c, base, co, cr):
    c = dict(c)
    if c.get("creator") is not None:
        c["creator"] = _expand_user(c["creator"])
    num = c["number"]
    ms = {"url": f"{base}/milestones/{num}",
          "html_url": f"https://github.com/{co}/{cr}/milestone/{num}",
          "labels_url": f"{base}/milestones/{num}/labels{{/name}}"}
    ms.update(c)
    return ms


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def json_to_row(record):
    """Convert one JSON record (dict or raw JSONL line) into one row dict."""
    if isinstance(record, (str, bytes)):
        record = json.loads(record)
    ovr = {}
    row = dict.fromkeys(COLUMNS)

    # ---- top level ----
    if record.get("method") != "GET":
        ovr["method"] = record.get("method")
    if record.get("body") is not None:
        ovr["body"] = record.get("body")
    row["timestamp"] = record["timestamp"]
    url = record.get("url") or ""
    m = TOP_URL_RE.match(url)
    if m:
        row["owner"], row["repo"], row["issue_number"] = m.group(1), m.group(2), int(m.group(3))
        if f"https://api.github.com/repos/{row['owner']}/{row['repo']}/issues/{row['issue_number']}" != url:
            ovr["_url"] = url  # e.g. zero-padded issue numbers ("/issues/0000")
    else:
        ovr["_url"] = url

    resp = record["response"]
    shape = SHAPE_ID.get(tuple(resp.keys()), -1)
    row["shape"] = shape

    if shape == ERROR_SHAPE:
        row["err_message"] = resp["message"]
        row["err_doc_url"] = resp["documentation_url"]
        row["err_status"] = resp["status"]
        if ovr:
            row["ovr"] = _cj(ovr)
        return row

    if shape == -1:
        ovr["_response"] = resp
        row["ovr"] = _cj(ovr)
        return row

    base = resp["repository_url"]
    mm = REPO_URL_RE.fullmatch(base)
    co, cr = (mm.group(1), mm.group(2)) if mm else (None, None)
    if (co, cr) != (row["owner"], row["repo"]):
        ovr["response.repository_url"] = base
    num = resp["number"]

    # ---- derivable response urls ----
    kind = "pull" if "pull_request" in resp else "issues"
    for k, exp in (("url", f"{base}/issues/{num}"),
                   ("labels_url", f"{base}/issues/{num}/labels{{/name}}"),
                   ("comments_url", f"{base}/issues/{num}/comments"),
                   ("events_url", f"{base}/issues/{num}/events"),
                   ("html_url", f"https://github.com/{co}/{cr}/{kind}/{num}"),
                   ("timeline_url", f"{base}/issues/{num}/timeline")):
        if resp[k] != exp:
            ovr[f"response.{k}"] = resp[k]

    # ---- scalars (native types) ----
    row["id"] = resp["id"]
    row["node_id"] = resp["node_id"]
    row["number"] = num
    row["title"] = resp["title"]
    row["body"] = resp["body"]
    row["state"] = resp["state"]
    row["state_reason"] = resp["state_reason"]
    row["locked"] = resp["locked"]
    row["active_lock_reason"] = resp["active_lock_reason"]
    row["comments"] = resp["comments"]
    row["created_at"] = resp["created_at"]
    row["updated_at"] = resp["updated_at"]
    row["closed_at"] = resp["closed_at"]
    row["author_association"] = resp["author_association"]
    if "draft" in resp:
        row["draft"] = resp["draft"]
    if "parent_issue_url" in resp:
        row["parent_issue_url"] = resp["parent_issue_url"]

    # ---- nested objects ----
    row["user"] = _cj(_compact_user(resp["user"], ovr, "response.user"))
    if resp["labels"]:
        row["labels"] = _cj(_compact_labels(resp["labels"], ovr, base))
    if resp["assignee"] is not None:
        row["assignee"] = _cj(_compact_user(resp["assignee"], ovr, "response.assignee"))
    if resp["assignees"]:
        row["assignees"] = _cj([_compact_user(a, ovr, f"response.assignees[{i}]")
                                for i, a in enumerate(resp["assignees"])])
    if resp["closed_by"] is not None:
        row["closed_by"] = _cj(_compact_user(resp["closed_by"], ovr, "response.closed_by"))
    if resp["milestone"] is not None:
        row["milestone"] = _cj(_compact_milestone(resp["milestone"], ovr, base, co, cr))

    # ---- reactions ----
    r = resp["reactions"]
    for k, col in _REACT_COLS.items():
        row[col] = r[k]
    if r["url"] != f"{base}/issues/{num}/reactions":
        ovr["response.reactions.url"] = r["url"]

    # ---- sparse extras ----
    if "pull_request" in resp:
        pr = resp["pull_request"]
        row["pr_merged_at"] = pr["merged_at"]
        for k, exp in (("url", f"{base}/pulls/{num}"),
                       ("html_url", f"https://github.com/{co}/{cr}/pull/{num}"),
                       ("diff_url", f"https://github.com/{co}/{cr}/pull/{num}.diff"),
                       ("patch_url", f"https://github.com/{co}/{cr}/pull/{num}.patch")):
            if pr[k] != exp:
                ovr[f"response.pull_request.{k}"] = pr[k]
    if resp.get("performed_via_github_app") is not None:
        row["github_app"] = _cj(resp["performed_via_github_app"])
    if "type" in resp and resp["type"] is not None:
        row["issue_type"] = _cj(resp["type"])
    if "sub_issues_summary" in resp:
        s = resp["sub_issues_summary"]
        row["sub_total"] = s["total"]
        row["sub_completed"] = s["completed"]
        if type(s["percent_completed"]) is not int:
            raise ValueError(
                f"sub percent_completed is {type(s['percent_completed']).__name__}, "
                "SCHEMA expects int - update SCHEMA and row_to_jsonl")
        row["sub_percent"] = s["percent_completed"]
    if "issue_dependencies_summary" in resp:
        d = resp["issue_dependencies_summary"]
        row["deps_blocked_by"] = _cj(d["blocked_by"])
        row["deps_total_blocked_by"] = d["total_blocked_by"]
        row["deps_blocking"] = _cj(d["blocking"])
        row["deps_total_blocking"] = d["total_blocking"]
    if resp.get("pinned_comment") is not None:
        row["pinned_comment"] = _cj(resp["pinned_comment"])
    if "issue_field_values" in resp and resp["issue_field_values"] != []:
        ovr["response.issue_field_values"] = resp["issue_field_values"]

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
        url = f"https://api.github.com/repos/{row['owner']}/{row['repo']}/issues/{row['issue_number']}"

    if shape == ERROR_SHAPE:
        resp = {"message": row["err_message"],
                "documentation_url": row["err_doc_url"],
                "status": row["err_status"]}
    elif shape == -1:
        resp = ovr["_response"]
    else:
        keys = RESPONSE_SHAPES[shape]
        base = ovr.get("response.repository_url") \
            or f"https://api.github.com/repos/{row['owner']}/{row['repo']}"
        mm = REPO_URL_RE.fullmatch(base)
        co, cr = (mm.group(1), mm.group(2)) if mm else (None, None)
        num = row["number"]
        kind = "pull" if "pull_request" in keys else "issues"
        v = {
            "url": f"{base}/issues/{num}",
            "repository_url": base,
            "labels_url": f"{base}/issues/{num}/labels{{/name}}",
            "comments_url": f"{base}/issues/{num}/comments",
            "events_url": f"{base}/issues/{num}/events",
            "html_url": f"https://github.com/{co}/{cr}/{kind}/{num}",
            "id": row["id"],
            "node_id": row["node_id"],
            "number": num,
            "title": row["title"],
            "user": _expand_user(_pj(row["user"])),
            "labels": _expand_labels(_pj(row["labels"]) or [], base),
            "state": row["state"],
            "locked": row["locked"],
            "assignees": [_expand_user(u) for u in _pj(row["assignees"]) or []],
            "milestone": _expand_milestone(_pj(row["milestone"]), base, co, cr)
                         if row["milestone"] else None,
            "comments": row["comments"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "closed_at": row["closed_at"],
            "assignee": _expand_user(_pj(row["assignee"])),
            "author_association": row["author_association"],
            "active_lock_reason": row["active_lock_reason"],
            "body": row["body"],
            "closed_by": _expand_user(_pj(row["closed_by"])),
            "reactions": {k: (f"{base}/issues/{num}/reactions" if k == "url"
                             else row[_REACT_COLS[k]]) for k in _REACT_ORDER},
            "timeline_url": f"{base}/issues/{num}/timeline",
            "performed_via_github_app": _pj(row["github_app"]),
            "state_reason": row["state_reason"],
        }
        if "draft" in keys:
            v["draft"] = row["draft"]
        if "pull_request" in keys:
            v["pull_request"] = {
                "url": f"{base}/pulls/{num}",
                "html_url": f"https://github.com/{co}/{cr}/pull/{num}",
                "diff_url": f"https://github.com/{co}/{cr}/pull/{num}.diff",
                "patch_url": f"https://github.com/{co}/{cr}/pull/{num}.patch",
                "merged_at": row["pr_merged_at"],
            }
        if "issue_field_values" in keys:
            v["issue_field_values"] = ovr.get("response.issue_field_values", [])
        if "type" in keys:
            v["type"] = _pj(row["issue_type"])
        if "sub_issues_summary" in keys:
            v["sub_issues_summary"] = {
                "total": row["sub_total"],
                "completed": row["sub_completed"],
                "percent_completed": row["sub_percent"],
            }
        if "issue_dependencies_summary" in keys:
            v["issue_dependencies_summary"] = {
                "blocked_by": _pj(row["deps_blocked_by"]),
                "total_blocked_by": row["deps_total_blocked_by"],
                "blocking": _pj(row["deps_blocking"]),
                "total_blocking": row["deps_total_blocking"],
            }
        if "parent_issue_url" in keys:
            v["parent_issue_url"] = row["parent_issue_url"]
        if "pinned_comment" in keys:
            v["pinned_comment"] = _pj(row["pinned_comment"])

        resp = {k: v[k] for k in keys}

    rec = {"method": "GET", "url": url, "body": None,
           "timestamp": row["timestamp"], "response": resp}
    for path, value in ovr.items():
        if path not in ("_url", "_response"):
            _apply_ovr(rec, path, value)
    if "_response" in ovr:
        rec["response"] = ovr["_response"]
    return json.dumps(rec)


# --------------------------------------------------------------------------
# drain: JSONL -> Parquet + remove drained entries
# --------------------------------------------------------------------------
def _assert_schema_matches(path):
    have = pq.read_schema(path)
    if ([f.name for f in have] != [f.name for f in SCHEMA]
            or [f.type for f in have] != [f.type for f in SCHEMA]):
        raise ValueError(f"{path}: existing parquet schema does not match SCHEMA; "
                         "move it away or convert with a matching script version")


def _validated_table(batch):
    """Build an arrow table from [(lineno, line, row)] and round-trip check it.

    Returns (table, None) on success, or (None, (lineno, kind, detail)) on the
    first failure. The check reproduces each line through the real arrow
    coercion (table -> python -> jsonl) and requires byte-identity.
    """
    try:
        table = pa.Table.from_pylist([r for _, _, r in batch], schema=SCHEMA)
    except Exception as exc:
        return None, (batch[0][0], f"row -> parquet coercion failed ({exc})", "")
    for (lineno, line, _), back in zip(batch, table.to_pylist()):
        rebuilt = row_to_jsonl(back)
        if rebuilt != line:
            return None, (lineno, "round-trip mismatch", _first_diff(rebuilt, line))
    return table, None


def drain_to_parquet(log_path, parquet_path=None, batch_rows=ROW_GROUP_SIZE):
    """Convert ``log_path`` (JSONL) into ``parquet_path`` and remove the drained
    entries from the log. Returns the number of lines drained, or -1 on abort.

    See the module docstring ("Drain semantics") for the contract: the caller
    guarantees no appends during the run; batches are round-trip checked
    before publication; the parquet is published (atomic replace, appending
    to an existing file) before the log is truncated, so loss is impossible.
    """
    log_path = Path(log_path)
    parquet_path = (Path(parquet_path) if parquet_path is not None
                    else log_path.with_suffix(".parquet"))

    if not log_path.exists() or log_path.stat().st_size == 0:
        print(f"drain: {log_path} is missing or empty - nothing to do")
        return 0

    if parquet_path.exists():
        _assert_schema_matches(parquet_path)

    tmp = parquet_path.with_name(parquet_path.name + ".tmp")
    drained = 0
    fail = None       # (lineno, kind, detail)
    completed = False

    try:
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd",
                              compression_level=3) as writer:
            if parquet_path.exists():  # append: seed tmp with existing rows
                for rb in pq.ParquetFile(parquet_path).iter_batches(
                        batch_size=ROW_GROUP_SIZE):
                    writer.write_table(pa.Table.from_batches([rb], schema=SCHEMA))

            batch = []
            nbytes = 0
            consumed = 0
            with open(log_path, encoding="utf-8") as fh:
                for lineno, raw in enumerate(fh, 1):
                    consumed += len(raw.encode("utf-8"))
                    line = raw.rstrip("\n")
                    if not line:
                        continue
                    try:
                        row = json_to_row(line)
                    except Exception as exc:
                        fail = (lineno, f"malformed line ({exc})", line[:160])
                        break
                    batch.append((lineno, line, row))
                    nbytes += len(line)
                    if len(batch) >= batch_rows or nbytes >= MAX_BATCH_BYTES:
                        table, err = _validated_table(batch)
                        if err is not None:
                            fail = err
                            break
                        writer.write_table(table)
                        drained += len(batch)
                        batch, nbytes = [], 0
                if fail is None and batch:
                    table, err = _validated_table(batch)
                    if err is None:
                        writer.write_table(table)
                        drained += len(batch)
                    else:
                        fail = err
        completed = True
    finally:
        if completed and fail is None:
            os.replace(tmp, parquet_path)
        else:
            Path(tmp).unlink(missing_ok=True)

    if not (completed and fail is None):
        lineno, kind, detail = fail if fail else ("?", "unexpected error", "")
        print(f"drain ABORTED at line {lineno}: {kind} {detail}", file=sys.stderr)
        print("drain: no changes made (parquet and log untouched)", file=sys.stderr)
        return -1

    size = os.path.getsize(log_path)
    kept = 0
    if size == consumed:
        with open(log_path, "r+b") as f:
            f.truncate(0)
    elif size > consumed:
        # appends arrived while the log was being drained: atomically rewrite
        # the log with just the tail (bytes past the consumed offset)
        for _ in range(5):
            with open(log_path, "rb") as f:
                f.seek(consumed)
                tail = f.read()
            if os.path.getsize(log_path) == consumed + len(tail):
                tmp = Path(str(log_path) + ".drain.tmp")
                with open(tmp, "wb") as f:
                    f.write(tail)
                os.replace(tmp, log_path)
                kept = len(tail)
                break
        else:
            kept = -1
    else:
        kept = -1
    if kept > 0:
        tail = f"; {kept} bytes of new appends preserved"
    elif kept == 0:
        tail = "; log truncated"
    else:
        tail = ("; WARNING log not trimmed (concurrent appends did not settle) - "
                "drained lines are still present, do not re-drain before reconciling")
    print(f"drain: {drained} lines -> {parquet_path} "
          f"({os.path.getsize(parquet_path) / 1e6:.1f} MB){tail}")
    return drained


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _lines(path, limit=None):
    n = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if limit is not None and n >= limit:
                return
            line = line.rstrip("\n")
            if not line:
                continue
            n += 1
            yield line


def _first_diff(a, b, window=100):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            lo = max(0, i - 40)
            return f"@{i}: ...{a[lo:i + window]!r} != ...{b[lo:i + window]!r}"
    return f"length differs: {len(a)} vs {len(b)}"


def _cmd_roundtrip(path, limit=None):
    fd, tmp = tempfile.mkstemp(suffix=".parquet", dir="/tmp/codev")
    os.close(fd)
    try:
        total = byte_ok = dict_ok = bad = ovr_rows = 0
        json_chars = 0
        examples = []
        # pass 1: source -> real parquet file
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd", compression_level=3) as w:
            batch = []
            nbytes = 0
            for line in _lines(path, limit):
                row = json_to_row(line)
                batch.append(row)
                nbytes += len(line)
                if len(batch) >= ROW_GROUP_SIZE or nbytes >= MAX_BATCH_BYTES:
                    w.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                    batch, nbytes = [], 0
                total += 1
                json_chars += len(line) + 1
                if row["ovr"]:
                    ovr_rows += 1
            if batch:
                w.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
        # pass 2: parquet -> jsonl, compare against source in lockstep
        src = _lines(path, limit)
        pf = pq.ParquetFile(tmp)
        seen = 0
        for record_batches in pf.iter_batches(batch_size=ROW_GROUP_SIZE):
            for row in record_batches.to_pylist():
                line = next(src)
                seen += 1
                back = row_to_jsonl(row)
                if back == line:
                    byte_ok += 1
                else:
                    same = json.loads(back) == json.loads(line)
                    if same:
                        dict_ok += 1
                    else:
                        bad += 1
                    if len(examples) < 5:
                        examples.append((seen,
                                         "dict-equal but not byte-identical" if same else "MISMATCH",
                                         _first_diff(back, line)))
        parquet_chars = os.path.getsize(tmp)
        print(f"lines checked      : {total}")
        print(f"byte-identical     : {byte_ok} ({byte_ok / total:.2%})" if total else "no lines")
        print(f"dict-equal only    : {dict_ok}")
        print(f"FAILED             : {bad}")
        print(f"rows using ovr     : {ovr_rows}")
        if total:
            print(f"size (bytes)       : jsonl={json_chars} parquet={parquet_chars} "
                  f"ratio={parquet_chars / json_chars:.2%}")
        for lineno, kind, detail in examples:
            print(f"  row {lineno}: {kind} {detail}")
        return 0 if bad == 0 and dict_ok == 0 else 1
    finally:
        os.unlink(tmp)


def _cmd_convert(src, dst):
    n = 0
    tmp = Path(str(dst) + ".tmp")
    with pq.ParquetWriter(tmp, SCHEMA, compression="zstd", compression_level=3) as w:
        batch = []
        nbytes = 0
        for line in _lines(src):
            batch.append(json_to_row(line))
            nbytes += len(line)
            n += 1
            if len(batch) >= ROW_GROUP_SIZE or nbytes >= MAX_BATCH_BYTES:
                w.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                batch, nbytes = [], 0
        if batch:
            w.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    os.replace(tmp, dst)
    print(f"wrote {n} rows -> {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)")
    return 0


def _cmd_restore(src, dst):
    n = 0
    pf = pq.ParquetFile(src)
    with open(dst, "w", encoding="utf-8") as out:
        for record_batches in pf.iter_batches(batch_size=ROW_GROUP_SIZE):
            for row in record_batches.to_pylist():
                out.write(row_to_jsonl(row) + "\n")
                n += 1
    print(f"wrote {n} lines -> {dst}")
    return 0


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "roundtrip"
    if cmd == "roundtrip":
        limit = int(argv[2]) if len(argv) > 2 else None
        return _cmd_roundtrip(DEFAULT_LOG, limit)
    if cmd == "convert":
        src = Path(argv[2]) if len(argv) > 2 else DEFAULT_LOG
        dst = Path(argv[3]) if len(argv) > 3 else src.with_suffix(".parquet")
        return _cmd_convert(src, dst)
    if cmd == "restore":
        src = Path(argv[2]) if len(argv) > 2 else DEFAULT_LOG.with_suffix(".parquet")
        dst = Path(argv[3]) if len(argv) > 3 else src.with_suffix(".restored.jsonl")
        return _cmd_restore(src, dst)
    if cmd == "drain":
        src = Path(argv[2]) if len(argv) > 2 else DEFAULT_LOG
        dst = Path(argv[3]) if len(argv) > 3 else src.with_suffix(".parquet")
        return 0 if drain_to_parquet(src, dst) >= 0 else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
