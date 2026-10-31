#!/usr/bin/env python3
"""Shared machinery for the data/logs JSONL <-> Parquet conversion scripts.

Every collector log line is one JSON record with the envelope

    {"method": "GET", "url": ..., "body": null, "timestamp": ..., "response": ...}

written by ``src/collect/helpers/api_client.py::_write_log``. The per-type
conversion scripts (``*_log_conversion.py``) define

    COLUMNS, SCHEMA, json_to_row(record) -> row dict, row_to_jsonl(row) -> line
    DEFAULT_LOG

and delegate their CLI to :func:`run_cli`, which provides the ``roundtrip``,
``convert``, ``restore`` and ``drain`` commands.

Round-trip contract: for every line ``L`` of the (cleaned) source file,

    row_to_jsonl(json_to_row(L)) == L     # byte-identical

Cleaned means: trailing newline removed and a leading run of NUL bytes
dropped (a filesystem hole left by a crashed writer; the JSON record after
the hole is intact and is the data that gets converted - the NULs themselves
are corruption noise and are not preserved).

Losslessness strategy (as in ``issues_get_log_conversion.py``): constants and
template-derivable URLs are dropped from the rows and reconstructed on the
way back; every deviation from a template is captured in the ``ovr`` JSON
column and re-applied via :func:`_apply_ovr`, so the round trip never loses
information. Unknown structures abort conversion (drain never publishes a
line that fails its byte-identical round-trip check).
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

ROW_GROUP_SIZE = 8192
MAX_BATCH_BYTES = 64 * 2 ** 20
COMPRESSION = "zstd"
COMPRESSION_LEVEL = 3

BOT_HTML_RE = re.compile(r"^https://github\.com/apps/(.+)$")
BOT_AVATAR_RE = re.compile(r"^https://avatars\.githubusercontent\.com/in/(\d+)\?v=4$")


# --------------------------------------------------------------------------
# json cells / ovr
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


def _first_diff(a, b, window=100):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            lo = max(0, i - 40)
            return f"@{i}: ...{a[lo:i + window]!r} != ...{b[lo:i + window]!r}"
    return f"length differs: {len(a)} vs {len(b)}"


def clean_line(raw):
    """One raw file line -> one JSONL line (newline stripped, NUL-holes removed)."""
    line = raw.rstrip("\n")
    if line.startswith("\x00"):
        i = line.find("{")
        if i < 0:
            raise ValueError("line contains only NUL bytes")
        line = line[i:]
    return line


def _lines(path, limit=None):
    n = 0
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            if limit is not None and n >= limit:
                return
            line = clean_line(raw)
            if not line:
                continue
            n += 1
            yield line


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
    if u is None:
        return None
    if not u:
        return {}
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
    for k, exp in _derive_user_urls(c).items():
        if u.get(k) != exp:
            ovr[f"{path}.{k}"] = u.get(k)
    return c


def _expand_user(c):
    if c is None:
        return None
    if not c:
        return {}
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
def _compact_labels(labels, ovr, base, path):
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
                                             f"{path}[{i}].archived_by")
        exp = f"{base}/labels/{quote(str(lb['name']), safe=':/()')}"
        if lb["url"] != exp:
            ovr[f"{path}[{i}].url"] = lb["url"]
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


def _compact_milestone(ms, ovr, base, co, cr, path):
    c = {k: v for k, v in ms.items() if k not in ("url", "html_url", "labels_url")}
    if c.get("creator") is not None:
        c["creator"] = _compact_user(c["creator"], ovr, f"{path}.creator")
    num = ms["number"]
    for k, exp in (("url", f"{base}/milestones/{num}"),
                   ("html_url", f"https://github.com/{co}/{cr}/milestone/{num}"),
                   ("labels_url", f"{base}/milestones/{num}/labels{{/name}}")):
        if ms[k] != exp:
            ovr[f"{path}.{k}"] = ms[k]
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
# repository objects
# --------------------------------------------------------------------------
_REPO_URL_SUFFIX = (
    ("forks_url", "/forks"),
    ("keys_url", "/keys{/key_id}"),
    ("collaborators_url", "/collaborators{/collaborator}"),
    ("teams_url", "/teams"),
    ("hooks_url", "/hooks"),
    ("issue_events_url", "/issues/events{/number}"),
    ("events_url", "/events"),
    ("assignees_url", "/assignees{/user}"),
    ("branches_url", "/branches{/branch}"),
    ("tags_url", "/tags"),
    ("blobs_url", "/git/blobs{/sha}"),
    ("git_tags_url", "/git/tags{/sha}"),
    ("git_refs_url", "/git/refs{/sha}"),
    ("trees_url", "/git/trees{/sha}"),
    ("statuses_url", "/statuses/{sha}"),
    ("languages_url", "/languages"),
    ("stargazers_url", "/stargazers"),
    ("contributors_url", "/contributors"),
    ("subscribers_url", "/subscribers"),
    ("subscription_url", "/subscription"),
    ("commits_url", "/commits{/sha}"),
    ("git_commits_url", "/git/commits{/sha}"),
    ("comments_url", "/comments{/number}"),
    ("issue_comment_url", "/issues/comments{/number}"),
    ("contents_url", "/contents/{+path}"),
    ("compare_url", "/compare/{base}...{head}"),
    ("merges_url", "/merges"),
    ("archive_url", "/{archive_format}{/ref}"),
    ("downloads_url", "/downloads"),
    ("issues_url", "/issues{/number}"),
    ("pulls_url", "/pulls{/number}"),
    ("milestones_url", "/milestones{/number}"),
    ("notifications_url", "/notifications{?since,all,participating}"),
    ("labels_url", "/labels{/name}"),
    ("releases_url", "/releases{/id}"),
    ("deployments_url", "/deployments"),
)
_REPO_URL_ORDER = tuple(k for k, _ in _REPO_URL_SUFFIX)
_REPO_GIT_ORDER = ("git_url", "ssh_url", "clone_url", "svn_url")


def _repo_urls(full_name):
    base = f"https://api.github.com/repos/{full_name}"
    d = {"url": base, "html_url": f"https://github.com/{full_name}",
         "git_url": f"git://github.com/{full_name}.git",
         "ssh_url": f"git@github.com:{full_name}.git",
         "clone_url": f"https://github.com/{full_name}.git",
         "svn_url": f"https://github.com/{full_name}"}
    for k, sfx in _REPO_URL_SUFFIX:
        d[k] = base + sfx
    return d


def _compact_license(lic, ovr, path):
    if lic is None:
        return None
    if "key" not in lic or "url" not in lic:
        ovr[f"{path}.license"] = lic
        return None
    exp = None if lic["key"] == "other" else f"https://api.github.com/licenses/{lic['key']}"
    if lic.get("url") != exp:
        ovr[f"{path}.license.url"] = lic.get("url")
    return {k: v for k, v in lic.items() if k != "url"}


def _expand_license(c):
    if c is None:
        return None
    url = None if c["key"] == "other" else f"https://api.github.com/licenses/{c['key']}"
    return {"key": c["key"], "name": c["name"], "spdx_id": c["spdx_id"],
            "url": url, "node_id": c["node_id"]}


def _compact_repo(repo, ovr, path):
    """Residual repo dict: template URLs dropped, users/license/parent compacted.

    Requires the anchor keys 'description', 'created_at' and 'homepage' to be
    present (they are in every repository object observed in the logs).
    """
    for anchor in ("description", "created_at", "homepage"):
        if anchor not in repo:
            raise ValueError(f"repo object at {path} lacks anchor key {anchor!r}")
    fn = f'{repo["owner"]["login"]}/{repo["name"]}'
    exp = _repo_urls(fn)
    missing = [k for k in exp if k not in repo]
    if missing:
        raise ValueError(f"repo object at {path} lacks template url keys: {missing}")
    c = {}
    for k, v in repo.items():
        if k in exp:
            if v != exp[k]:
                ovr[f"{path}.{k}"] = v
        elif k == "owner":
            c["owner"] = _compact_user(v, ovr, f"{path}.owner")
        elif k == "organization":
            c["organization"] = _compact_user(v, ovr, f"{path}.organization")
        elif k == "license":
            c["license"] = _compact_license(v, ovr, path)
        elif k == "parent":
            c["parent"] = _compact_repo(v, ovr, f"{path}.parent")
        elif k == "source":
            c["source"] = _compact_repo(v, ovr, f"{path}.source")
        else:
            c[k] = v
    return c


def _expand_repo(c):
    fn = f'{c["owner"]["login"]}/{c["name"]}'
    exp = _repo_urls(fn)
    out = {}
    for k, v in c.items():
        if k == "description":
            out["html_url"] = exp["html_url"]
        elif k == "created_at":
            out["url"] = exp["url"]
            for dk in _REPO_URL_ORDER:
                out[dk] = exp[dk]
        elif k == "homepage":
            for dk in _REPO_GIT_ORDER:
                out[dk] = exp[dk]
        if k == "owner":
            out["owner"] = _expand_user(v)
        elif k == "organization":
            out["organization"] = _expand_user(v)
        elif k == "license":
            out["license"] = _expand_license(v)
        elif k == "parent":
            out["parent"] = _expand_repo(v)
        elif k == "source":
            out["source"] = _expand_repo(v)
        else:
            out[k] = v
    return out


def _split_base(base):
    """'https://api.github.com/repos/{owner}/{repo}' -> (owner, repo)."""
    m = re.fullmatch(r"https://api\.github\.com/repos/([^/]+)/([^/]+)", base)
    if not m:
        raise ValueError(f"unparseable item base {base!r}")
    return m.group(1), m.group(2)


# --------------------------------------------------------------------------
# generic parquet operations (spec = module with COLUMNS/SCHEMA/json_to_row/row_to_jsonl)
# --------------------------------------------------------------------------
def _assert_schema_matches(path, schema):
    have = pq.read_schema(path)
    if ([f.name for f in have] != [f.name for f in schema]
            or [f.type for f in have] != [f.type for f in schema]):
        raise ValueError(f"{path}: existing parquet schema does not match SCHEMA; "
                         "move it away or convert with a matching script version")


def _validated_table(batch, schema, row_to_jsonl):
    """Build an arrow table from [(lineno, line, row)] and round-trip check it.

    Returns (table, None) on success, or (None, (lineno, kind, detail)) on the
    first failure. The check reproduces each line through the real arrow
    coercion (table -> python -> jsonl) and requires byte-identity.
    """
    try:
        table = pa.Table.from_pylist([r for _, _, r in batch], schema=schema)
    except Exception as exc:
        return None, (batch[0][0], f"row -> parquet coercion failed ({exc})", "")
    for (lineno, line, _), back in zip(batch, table.to_pylist()):
        rebuilt = row_to_jsonl(back)
        if rebuilt != line:
            return None, (lineno, "round-trip mismatch", _first_diff(rebuilt, line))
    return table, None


def drain_to_parquet(spec, log_path, parquet_path=None, batch_rows=ROW_GROUP_SIZE):
    """Convert ``log_path`` (JSONL) into ``parquet_path`` and remove the drained
    entries from the log. Returns the number of lines drained, or -1 on abort.

    Contract: the caller guarantees no appends during the run; batches are
    round-trip checked before publication; the parquet is published (atomic
    replace, appending to an existing file) before the log is truncated, so
    data loss is impossible. See ``issues_get_log_conversion.py`` for details.
    """
    schema = spec.SCHEMA
    json_to_row, row_to_jsonl = spec.json_to_row, spec.row_to_jsonl
    log_path = Path(log_path)
    parquet_path = (Path(parquet_path) if parquet_path is not None
                    else log_path.with_suffix(".parquet"))

    if not log_path.exists() or log_path.stat().st_size == 0:
        print(f"drain: {log_path} is missing or empty - nothing to do")
        return 0

    if parquet_path.exists():
        _assert_schema_matches(parquet_path, schema)

    tmp = parquet_path.with_name(parquet_path.name + ".tmp")
    drained = 0
    fail = None       # (lineno, kind, detail)
    completed = False

    try:
        with pq.ParquetWriter(tmp, schema, compression=COMPRESSION,
                              compression_level=COMPRESSION_LEVEL) as writer:
            if parquet_path.exists():  # append: seed tmp with existing rows
                for rb in pq.ParquetFile(parquet_path).iter_batches(
                        batch_size=ROW_GROUP_SIZE):
                    writer.write_table(pa.Table.from_batches([rb], schema=schema))

            batch = []
            nbytes = 0
            consumed = 0
            with open(log_path, encoding="utf-8") as fh:
                for lineno, raw in enumerate(fh, 1):
                    consumed += len(raw.encode("utf-8"))
                    try:
                        line = clean_line(raw)
                    except ValueError as exc:
                        fail = (lineno, f"corrupt line ({exc})", raw[:80])
                        break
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
                        table, err = _validated_table(batch, schema, row_to_jsonl)
                        if err is not None:
                            fail = err
                            break
                        writer.write_table(table)
                        drained += len(batch)
                        batch, nbytes = [], 0
                if fail is None and batch:
                    table, err = _validated_table(batch, schema, row_to_jsonl)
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


def _cmd_roundtrip(spec, path, limit=None):
    fd, tmp = tempfile.mkstemp(suffix=".parquet", dir="/tmp/codev")
    os.close(fd)
    try:
        total = byte_ok = dict_ok = bad = ovr_rows = 0
        json_chars = 0
        examples = []
        schema = spec.SCHEMA
        json_to_row, row_to_jsonl = spec.json_to_row, spec.row_to_jsonl
        with pq.ParquetWriter(tmp, schema, compression=COMPRESSION,
                              compression_level=COMPRESSION_LEVEL) as w:
            batch = []
            nbytes = 0
            for line in _lines(path, limit):
                row = json_to_row(line)
                batch.append(row)
                nbytes += len(line)
                if len(batch) >= ROW_GROUP_SIZE or nbytes >= MAX_BATCH_BYTES:
                    w.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch, nbytes = [], 0
                total += 1
                json_chars += len(line) + 1
                if row["ovr"]:
                    ovr_rows += 1
            if batch:
                w.write_table(pa.Table.from_pylist(batch, schema=schema))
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


def _cmd_convert(spec, src, dst):
    n = 0
    schema = spec.SCHEMA
    tmp = Path(str(dst) + ".tmp")
    with pq.ParquetWriter(tmp, schema, compression=COMPRESSION,
                          compression_level=COMPRESSION_LEVEL) as w:
        batch = []
        nbytes = 0
        for line in _lines(src):
            batch.append(spec.json_to_row(line))
            nbytes += len(line)
            n += 1
            if len(batch) >= ROW_GROUP_SIZE or nbytes >= MAX_BATCH_BYTES:
                w.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch, nbytes = [], 0
        if batch:
            w.write_table(pa.Table.from_pylist(batch, schema=schema))
    os.replace(tmp, dst)
    print(f"wrote {n} rows -> {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)")
    return 0


def _cmd_restore(spec, src, dst):
    n = 0
    pf = pq.ParquetFile(src)
    with open(dst, "w", encoding="utf-8") as out:
        for record_batches in pf.iter_batches(batch_size=ROW_GROUP_SIZE):
            for row in record_batches.to_pylist():
                out.write(spec.row_to_jsonl(row) + "\n")
                n += 1
    print(f"wrote {n} lines -> {dst}")
    return 0


def run_cli(argv, spec):
    """CLI entrypoint for the per-type conversion scripts."""
    cmd = argv[1] if len(argv) > 1 else "roundtrip"
    if cmd == "roundtrip":
        limit = int(argv[2]) if len(argv) > 2 else None
        return _cmd_roundtrip(spec, spec.DEFAULT_LOG, limit)
    if cmd == "convert":
        src = Path(argv[2]) if len(argv) > 2 else spec.DEFAULT_LOG
        dst = Path(argv[3]) if len(argv) > 3 else src.with_suffix(".parquet")
        return _cmd_convert(spec, src, dst)
    if cmd == "restore":
        src = Path(argv[2]) if len(argv) > 2 else spec.DEFAULT_LOG.with_suffix(".parquet")
        dst = Path(argv[3]) if len(argv) > 3 else src.with_suffix(".restored.jsonl")
        return _cmd_restore(spec, src, dst)
    if cmd == "drain":
        src = Path(argv[2]) if len(argv) > 2 else spec.DEFAULT_LOG
        dst = Path(argv[3]) if len(argv) > 3 else src.with_suffix(".parquet")
        return 0 if drain_to_parquet(spec, src, dst) >= 0 else 1
    print(spec.__doc__)
    return 2
