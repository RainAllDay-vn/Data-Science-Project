#!/usr/bin/env python3
"""Migrate the collected datasets (data/prs, data/tasks) from JSONL to Parquet.

For every ``data/prs/<repo>-prs.jsonl`` a ``<repo>-prs.parquet`` is written
(via ``prs_spec``), and for every ``data/tasks/<repo>-task-instances.jsonl.all``
a ``<repo>-task-instances.parquet`` (via ``task_instances_spec``).

Safety contract:
  - every batch is round-trip verified (byte-identical JSONL reconstruction)
    *before* the parquet file is published atomically;
  - on any failure the source JSONL is left untouched and the repo is
    reported - failed repos simply stay JSONL so no information is lost;
  - only after a file is converted (or a valid parquet already exists) is
    the source JSONL removed;
  - the redundant filtered ``<repo>-task-instances.jsonl`` (strict subset of
    the ``.all`` file: records with a non-empty ``test_patch``) is removed
    once the repo's parquet exists and is valid;
  - re-running is idempotent.

Usage:
  convert_dataset_to_parquet.py                 migrate everything pending
  convert_dataset_to_parquet.py --only aiohttp django
  convert_dataset_to_parquet.py --check         verify only, touch nothing
  convert_dataset_to_parquet.py --status        show pending/converted state
  convert_dataset_to_parquet.py --restore aiohttp   parquet -> {stem}.restored.jsonl
  convert_dataset_to_parquet.py --clean         remove .tmp.<pid> debris in
                                                data/prs and .part files in
                                                data/tasks (pid-checked)
"""
import argparse
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

CONV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CONV_DIR))

import prs_spec  # noqa: E402
import task_instances_spec  # noqa: E402
from log_conversion_base import (  # noqa: E402
    MAX_BATCH_BYTES, ROW_GROUP_SIZE, clean_line)

ROOT = CONV_DIR.parents[1]
PRS_DIR = ROOT / "data" / "prs"
TASKS_DIR = ROOT / "data" / "tasks"

COMPRESSION = "zstd"
COMPRESSION_LEVEL = 3

DATASETS = {
    "prs": {
        "dir": PRS_DIR,
        "spec": prs_spec,
        "glob": "*-prs.jsonl",
        "target": lambda src: src.with_suffix(".parquet"),
    },
    "tasks": {
        "dir": TASKS_DIR,
        "spec": task_instances_spec,
        "glob": "*-task-instances.jsonl.all",
        "target": lambda src: Path(str(src)[:-len(".jsonl.all")] + ".parquet"),
    },
}
FILTERED_SUFFIX = "-task-instances.jsonl"   # derived subset of the .all file


def human(n):
    if n >= 1e9:
        return f"{n / 1e9:.2f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.1f} MB"
    return f"{n / 1e3:.1f} KB"


def parquet_ok(path):
    try:
        pq.ParquetFile(path).metadata
        return True
    except Exception:
        return False


def convert_file(spec, src, dst, delete_source=True, publish=True):
    """JSONL -> Parquet with per-batch byte-identical verification.

    Returns (rows, None) on success (dst published; src deleted when
    delete_source), or (None, (lineno, kind, detail)) on failure (nothing
    written).
    """
    schema = spec.SCHEMA
    json_to_row, row_to_jsonl = spec.json_to_row, spec.row_to_jsonl
    fd, tmp = tempfile.mkstemp(suffix=".parquet.tmp",
                               dir=str(dst.parent))
    os.close(fd)
    rows = 0
    fail = None

    def _fail(lineno, kind, detail):
        return (lineno, kind, detail)

    try:
        with pq.ParquetWriter(tmp, schema, compression=COMPRESSION,
                              compression_level=COMPRESSION_LEVEL) as writer:
            batch = []
            nbytes = 0

            def flush():
                nonlocal batch, nbytes, rows, fail
                if fail is not None or not batch:
                    return
                try:
                    table = pa.Table.from_pylist(
                        [r for _, _, r in batch], schema=schema)
                except Exception as exc:
                    fail = _fail(batch[0][0],
                                 f"row -> parquet coercion failed ({exc})", "")
                    return
                for (lineno, line, _), back in zip(
                        batch, table.to_pylist()):
                    rebuilt = row_to_jsonl(back)
                    if rebuilt != line:
                        fail = _fail(lineno, "round-trip mismatch",
                                     _first_diff(rebuilt, line))
                        return
                writer.write_table(table)
                rows += len(batch)
                batch, nbytes = [], 0

            with open(src, encoding="utf-8") as fh:
                for lineno, raw in enumerate(fh, 1):
                    if fail is not None:
                        break
                    try:
                        line = clean_line(raw)
                    except ValueError as exc:
                        fail = _fail(lineno, f"corrupt line ({exc})",
                                     raw[:80])
                        break
                    if not line:
                        continue
                    try:
                        row = json_to_row(line)
                    except Exception as exc:
                        fail = _fail(lineno, f"malformed line ({exc})",
                                     line[:160])
                        break
                    batch.append((lineno, line, row))
                    nbytes += len(line)
                    if len(batch) >= ROW_GROUP_SIZE or nbytes >= MAX_BATCH_BYTES:
                        flush()
            flush()
            if fail is None and publish:
                os.replace(tmp, dst)
            else:
                Path(tmp).unlink(missing_ok=True)
                if fail is not None:
                    return None, fail
            if not publish:
                return rows, None
    except Exception as exc:
        Path(tmp).unlink(missing_ok=True)
        return None, (rows, f"unexpected error ({exc})", "")
    if delete_source:
        src.unlink()
    return rows, None


def _first_diff(a, b, window=100):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            lo = max(0, i - 40)
            return f"@{i}: ...{a[lo:i + window]!r} != ...{b[lo:i + window]!r}"
    return f"length differs: {len(a)} vs {len(b)}"


def iter_dataset(kind):
    d = DATASETS[kind]
    return sorted(d["dir"].glob(d["glob"]))


def pid_alive(pid):
    return Path(f"/proc/{pid}").exists()


def clean_debris(failed):
    removed = 0
    freed = 0
    for f in PRS_DIR.glob("*.tmp.*"):
        m = re.fullmatch(r"(.*)\.tmp\.(\d+)", f.name)
        if not m:
            continue
        if pid_alive(int(m.group(2))):
            failed.append((f"prs/{f.name}", "skipped", "writer pid alive"))
            continue
        freed += f.stat().st_size
        f.unlink()
        removed += 1
    for f in TASKS_DIR.glob("*.part"):
        freed += f.stat().st_size
        f.unlink()
        removed += 1
    print(f"clean: removed {removed} debris files, freed {human(freed)}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="SUBSTR",
                    help="process only files whose stem contains one of these")
    ap.add_argument("--check", action="store_true",
                    help="round-trip check only; sources are never modified")
    ap.add_argument("--status", action="store_true",
                    help="show conversion state without doing anything")
    ap.add_argument("--restore", nargs="+", metavar="SUBSTR",
                    help="restore matching parquet files to "
                         "{stem}.restored.jsonl for inspection")
    ap.add_argument("--clean", action="store_true",
                    help="remove debris (.tmp.<pid> in prs, .part in tasks)")
    args = ap.parse_args(argv)

    if args.clean:
        failed = []
        clean_debris(failed)
        for name, kind, detail in failed:
            print(f"  {name}: {kind} {detail}")
        return 0

    def selected(paths):
        if not args.only:
            return paths
        return [p for p in paths
                if any(s in p.stem for s in args.only)]

    failed = []
    t_all = time.perf_counter()

    if args.restore:
        for kind in ("prs", "tasks"):
            cfg = DATASETS[kind]
            spec = cfg["spec"]
            for dst in sorted(cfg["dir"].glob("*.parquet")):
                if not any(s in dst.stem for s in args.restore):
                    continue
                out = dst.with_suffix(".restored.jsonl")
                n = 0
                with open(out, "w", encoding="utf-8") as fh:
                    for rb in pq.ParquetFile(dst).iter_batches(
                            batch_size=ROW_GROUP_SIZE):
                        for row in rb.to_pylist():
                            fh.write(spec.row_to_jsonl(row) + "\n")
                            n += 1
                print(f"[{kind}] {dst.stem}: restored {n} rows -> {out.name}")
        return 0

    grand_before = grand_after = 0
    for kind in ("prs", "tasks"):
        cfg = DATASETS[kind]
        spec = cfg["spec"]
        srcs = selected(iter_dataset(kind))
        print(f"\n=== {kind}: {len(srcs)} file(s) ===")
        for src in srcs:
            dst = cfg["target"](src)
            src_size = src.stat().st_size
            grand_before += src_size
            if dst.exists():
                if parquet_ok(dst):
                    if not args.check and not args.status:
                        src.unlink()
                        grand_after += dst.stat().st_size
                        print(f"  {src.stem}: parquet already valid - "
                              "source removed", flush=True)
                    else:
                        grand_after += dst.stat().st_size
                        print(f"  {src.stem}: already converted")
                else:
                    print(f"  {src.stem}: PARQUET BROKEN - source kept, "
                          "move it away and re-run", file=sys.stderr)
                    failed.append((f"{kind}/{src.stem}", "PARQUET BROKEN", ""))
                continue
            if args.status:
                print(f"  {src.stem}: pending ({human(src_size)})")
                continue
            t0 = time.perf_counter()
            rows, err = convert_file(spec, src, dst,
                                     delete_source=not args.check,
                                     publish=not args.check)
            dt = time.perf_counter() - t0
            if err is not None:
                lineno, detail_kind, detail = err
                print(f"  {src.stem}: FAILED at line {lineno}: "
                      f"{detail_kind} {detail}", flush=True)
                failed.append((f"{kind}/{src.stem}", detail_kind, detail))
            else:
                pq_size = dst.stat().st_size if not args.check else 0
                grand_after += pq_size
                ratio = (f" ratio={pq_size / src_size:.1%}"
                         if src_size and not args.check else "")
                print(f"  {src.stem}: {rows} rows, {human(src_size)} -> "
                      f"{human(pq_size)}{ratio} in {dt:.1f}s"
                      f"{' [check only]' if args.check else ''}", flush=True)

        # drop the redundant filtered task files whose .all is now parquet
        if kind == "tasks" and not args.check and not args.status:
            for src in sorted(TASKS_DIR.glob("*" + FILTERED_SUFFIX)):
                all_parquet = Path(
                    str(src)[:-len(".jsonl")] + ".parquet")
                if all_parquet.exists() and parquet_ok(all_parquet):
                    src.unlink()
                    print(f"  {src.stem}: filtered jsonl removed "
                          "(derivable from parquet via test_patch)")

    print(f"\n{'=' * 70}")
    print(f"done in {time.perf_counter() - t_all:.1f}s | "
          f"jsonl seen {human(grand_before)} -> parquet "
          f"{human(grand_after)}")
    if failed:
        print(f"\n{len(failed)} file(s) NOT converted (kept as JSONL):")
        for name, kind_, detail in failed:
            print(f"  {name}: {kind_} {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
