#!/usr/bin/env python3
"""Drain every known log in data/logs/ into a parquet file next to it.

For each log, pending jsonl lines are converted, round-trip verified per
batch (byte-identical), appended to {stem}.parquet atomically and only then
removed from the jsonl. Lines appended while the drain runs are preserved
for the next run; re-running is idempotent.

Usage:
  convert_jsonl_to_parquet.py                 drain pending lines of all logs
  convert_jsonl_to_parquet.py --only pulls_list repos_get
  convert_jsonl_to_parquet.py --status        show pending/parquet state only
  convert_jsonl_to_parquet.py --restore       parquet -> {stem}.restored.jsonl
  convert_jsonl_to_parquet.py --out-dir DIR   put parquet elsewhere (default: next to log)
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
LOGS_DIR = ROOT / "data" / "logs"
CONV_DIR = Path(__file__).resolve().parent

REGISTRY = {
    "issues_get": "issues_get_log_conversion.py",
    "issues_list_comments": "issues_list_comments_log_conversion.py",
    "pull_diff": "pull_diff_log_conversion.py",
    "pulls_list": "pulls_list_log_conversion.py",
    "pulls_list_commits": "pulls_list_commits_log_conversion.py",
    "repos_get": "repos_get_log_conversion.py",
}


def human(n):
    if n >= 1e9:
        return f"{n / 1e9:.2f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.1f} MB"
    return f"{n / 1e3:.1f} KB"


def parse_drained(stdout):
    m = re.search(r"drain: (\d+) lines", stdout)
    return int(m.group(1)) if m else None


def parquet_ok(path):
    try:
        pq.ParquetFile(path).metadata
        return True
    except Exception:
        return False


def drain_one(script, src, dst):
    t0 = time.perf_counter()
    args = [sys.executable, str(CONV_DIR / script), "drain", str(src)]
    if dst is not None:
        args.append(str(dst))
    r = subprocess.run(args, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print(r.stdout, end="")
        print(r.stderr, end="", file=sys.stderr)
        return None
    return parse_drained(r.stdout), dt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="directory for parquet (default: next to each jsonl)")
    ap.add_argument("--only", nargs="+", metavar="STEM",
                    help="process only these logs")
    ap.add_argument("--status", action="store_true",
                    help="show state without draining")
    ap.add_argument("--restore", action="store_true",
                    help="restore parquet files to {stem}.restored.jsonl instead")
    args = ap.parse_args(argv)

    logs = sorted(p for p in LOGS_DIR.glob("*.jsonl") if not p.name.endswith(".restored.jsonl"))
    if not logs:
        print(f"no jsonl logs found in {LOGS_DIR}")
        return 1
    if args.only:
        unknown = set(args.only) - set(REGISTRY)
        if unknown:
            print(f"unknown log stem(s): {', '.join(sorted(unknown))}\n"
                  f"known: {', '.join(sorted(REGISTRY))}")
            return 1
        logs = [p for p in logs if p.stem in set(args.only)]

    if args.restore:
        return restore_all(logs, args)

    rows, failed = [], 0
    for src in logs:
        stem = src.stem
        if stem not in REGISTRY:
            print(f"[{stem}] no conversion module registered - skipped")
            continue
        dst = args.out_dir / f"{stem}.parquet" if args.out_dir else None
        pq_path = dst or src.with_suffix(".parquet")
        pending = src.stat().st_size
        if pending == 0:
            state = "up to date" if not pq_path.exists() or parquet_ok(pq_path) \
                else "PARQUET BROKEN"
            rows.append((stem, state, None, pending,
                         pq_path.stat().st_size if pq_path.exists() else 0, 0.0))
            continue
        if pq_path.exists() and not parquet_ok(pq_path):
            print(f"[{stem}] existing parquet unreadable - aborting this log "
                  "(move it away, then re-run)", file=sys.stderr)
            rows.append((stem, "PARQUET BROKEN", None, pending, 0, 0.0))
            failed += 1
            continue
        if args.status:
            rows.append((stem, "pending", None, pending,
                         pq_path.stat().st_size if pq_path.exists() else 0, 0.0))
            continue
        print(f"[{stem}] draining {human(pending)} -> {pq_path.name} ...", flush=True)
        res = drain_one(REGISTRY[stem], src, dst)
        if res is None:
            rows.append((stem, "FAILED", None, pending,
                         pq_path.stat().st_size if pq_path.exists() else 0, 0.0))
            failed += 1
            continue
        n, dt = res
        rows.append((stem, "drained", n, pending, pq_path.stat().st_size, dt))

    print()
    hdr = (f"{'log':<22}{'state':<12}{'drained':>10}{'pending':>11}"
           f"{'parquet':>12}{'ratio':>8}")
    print(hdr)
    print("-" * len(hdr))
    for stem, state, n, pending, psize, dt in rows:
        nstr = f"{n:,}" if n is not None else "-"
        ratio = psize / pending if pending else 0.0
        print(f"{stem:<22}{state:<12}{nstr:>10}{human(pending):>11}"
              f"{human(psize):>12}{ratio:>7.1%}")
    return 1 if failed else 0


def restore_all(logs, args):
    failed = 0
    for src in logs:
        stem = src.stem
        if stem not in REGISTRY:
            print(f"[{stem}] no conversion module registered - skipped")
            continue
        pq_path = args.out_dir / f"{stem}.parquet" if args.out_dir \
            else src.with_suffix(".parquet")
        if not pq_path.exists():
            print(f"[{stem}] no parquet at {pq_path} - skipped")
            failed += 1
            continue
        dst = pq_path.with_suffix(".restored.jsonl")
        print(f"[{stem}] restoring {pq_path.name} -> {dst.name} ...", flush=True)
        r = subprocess.run([sys.executable, str(CONV_DIR / REGISTRY[stem]),
                            "restore", str(pq_path), str(dst)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout, end="")
            print(r.stderr, end="", file=sys.stderr)
            failed += 1
        else:
            print(f"[{stem}] wrote {human(dst.stat().st_size)} to {dst}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
