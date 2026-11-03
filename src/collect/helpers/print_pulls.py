#!/usr/bin/env python3

"""Given the `<owner/name>` of a GitHub repo, this script writes the raw information for all the repo's PRs to a single file (`.parquet` when the JSONL output round-trip-verifies, else `.jsonl`)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from datetime import datetime
from fastcore.xtras import obj2dict
try:
    from .utils import Repo
except ImportError:  # running as a standalone script
    from utils import Repo
from typing import Optional

_CONVERSION_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "conversion"))
sys.path.insert(0, _CONVERSION_DIR)

import prs_spec
from producer_bridge import verify_and_convert

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def log_all_pulls(
        repo: Repo,
        output: str,
        max_pulls: int = None,
        cutoff_date: str = None,
    ) -> None:
    """
    Iterate over all pull requests in a repository and log them to a file

    Args:
        repo (Repo): repository object
        output (str): output file name
    """
    cutoff_date = datetime.strptime(cutoff_date, "%Y%m%d") \
        .strftime("%Y-%m-%dT%H:%M:%SZ") \
        if cutoff_date is not None else None

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    legacy_jsonl = os.path.splitext(output)[0] + ".jsonl"
    tmp_jsonl = f"{legacy_jsonl}.tmp.{os.getpid()}"
    tmp_parquet = f"{output}.tmp.{os.getpid()}"

    try:
        with open(tmp_jsonl, "w", encoding="utf-8") as file:
            for i_pull, pull in enumerate(repo.get_all_pulls(num_pages=30)):
                setattr(pull, "resolved_issues", repo.extract_resolved_issues(pull))
                print(json.dumps(obj2dict(pull)), end="\n", flush=True, file=file)
                if max_pulls is not None and i_pull >= max_pulls:
                    break
                if cutoff_date is not None and pull.created_at < cutoff_date:
                    break

        failed = verify_and_convert(prs_spec, tmp_jsonl, tmp_parquet)
        if failed:
            shown = ", ".join(map(str, failed[:10]))
            more = f" (+{len(failed) - 10} more)" if len(failed) > 10 else ""
            logger.warning(
                f"{len(failed)} record(s) failed parquet verification "
                f"(lines: {shown}{more}); keeping JSONL at {legacy_jsonl}"
            )
            os.replace(tmp_jsonl, legacy_jsonl)
        else:
            os.replace(tmp_parquet, output)
            os.remove(tmp_jsonl)
    finally:
        for tmp in (tmp_jsonl, tmp_parquet):
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

def main(
        repo_name: str,
        output: str,
        token: Optional[str] = None,
        max_pulls: int = None,
        cutoff_date: str = None,
    ):
    """
    Logic for logging all pull requests in a repository

    Args:
        repo_name (str): name of the repository
        output (str): output file name
        token (str, optional): GitHub token
    """
    if token is None:
        token = os.environ.get("GITHUB_TOKEN")
    owner, repo = repo_name.split("/")
    repo = Repo(owner, repo, token=token)
    log_all_pulls(repo, output, max_pulls=max_pulls, cutoff_date=cutoff_date)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_name", type=str, help="Name of the repository")
    parser.add_argument("output", type=str, help="Output file name")
    parser.add_argument("--token", type=str, help="GitHub token")
    parser.add_argument("--max_pulls", type=int, help="Maximum number of pulls to log", default=None)
    parser.add_argument("--cutoff_date", type=str, help="Cutoff date for PRs to consider in format YYYYMMDD", default=None)
    args = parser.parse_args()
    main(**vars(args))
