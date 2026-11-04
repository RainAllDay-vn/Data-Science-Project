#!/usr/bin/env python3

import argparse
import json
import logging
import os
import sys
from typing import Optional

try:
    from .utils import (
        extract_patches,
        extract_problem_statement_and_hints,
        Repo,
    )
    from .api_client import TokenExpiredOrInvalidError
except ImportError:  # running as a standalone script
    from utils import (
        extract_patches,
        extract_problem_statement_and_hints,
        Repo,
    )
    from api_client import TokenExpiredOrInvalidError

_CONVERSION_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "conversion"))
sys.path.insert(0, _CONVERSION_DIR)

import pyarrow as pa
import pyarrow.parquet as pq

import prs_spec
import task_instances_spec
from log_conversion_base import ROW_GROUP_SIZE
from producer_bridge import verify_and_convert

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def create_instance(repo: Repo, pull: dict) -> dict:
    """
    Create a single task instance from a pull request, where task instance is:

    {
        repo (str): owner/repo this task instance is from,
        pull_number (int): number of PR this task instance is from,
        base_commit (str): SHA of the base commit PR is based on,
        patch (str): reference solution as .patch (apply to base commit),
        test_patch (str): test suite as .patch (apply to base commit),
    }
    """
    patch, test_patch = extract_patches(pull, repo)
    problem_statement, hints = extract_problem_statement_and_hints(pull, repo)
    return {
        "repo": repo.repo.full_name,
        "pull_number": pull["number"],
        "instance_id": (repo.repo.full_name + "-" + str(pull["number"])).replace(
            "/", "__"
        ),
        "issue_numbers": pull["resolved_issues"],
        "base_commit": pull["base"]["sha"],
        "patch": patch,
        "test_patch": test_patch,
        "problem_statement": problem_statement,
        "hints_text": hints,
        "created_at": pull["created_at"],
    }


def is_valid_pull(pull: dict) -> bool:
    """
    Check whether PR has an associated issue and is merged

    Args:
        pull (dict): pull request object
    Returns:
        bool: whether PR is valid
    """
    if pull["merged_at"] is None:
        return False
    if "resolved_issues" not in pull or len(pull["resolved_issues"]) < 1:
        return False
    return True


def is_valid_instance(instance: dict) -> bool:
    """
    Check whether task instance has all required fields for task instance creation

    Args:
        instance (dict): task instance object
    Returns:
        bool: whether task instance is valid
    """
    if instance["patch"] is None or instance["patch"] == "":
        return False
    if instance["problem_statement"] is None or instance["problem_statement"] == "":
        return False
    return True


def has_test_patch(instance: dict) -> bool:
    """
    Check whether task instance has a test suite

    Args:
        instance (dict): task instance object
    Returns:
        bool: whether task instance has a test suite
    """
    if instance["test_patch"] is None or instance["test_patch"].strip() == "":
        return False
    return True


def iter_pull_records(pr_file: str):
    """Yield pull-request record dicts from a parquet or legacy JSONL file."""
    if pr_file.endswith(".parquet"):
        with pq.ParquetFile(pr_file) as pf:
            for batch in pf.iter_batches(batch_size=ROW_GROUP_SIZE):
                for row in batch.to_pylist():
                    yield prs_spec.row_to_record(row)
    else:
        with open(pr_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main(pr_file: str, output: str, token: Optional[str] = None):
    """
    Main thread for creating task instances from pull requests

    Args:
        pr_file (str): path to pull request parquet (or legacy JSONL) file
        output (str): output file name (parquet target; JSONL is kept if
            the built records fail round-trip verification)
        token (str): GitHub token
    """
    if token is None:
        # Get GitHub token from environment variable if not provided
        token = os.environ.get("GITHUB_TOKEN")

    def load_repo(repo_name):
        # Return repo object for a given repo name
        owner, repo = repo_name.split("/")
        return Repo(owner, repo, token=token)

    repos = dict()
    completed = 0
    with_tests = 0
    total_instances = 0
    output_parquet = output
    output_final = os.path.splitext(output)[0] + ".jsonl"
    all_output_final = output_final + ".all"
    seen_prs = set()

    # If final parquet already exists, skip
    if os.path.exists(output_parquet):
        logger.info(f"Task instances already complete for {output_parquet}, skipping...")
        return

    # If JSONL outputs from a previous run exist, only (re-)attempt the
    # verified parquet conversion; the dataset itself is already complete
    if os.path.exists(all_output_final) and os.path.exists(output_final):
        _publish_or_keep(all_output_final, output_parquet, output_final)
        return

    part_output = output_final + ".part"
    part_all = all_output_final + ".part"

    # Continue where we left off if partial or previous output file already exists
    resume_source = part_all if os.path.exists(part_all) else (all_output_final if os.path.exists(all_output_final) else None)
    if resume_source:
        with open(resume_source, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    pr = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "instance_id" not in pr:
                    pr["instance_id"] = (
                        pr["repo"] + "-" + str(pr["pull_number"])
                    ).replace("/", "__")
                instance_id = pr["instance_id"]
                seen_prs.add(instance_id)
                if is_valid_instance(pr):
                    completed += 1
                    if has_test_patch(pr):
                        with_tests += 1
        logger.info(f"Will skip {len(seen_prs)} pull requests that have already been inspected")

    os.makedirs(os.path.dirname(os.path.abspath(output_final)), exist_ok=True)
    write_mode_all = "a" if os.path.exists(part_all) else "w"
    write_mode = "a" if os.path.exists(part_output) else "w"

    with open(part_all, write_mode_all, encoding="utf-8") as all_output:
        with open(part_output, write_mode, encoding="utf-8") as output:
            for ix, pull in enumerate(iter_pull_records(pr_file)):
                total_instances += 1
                if ix % 100 == 0:
                    logger.info(
                        f"[{pull['base']['repo']['full_name']}] (Up to {ix} checked) "
                        f"{completed} valid, {with_tests} with tests."
                    )
                # Construct instance fields
                instance_id = (
                    pull["base"]["repo"]["full_name"] + "-" + str(pull["number"])
                )
                instance_id = instance_id.replace("/", "__")
                if instance_id in seen_prs:
                    seen_prs -= {instance_id}
                    continue
                if not is_valid_pull(pull):
                    # Throw out invalid PRs
                    continue
                # Create task instance
                repo_name = pull["base"]["repo"]["full_name"]
                if repo_name not in repos:
                    repos[repo_name] = load_repo(repo_name)
                repo = repos[repo_name]
                try:
                    instance = create_instance(repo, pull)
                except TokenExpiredOrInvalidError:
                    raise
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    # A single unusable PR (deleted/hidden issue, unavailable
                    # diff, ...) must not abort the whole repo build
                    logger.warning(
                        f"[{repo_name}] Skipping PR #{pull['number']}: "
                        f"{type(e).__name__}: {e}"
                    )
                    continue
                if is_valid_instance(instance):
                    # If valid, write to .all output file
                    print(
                        json.dumps(instance), end="\n", flush=True, file=all_output
                    )  # write all instances to a separate file
                    completed += 1
                    if has_test_patch(instance):
                        # If has test suite, write to output file
                        print(json.dumps(instance), end="\n", flush=True, file=output)
                        with_tests += 1

    # Atomically rename .part files to final files upon full completion
    os.replace(part_all, all_output_final)
    os.replace(part_output, output_final)
    logger.info(f"[{', '.join(repos.keys())}] Total instances: {total_instances}, completed: {completed}, with tests: {with_tests}")
    logger.info(f"[{', '.join(repos.keys())}] Skipped {len(seen_prs)} pull requests that have already been inspected")

    _publish_or_keep(all_output_final, output_parquet, output_final)


def _publish_or_keep(all_jsonl: str, parquet_target: str, filtered_jsonl: str) -> None:
    """Verify the .all JSONL and publish parquet (dropping both JSONLs) on success."""
    tmp_parquet = f"{parquet_target}.tmp.{os.getpid()}"
    try:
        failed = verify_and_convert(
            task_instances_spec, all_jsonl, tmp_parquet)
        if failed:
            shown = ", ".join(map(str, failed[:10]))
            more = f" (+{len(failed) - 10} more)" if len(failed) > 10 else ""
            logger.warning(
                f"{len(failed)} record(s) failed parquet verification "
                f"(lines: {shown}{more}); keeping JSONL at {all_jsonl}"
            )
            return
        os.replace(tmp_parquet, parquet_target)
        os.remove(all_jsonl)
        os.remove(filtered_jsonl)
    finally:
        if os.path.exists(tmp_parquet):
            try:
                os.remove(tmp_parquet)
            except OSError:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pr_file", type=str, help="Path to pull request JSONL file")
    parser.add_argument("output", type=str, help="Output file name")
    parser.add_argument("--token", type=str, help="GitHub token")
    args = parser.parse_args()
    main(**vars(args))
