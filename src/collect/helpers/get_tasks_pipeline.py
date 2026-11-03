#!/usr/bin/env python3

"""Script to collect pull requests and convert them to candidate task instances using a multi-process queue"""

import argparse
import logging
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
import traceback
from typing import List, Optional

from dotenv import load_dotenv
from tqdm import tqdm

try:
    from .api_client import TokenExpiredOrInvalidError
    from .build_dataset import main as build_dataset
    from .print_pulls import main as print_pulls
except ImportError:  # running as a standalone script
    from api_client import TokenExpiredOrInvalidError
    from build_dataset import main as build_dataset
    from print_pulls import main as print_pulls

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def _mask_token(tok: str) -> str:
    """Mask a token for safe logging."""
    if not tok:
        return "***"
    return f"{tok[:4]}...{tok[-4:]}" if len(tok) > 8 else "***"


def split_instances(input_list: list, n: int) -> list:
    """
    Split a list into n approximately equal length sublists (retained for backward compatibility).
    """
    avg_length = len(input_list) // n
    remainder = len(input_list) % n
    result, start = [], 0

    for i in range(n):
        length = avg_length + 1 if i < remainder else avg_length
        sublist = input_list[start : start + length]
        result.append(sublist)
        start += length

    return result


def process_single_repo(
    repo: str,
    path_prs: str,
    path_tasks: str,
    token: str,
    max_pulls: Optional[int] = None,
    cutoff_date: Optional[str] = None,
) -> str:
    """
    Processes a single repository: extracts PRs and builds task instances.
    Returns:
        "SKIPPED" if outputs already completely exist.
        "SUCCESS" if processed successfully.
    """
    repo = repo.strip(",").strip()
    repo_name = repo.split("/")[1]

    path_pr = os.path.join(path_prs, f"{repo_name}-prs.parquet")
    path_pr_jsonl = os.path.join(path_prs, f"{repo_name}-prs.jsonl")
    if cutoff_date:
        path_pr = path_pr.replace(".parquet", f"-{cutoff_date}.parquet")
        path_pr_jsonl = path_pr_jsonl.replace(".jsonl", f"-{cutoff_date}.jsonl")
    path_task = os.path.join(path_tasks, f"{repo_name}-task-instances.parquet")
    path_task_jsonl = os.path.join(path_tasks, f"{repo_name}-task-instances.jsonl")

    # Fast skip if already fully done (parquet published) or data exists
    # as JSONL kept back by failed verification
    pr_exists = os.path.exists(path_pr) or os.path.exists(path_pr_jsonl)
    if pr_exists and os.path.exists(path_task):
        return "SKIPPED"

    if not pr_exists:
        logger.info(f"Collecting PRs for {repo} -> {path_pr}...")
        print_pulls(
            repo,
            path_pr,
            token,
            max_pulls=max_pulls,
            cutoff_date=cutoff_date,
        )
        logger.info(f"✅ Saved PR data for {repo} to {path_pr}")

    if not os.path.exists(path_task):
        pr_source = path_pr if os.path.exists(path_pr) else path_pr_jsonl
        logger.info(f"Building task instances for {repo} -> {path_task}...")
        build_dataset(pr_source, path_task, token)
        logger.info(f"✅ Saved task instance data for {repo} to {path_task}")

    return "SUCCESS"


def _worker_loop(
    worker_id: int,
    token: str,
    repo_queue: mp.Queue,
    result_queue: mp.Queue,
    stop_event: mp.Event,
    path_prs: str,
    path_tasks: str,
    max_pulls: Optional[int],
    cutoff_date: Optional[str],
):
    """
    Worker process target: pulls repos from repo_queue and processes them with its dedicated token.
    On TokenExpiredOrInvalidError, re-enqueues the current repo and shuts down.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    token_masked = _mask_token(token)
    logger.info(f"[Worker {worker_id}] Started with token {token_masked}")

    while not stop_event.is_set():
        try:
            repo = repo_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        if repo is None:  # Sentinel to exit
            break

        try:
            status = process_single_repo(
                repo,
                path_prs,
                path_tasks,
                token,
                max_pulls=max_pulls,
                cutoff_date=cutoff_date,
            )
            result_queue.put(("RESULT", worker_id, repo, status, None))
        except TokenExpiredOrInvalidError as e:
            logger.error(
                f"[Worker {worker_id}] Token {token_masked} expired/invalid: {e}. "
                f"Returning repo {repo} to queue and shutting down worker."
            )
            # Re-queue the repo so another active worker can process it
            try:
                repo_queue.put(repo)
            except Exception:
                pass
            result_queue.put(("TOKEN_EXPIRED", worker_id, repo, None, str(e)))
            break
        except Exception as e:
            tb = traceback.format_exc()
            logger.error(f"[Worker {worker_id}] Error processing repo {repo}: {e}")
            result_queue.put(("ERROR", worker_id, repo, None, tb))

    logger.info(f"[Worker {worker_id}] Terminated.")


def construct_data_files(data: dict):
    """
    Legacy wrapper for combining PR files (retained for backward compatibility).
    """
    repos, path_prs, path_tasks, max_pulls, cutoff_date, token = (
        data["repos"],
        data["path_prs"],
        data["path_tasks"],
        data["max_pulls"],
        data["cutoff_date"],
        data["token"],
    )
    for repo in repos:
        try:
            process_single_repo(repo, path_prs, path_tasks, token, max_pulls, cutoff_date)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print("-" * 80)
            print(f"Something went wrong for {repo}, skipping: {e}")
            traceback.print_exc()
            print("-" * 80)


def main(
    repos: list,
    path_prs: str,
    path_tasks: str,
    max_pulls: int = None,
    cutoff_date: str = None,
    tokens: Optional[List[str] | str] = None,
):
    """
    Spawns multiple worker processes (one per GitHub API key) consuming from a shared repo queue.

    Args:
        repos (list): List of repositories to retrieve instruction data for
        path_prs (str): Path to save PR data files to
        path_tasks (str): Path to save task instance data files to
        max_pulls (int, optional): Maximum number of pulls to log per repo
        cutoff_date (str, optional): Cutoff date for PRs in format YYYYMMDD
        tokens (list or str, optional): List or comma-separated string of GitHub tokens
    """
    path_prs, path_tasks = os.path.abspath(path_prs), os.path.abspath(path_tasks)
    os.makedirs(path_prs, exist_ok=True)
    os.makedirs(path_tasks, exist_ok=True)

    if tokens is None:
        raw_tokens = os.getenv("GITHUB_TOKENS") or os.getenv("GITHUB_TOKEN")
        if not raw_tokens:
            raise Exception(
                "Missing GITHUB_TOKENS or GITHUB_TOKEN. Set it in your environment or .env file."
            )
        token_list = [t.strip() for t in raw_tokens.split(",") if t.strip()]
    elif isinstance(tokens, str):
        token_list = [t.strip() for t in tokens.split(",") if t.strip()]
    else:
        token_list = [str(t).strip() for t in tokens if str(t).strip()]

    if not token_list:
        raise Exception("No valid GitHub tokens provided.")

    num_tokens = len(token_list)
    total_repos = len(repos)

    print(f"Total repositories to process: {total_repos}")
    print(f"Configured API keys (workers): {num_tokens}")
    print(f"Will save PR data to: {path_prs}")
    print(f"Will save task instance data to: {path_tasks}")

    ctx = mp.get_context("spawn")
    repo_queue = ctx.Queue()
    result_queue = ctx.Queue()
    stop_event = ctx.Event()

    # Populate queue with all target repos
    for repo in repos:
        repo_queue.put(repo)

    # Spawn 1 worker per API key
    workers = []
    for i, tok in enumerate(token_list):
        p = ctx.Process(
            target=_worker_loop,
            args=(
                i,
                tok,
                repo_queue,
                result_queue,
                stop_event,
                path_prs,
                path_tasks,
                max_pulls,
                cutoff_date,
            ),
        )
        p.daemon = True
        p.start()
        workers.append(p)

    active_workers = num_tokens
    completed_count = 0
    skipped_count = 0
    failed_count = 0

    pbar = tqdm(
        total=total_repos,
        desc=f"Processing Repos [Keys: {active_workers}/{num_tokens}]",
        dynamic_ncols=True,
    )

    try:
        while active_workers > 0 and (completed_count + skipped_count + failed_count < total_repos):
            try:
                msg = result_queue.get(timeout=0.5)
            except queue.Empty:
                # Check for dead workers that terminated unexpectedly without sending TOKEN_EXPIRED
                alive_count = sum(1 for w in workers if w.is_alive())
                if alive_count < active_workers:
                    active_workers = alive_count
                    pbar.set_description(f"Processing Repos [Keys: {active_workers}/{num_tokens}]")
                    if active_workers == 0:
                        logger.error("All workers have exited.")
                        break
                continue

            event_type = msg[0]
            if event_type == "RESULT":
                _, worker_id, repo, status, _ = msg
                if status == "SUCCESS":
                    completed_count += 1
                elif status == "SKIPPED":
                    skipped_count += 1
                pbar.update(1)
            elif event_type == "TOKEN_EXPIRED":
                _, worker_id, repo, _, err = msg
                active_workers -= 1
                logger.warning(
                    f"⚠️ Worker {worker_id} retired (token expired or invalid). "
                    f"Active workers remaining: {active_workers}/{num_tokens}."
                )
                pbar.set_description(f"Processing Repos [Keys: {active_workers}/{num_tokens}]")
                if active_workers == 0:
                    logger.error(
                        "🛑 All GitHub API keys have expired or are invalid! No active workers left."
                    )
                    break
            elif event_type == "ERROR":
                _, worker_id, repo, _, err = msg
                failed_count += 1
                pbar.update(1)

    except KeyboardInterrupt:
        print("\n🛑 Interrupt received (Ctrl+C). Stopping workers...", file=sys.stderr)
        stop_event.set()
        # Feed None sentinels to unblock waiting workers
        for _ in range(num_tokens * 2):
            try:
                repo_queue.put_nowait(None)
            except Exception:
                pass
        time.sleep(0.5)
        for w in workers:
            if w.is_alive():
                w.terminate()
        for w in workers:
            w.join(timeout=1.0)
        repo_queue.cancel_join_thread()
        result_queue.cancel_join_thread()
        raise

    finally:
        stop_event.set()
        # Clean up workers
        for _ in range(num_tokens * 2):
            try:
                repo_queue.put_nowait(None)
            except Exception:
                pass
        for w in workers:
            w.join(timeout=1.0)
            if w.is_alive():
                w.terminate()
        repo_queue.cancel_join_thread()
        result_queue.cancel_join_thread()
        pbar.close()

    print("\n" + "=" * 60)
    print("Session summary:")
    print(f"  - Repos newly completed this session: {completed_count}")
    print(f"  - Repos skipped (already completed):  {skipped_count}")
    print(f"  - Repos failed:                       {failed_count}")
    print(f"  - Active keys remaining:              {active_workers}/{num_tokens}")
    print("=" * 60 + "\n")

    if active_workers == 0 and (completed_count + skipped_count + failed_count < total_repos):
        raise RuntimeError(
            "Process stopped prematurely: All provided GitHub API tokens have expired or are invalid."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repos",
        nargs="+",
        help="List of repositories (e.g., `sqlfluff/sqlfluff`) to create task instances for",
    )
    parser.add_argument(
        "--path_prs", type=str, help="Path to folder to save PR data files to"
    )
    parser.add_argument(
        "--path_tasks",
        type=str,
        help="Path to folder to save task instance data files to",
    )
    parser.add_argument(
        "--max_pulls",
        type=int,
        help="Maximum number of pulls to log",
        default=None,
    )
    parser.add_argument(
        "--cutoff_date",
        type=str,
        help="Cutoff date for PRs to consider in format YYYYMMDD",
        default=None,
    )
    args = parser.parse_args()
    main(**vars(args))
