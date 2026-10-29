import os
import sys
import json
import signal
import fire
from tqdm import tqdm

from helpers.get_tasks_pipeline import main as get_tasks_pipeline

def _load_env():
    """Load environment variables from .env in current or parent directories."""
    try:
        from dotenv import find_dotenv, load_dotenv
        load_dotenv(find_dotenv())
        return
    except ImportError:
        pass

    cur = os.path.abspath(os.getcwd())
    while True:
        env_path = os.path.join(cur, ".env")
        if os.path.exists(env_path):
            with open(env_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip().strip("'\"")
                        if k not in os.environ:
                            os.environ[k] = v
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

_load_env()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")

def load_json(file_path):
    with open(file_path, 'r', encoding="utf-8") as f:
        data = json.load(f)
    return data

def main(
    repo_info_path=None,
    repo_list_path=None,
    prs_path=None,
    tasks_path=None,
    git_token=None,
    start_idx=0,
    num_repos_to_process=-1,
):
    repo_path = repo_list_path or repo_info_path or os.path.join(DEFAULT_DATA_DIR, "valid_top_pypi_gitrepos.jsonl")
    prs_path = prs_path or os.path.join(DEFAULT_DATA_DIR, "prs")
    tasks_path = tasks_path or os.path.join(DEFAULT_DATA_DIR, "tasks")

    token = git_token or os.environ.get('GITHUB_TOKENS') or os.environ.get('GITHUB_TOKEN')
    assert token, "Please pass git_token or set GITHUB_TOKEN in .env / environment"
    os.environ['GITHUB_TOKENS'] = token

    data = load_json(repo_path)
    total_repos = len(data)

    print(f"Total number of repos: {total_repos}")
    print(f"Starting pulling PRs from repo #{start_idx + 1}")

    os.makedirs(prs_path, exist_ok=True)
    os.makedirs(tasks_path, exist_ok=True)

    end_idx = total_repos if num_repos_to_process == -1 else min(start_idx + num_repos_to_process, total_repos)
    total_to_process = max(0, end_idx - start_idx)

    pbar = tqdm(
        total=total_to_process,
        initial=0,
        desc="Processing Repositories",
        dynamic_ncols=True,
    )

    completed_in_session = 0
    skipped_existing = 0
    last_processed_repo = None

    interrupt_count = 0
    def sig_handler(signum, frame):
        nonlocal interrupt_count
        interrupt_count += 1
        if interrupt_count > 1:
            print("\n[Force Quit] Exiting immediately...", file=sys.stderr)
            os._exit(130)
        print("\n🛑 Interrupt received (Ctrl+C). Cleaning up current task...", file=sys.stderr)
        raise KeyboardInterrupt

    original_sigint = signal.getsignal(signal.SIGINT)
    original_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    try:
        for idx in range(start_idx, end_idx):
            git_repo = data[idx]
            pbar.set_description(f"Repo #{idx + 1} ({git_repo})")

            repo_name = git_repo.split("/")[1]
            path_pr = os.path.join(prs_path, f"{repo_name}-prs.jsonl")
            path_task = os.path.join(tasks_path, f"{repo_name}-task-instances.jsonl")
            path_task_all = f"{path_task}.all"

            # Skip immediately if PRs and all task instances already completely exist
            if os.path.exists(path_pr) and os.path.exists(path_task) and os.path.exists(path_task_all):
                skipped_existing += 1
                pbar.update(1)
                continue

            last_processed_repo = git_repo
            get_tasks_pipeline(
                repos=[git_repo],
                path_prs=prs_path,
                path_tasks=tasks_path,
            )
            completed_in_session += 1
            pbar.update(1)
        print("\n✅ All specified repositories processed successfully!")
    except KeyboardInterrupt:
        pbar.close()
        print("\n" + "=" * 60)
        print("🛑 Process paused by user (Ctrl+C).")
        print(f"Session summary:")
        print(f"  - Repos newly completed this session: {completed_in_session}")
        print(f"  - Repos skipped (already completed): {skipped_existing}")
        if last_processed_repo is not None:
            print(f"  - Last attempted repo: {last_processed_repo}")
        print("\nTo continue, simply rerun the script.")
        print("=" * 60 + "\n")
        sys.exit(130)
    finally:
        signal.signal(signal.SIGINT, original_sigint)
        signal.signal(signal.SIGTERM, original_sigterm)
        pbar.close()

if __name__ == '__main__':
    fire.Fire(main)
