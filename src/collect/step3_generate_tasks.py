import os
import sys
import json
import signal
import fire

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

    print(f"Total number of repos in file: {total_repos}")

    os.makedirs(prs_path, exist_ok=True)
    os.makedirs(tasks_path, exist_ok=True)

    end_idx = total_repos if num_repos_to_process == -1 else min(start_idx + num_repos_to_process, total_repos)
    target_repos = data[start_idx:end_idx]

    print(f"Starting pulling PRs from repo #{start_idx + 1} to #{end_idx} (Total: {len(target_repos)})")

    try:
        get_tasks_pipeline(
            repos=target_repos,
            path_prs=prs_path,
            path_tasks=tasks_path,
            tokens=token,
        )
        print("\n✅ All specified repositories processed successfully!")
    except KeyboardInterrupt:
        print("\n🛑 Process paused by user (Ctrl+C). To continue, simply rerun the script.")
        sys.exit(130)

if __name__ == '__main__':
    fire.Fire(main)
