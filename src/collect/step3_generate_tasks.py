import os
import json
import fire
from helpers.get_tasks_pipeline import main as get_tasks_pipeline
from tqdm import tqdm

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
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def main(repo_info_path=None, repo_list_path=None, prs_path=None, tasks_path=None, git_token=None, start_idx=0, num_repos_to_process=-1):
    repo_path = repo_list_path or repo_info_path or os.path.join(DEFAULT_DATA_DIR, "valid_top_pypi_gitrepos.jsonl")
    prs_path = prs_path or os.path.join(DEFAULT_DATA_DIR, "prs")
    tasks_path = tasks_path or os.path.join(DEFAULT_DATA_DIR, "tasks")

    token = git_token or os.environ.get('GITHUB_TOKENS') or os.environ.get('GITHUB_TOKEN')
    assert token, "Please pass git_token or set GITHUB_TOKEN in .env / environment"
    os.environ['GITHUB_TOKENS'] = token

    data = load_json(repo_path)
    print(f"Total number of repos: {len(data)}")
    print(f"Starting pulling PRs from repo #{start_idx + 1}")

    os.makedirs(prs_path, exist_ok=True)
    os.makedirs(tasks_path, exist_ok=True)

    end_idx = None if num_repos_to_process == -1 else start_idx + num_repos_to_process
    for git_repo in tqdm(data[start_idx:end_idx], desc="Processing Repositories"):
        get_tasks_pipeline(
            repos=[git_repo],
            path_prs=prs_path,
            path_tasks=tasks_path,
        )

if __name__ == '__main__':
    fire.Fire(main)
