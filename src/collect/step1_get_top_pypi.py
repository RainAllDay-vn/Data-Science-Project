#!/usr/bin/env python3

import argparse
import json
import os
import re
import requests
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

gh_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GITHUB_TOKENS")
if not gh_token:
    msg = "Please set GITHUB_TOKEN in your environment or in a .env file."
    raise ValueError(msg)


def fetch_top_packages_list():
    """
    Fetch the list of top PyPI packages directly from HugoVK's JSON dump.
    Returns a list of dicts: [{"title": <name>, "href": <pypi_url>}, ...]
    """
    endpoints = [
        "https://hugovk.dev/top-pypi-packages/top-pypi-packages.min.json",
        "https://hugovk.github.io/top-pypi-packages/top-pypi-packages.min.json",
    ]
    for url in endpoints:
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                rows = resp.json().get("rows", [])
                packages = []
                for row in rows:
                    name = row["project"]
                    packages.append({
                        "title": name,
                        "href": f"https://pypi.org/project/{name}/"
                    })
                return packages
        except Exception:
            continue
    raise RuntimeError("Failed to fetch top PyPI packages list from HugoVK's dataset.")


def get_github_url_from_pypi(package_name):
    """
    Query the official PyPI JSON API to extract the package's GitHub repository URL.
    """
    try:
        url = f"https://pypi.org/pypi/{package_name}/json"
        res = requests.get(url, headers={"User-Agent": "SweRank/1.0"}, timeout=10)
        if res.status_code != 200:
            return None
        info = res.json().get("info", {})
        project_urls = info.get("project_urls") or {}

        # 1. Check priority labels
        priority_keys = ["source", "code", "source code", "repository", "homepage", "home"]
        for pkey in priority_keys:
            for k, v in project_urls.items():
                if k.lower() == pkey and v and "github.com" in v.lower():
                    return clean_github_url(v)

        # 2. Check all project_urls
        for v in project_urls.values():
            if v and "github.com" in v.lower():
                return clean_github_url(v)

        # 3. Check home_page
        home_page = info.get("home_page")
        if home_page and "github.com" in home_page.lower():
            return clean_github_url(home_page)
    except Exception:
        pass
    return None


def clean_github_url(url):
    """Normalize GitHub URL to repository root (e.g., https://github.com/owner/repo)."""
    match = re.search(r"https?://github\.com/([^/]+)/([^/#?]+)", url)
    if match:
        owner, repo = match.group(1), match.group(2)
        repo = repo.removesuffix(".git")
        return f"https://github.com/{owner}/{repo}"
    return url.rstrip("/")


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_OUTPUT_FILE = os.path.join(DEFAULT_DATA_DIR, "pypi_rankings.jsonl")


def get_package_stats(data_tasks, save_path):
    """
    Get package stats from PyPI and GitHub, appending to save_path.
    Skips packages that have already been indexed.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    content = ""
    access_type = "w"
    if os.path.exists(save_path):
        with open(save_path, "r") as fp_:
            content = fp_.read()
            access_type = "a"

    gh_headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {gh_token}",
        "User-Agent": "SweRank/1.0"
    }

    with open(save_path, access_type) as fp_:
        for idx, chunk in enumerate(tqdm(data_tasks, desc="Indexing PyPI Packages")):
            package_name = chunk["title"]
            package_url = chunk["href"]

            # Skip if already crawled
            if content and package_url in content:
                continue

            # Fetch GitHub URL
            package_github = get_github_url_from_pypi(package_name)

            # Get stars and pulls from GitHub API
            stars_count, pulls_count = None, None
            if package_github is not None:
                match = re.search(r"github\.com/([^/]+)/([^/#?]+)", package_github)
                if match:
                    owner, name = match.group(1), match.group(2)
                    try:
                        r_repo = requests.get(
                            f"https://api.github.com/repos/{owner}/{name}",
                            headers=gh_headers,
                            timeout=10
                        )
                        if r_repo.status_code == 200:
                            stars_count = int(r_repo.json().get("stargazers_count", 0))

                        r_issues = requests.get(
                            f"https://api.github.com/repos/{owner}/{name}/issues?per_page=1",
                            headers=gh_headers,
                            timeout=10
                        )
                        if r_issues.status_code == 200:
                            issues_data = r_issues.json()
                            if issues_data and isinstance(issues_data, list):
                                pulls_count = int(issues_data[0].get("number", 0))
                    except Exception:
                        pass

            record = {
                "rank": idx,
                "name": package_name,
                "url": package_url,
                "github": package_github,
                "stars": stars_count,
                "pulls": pulls_count,
            }

            print(json.dumps(record), file=fp_, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape top PyPI packages and source GitHub repositories.")
    parser.add_argument("--max-repos", "--max_repos", dest="max_repos", help="Maximum number of repos to get", type=int, default=5000)
    parser.add_argument("--save-file-name", "--save_file_name", dest="save_file_name", help="Path to output jsonl file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--csv", action="store_true", help="Also export a .csv version alongside the jsonl")
    args = parser.parse_args()

    print(f"Fetching top {args.max_repos} packages from HugoVK's PyPI index...")
    packages = fetch_top_packages_list()

    get_package_stats(packages[:args.max_repos], args.save_file_name)
    print(f"Saved rankings to {args.save_file_name}")

    if args.csv:
        csv_file = args.save_file_name.rsplit(".", 1)[0] + ".csv"
        try:
            import pandas as pd
            df = pd.read_json(args.save_file_name, lines=True)
            df.to_csv(csv_file, index=False)
            print(f"Exported CSV to {csv_file}")
        except Exception as e:
            print(f"Could not export CSV: {e}")
