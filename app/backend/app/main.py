"""FastAPI backend: pull request URL -> list of functions in the code before the PR.

Run from app/backend:   uvicorn app.main:app --reload
Interactive docs:       http://localhost:8000/docs
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool

from .github import GitHubError, download_snapshot, get_pull_request, parse_pr_url
from .models import FunctionInfo, FunctionsRequest, FunctionsResponse, PullRequestInfo, Stats
from .parser import extract_functions

load_dotenv(find_dotenv())  # picks up GITHUB_TOKEN from app/backend/.env or the project .env

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"

app = FastAPI(title="Issue Localization API", version="0.1.0")


def _cache_file(owner: str, repo: str, sha: str) -> Path:
    return CACHE_DIR / f"{owner}__{repo}" / f"{sha}.json"


def _load_or_build_functions(owner: str, repo: str, sha: str) -> tuple[list[dict], dict, bool]:
    """Return (functions, stats, from_cache). Downloads and parses only on a cache miss."""
    cache_file = _cache_file(owner, repo, sha)
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data["functions"], data["stats"], True

    with tempfile.TemporaryDirectory() as tmp:
        repo_dir = download_snapshot(owner, repo, sha, Path(tmp) / "repo")
        functions, stats = extract_functions(repo_dir)

    # Write to a temp file then rename, so a crash never leaves a half-written cache
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
    tmp_file.write_text(json.dumps({"functions": functions, "stats": stats}), encoding="utf-8")
    os.replace(tmp_file, cache_file)
    return functions, stats, False


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/functions", response_model=FunctionsResponse)
async def list_functions(req: FunctionsRequest) -> FunctionsResponse:
    try:
        owner, repo, number = parse_pr_url(req.pr_url)
        pr = await run_in_threadpool(get_pull_request, owner, repo, number)
        functions, stats, cached = await run_in_threadpool(
            _load_or_build_functions, owner, repo, pr.base_sha
        )
    except GitHubError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    base_url = f"https://github.com/{owner}/{repo}/blob/{pr.base_sha}"
    return FunctionsResponse(
        pull_request=PullRequestInfo(**pr.__dict__),
        stats=Stats(**stats),
        cached=cached,
        functions=[
            FunctionInfo(
                **f,
                source_url=f"{base_url}/{f['file']}#L{f['start_line']}-L{f['end_line']}",
            )
            for f in functions
        ],
        # Later: an AI model will fill in `score` and sort this list by likely bug location.
    )


@app.delete("/api/cache")
def clear_cache():
    """Delete all cached function lists (useful during development)."""
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    return {"status": "cleared"}
