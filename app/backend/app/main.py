"""FastAPI backend: pull request URL -> the functions most likely to need changing.

Functions come from the code before the PR, found with the same code as step 5,
and are ranked with the pre-trained CodeRankEmbed model, used like step 6.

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
import numpy as np

# Load .env before our modules, which read settings (GITHUB_TOKEN, RANKER_MODEL) from it
load_dotenv(find_dotenv())

from .github import GitHubError, download_snapshot, get_pull_request, parse_pr_url  # noqa: E402
from .models import FunctionInfo, FunctionsRequest, FunctionsResponse, PullRequestInfo, Stats  # noqa: E402
from .parser import extract_functions, top_folder_for  # noqa: E402
from . import ranker  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
# Bump when the cached format or the function rules change, so old results are ignored
CACHE_VERSION = 2
# How many functions to return. Function localization is usually judged by
# whether the right function is in the top 5 or top 10, so 10 is shown.
TOP_K = 10

app = FastAPI(title="Issue Localization API", version="0.1.0")


def _cache_file(owner: str, repo: str, sha: str) -> Path:
    return CACHE_DIR / f"{owner}__{repo}" / f"{sha}.v{CACHE_VERSION}.json"


def _load_or_build_functions(owner: str, repo: str, sha: str) -> tuple[list[dict], dict, bool]:
    """Return (functions, stats, from_cache). Downloads and parses only on a cache miss."""
    cache_file = _cache_file(owner, repo, sha)
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data["functions"], data["stats"], True

    with tempfile.TemporaryDirectory() as tmp:
        # Same folder name as step 5's worktree, because it ends up in some function ids
        repo_dir = download_snapshot(owner, repo, sha, Path(tmp) / top_folder_for(owner, repo))
        functions, stats = extract_functions(repo_dir, owner, repo)

    # Write to a temp file then rename, so a crash never leaves a half-written cache
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
    tmp_file.write_text(json.dumps({"functions": functions, "stats": stats}), encoding="utf-8")
    os.replace(tmp_file, cache_file)
    return functions, stats, False


def _load_or_build_embeddings(owner: str, repo: str, sha: str, functions: list[dict]) -> np.ndarray:
    """Function embeddings depend only on the code version, so they are cached next to the functions."""
    model_tag = ranker.MODEL_NAME.replace("/", "__")
    emb_file = _cache_file(owner, repo, sha).with_name(f"{sha}.v{CACHE_VERSION}.{model_tag}.npy")
    if emb_file.exists():
        embs = np.load(emb_file)
        if len(embs) == len(functions):
            return embs

    embs = ranker.embed_functions([f["model_text"] for f in functions])
    emb_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = emb_file.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp_file, embs)
    os.replace(tmp_file, emb_file)
    return embs


def _rank(owner: str, repo: str, pr, functions: list[dict]) -> list[tuple[int, float]]:
    func_embs = _load_or_build_embeddings(owner, repo, pr.base_sha, functions)
    query_emb = ranker.embed_query(pr.title, pr.body)
    return ranker.top_k(query_emb, func_embs, TOP_K)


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
        ranked = await run_in_threadpool(_rank, owner, repo, pr, functions)
    except GitHubError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except ranker.RankerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    base_url = f"https://github.com/{owner}/{repo}/blob/{pr.base_sha}"
    return FunctionsResponse(
        pull_request=PullRequestInfo(**pr.__dict__),
        stats=Stats(**stats),
        cached=cached,
        model=ranker.MODEL_NAME,
        functions=[
            FunctionInfo(
                # model_text (the exact text the model reads) stays on the server
                **{k: v for k, v in functions[i].items() if k != "model_text"},
                rank=rank,
                score=score,
                source_url=(
                    f"{base_url}/{functions[i]['file']}"
                    f"#L{functions[i]['start_line']}-L{functions[i]['end_line']}"
                ),
            )
            for rank, (i, score) in enumerate(ranked, start=1)
        ],
    )


@app.delete("/api/cache")
def clear_cache():
    """Delete all cached function lists and embeddings (useful during development)."""
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    return {"status": "cleared"}
