"""FastAPI backend: pull request URL -> the functions most likely to need changing.

Functions come from the code before the PR, found with the same code as step 5,
and are ranked with the pre-trained CodeRankEmbed model, used like step 6.

Run from app/backend:   uvicorn app.main:app --reload
Interactive docs:       http://localhost:8000/docs
"""

import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Literal

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
import numpy as np

# Load .env before our modules, which read settings (GITHUB_TOKEN, RANKER_MODEL) from it
load_dotenv(find_dotenv())

from . import ground_truth, progress  # noqa: E402
from .github import GitHubError, download_snapshot, get_pull_request, parse_pr_url  # noqa: E402
from .models import (  # noqa: E402
    CacheDeleteResponse,
    CacheEntry,
    CacheInfoResponse,
    CacheStatus,
    FunctionInfo,
    FunctionsRequest,
    FunctionsResponse,
    GroundTruthResult,
    MatchedFunction,
    ModelInfo,
    PipelineStep,
    PullRequestInfo,
    QueryInfo,
    Stats,
)
from .parser import extract_functions, top_folder_for  # noqa: E402
from . import ranker  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
# Bump when the cached format or the function rules change, so old results are ignored
CACHE_VERSION = 2
# How many functions to return. Function localization is usually judged by
# whether the right function is in the top 5 or top 10, so 10 is shown.
TOP_K = 10
# Maximum lifetime of an SSE progress stream (seconds). After this, the
# generator closes even if no terminal event was received — protects against
# stuck clients. Tests can monkeypatch this.
_SSE_MAX_TOTAL_SECONDS = 600.0

app = FastAPI(title="Issue Localization API", version="0.1.0")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

@contextmanager
def _timer():
    """Yield a callable that returns the elapsed time in ms."""
    start = time.perf_counter()
    yield lambda: int((time.perf_counter() - start) * 1000)


# Defaults that older cache files (pre-P1 #4) may not have.
_STATS_DEFAULTS: dict = {
    "skipped_too_big": 0,
    "skipped_invalid_python": 0,
    "skipped_other": 0,
    "async_functions_skipped": 0,
    "classes_seen": 0,
    "skipped_files_sample": [],
}


def _backfill_stats(stats: dict) -> dict:
    """Add the P1 #4 stats fields with sensible defaults when they're missing."""
    for k, v in _STATS_DEFAULTS.items():
        stats.setdefault(k, v)
    return stats


def _cache_file(owner: str, repo: str, sha: str) -> Path:
    return CACHE_DIR / f"{owner}__{repo}" / f"{sha}.v{CACHE_VERSION}.json"


def _embeddings_path(owner: str, repo: str, sha: str) -> Path:
    model_tag = ranker.MODEL_NAME.replace("/", "__")
    return _cache_file(owner, repo, sha).with_name(
        f"{sha}.v{CACHE_VERSION}.{model_tag}.npy"
    )


ProgressCallback = Callable[[str, str, str, int | None, dict | None], None]


def _noop_progress(*_args, **_kwargs) -> None:  # pragma: no cover — default
    return None


def _load_or_build_functions(
    owner: str,
    repo: str,
    sha: str,
    on_progress: ProgressCallback | None = None,
) -> tuple[list[dict], dict, bool]:
    """Return (functions, stats, from_cache). Downloads and parses only on a cache miss."""
    cb = on_progress or _noop_progress
    cache_file = _cache_file(owner, repo, sha)
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        stats = _backfill_stats(data["stats"])
        return data["functions"], stats, True

    with tempfile.TemporaryDirectory() as tmp:
        # Same folder name as step 5's worktree, because it ends up in some function ids
        cb("download_repo", "running", "Downloading repository snapshot", None, None)
        repo_dir = download_snapshot(
            owner, repo, sha, Path(tmp) / top_folder_for(owner, repo)
        )
        cb("parse_functions", "running", "Extracting candidate functions", None, None)
        functions, stats = extract_functions(repo_dir, owner, repo)
        _backfill_stats(stats)

    # Write to a temp file then rename, so a crash never leaves a half-written cache
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
    tmp_file.write_text(
        json.dumps({"functions": functions, "stats": stats}), encoding="utf-8"
    )
    os.replace(tmp_file, cache_file)
    return functions, stats, False


def _load_or_build_embeddings(
    owner: str,
    repo: str,
    sha: str,
    functions: list[dict],
    on_progress: ProgressCallback | None = None,
) -> tuple[np.ndarray, bool]:
    """Function embeddings depend only on the code version, so they are cached next to the functions."""
    cb = on_progress or _noop_progress
    emb_file = _embeddings_path(owner, repo, sha)
    if emb_file.exists():
        embs = np.load(emb_file)
        if len(embs) == len(functions):
            return embs, True

    cb("embed_functions", "running", f"Encoding {len(functions)} functions", None, None)
    embs = ranker.embed_functions([f["model_text"] for f in functions], on_progress=cb)
    emb_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = emb_file.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp_file, embs)
    os.replace(tmp_file, emb_file)
    return embs, False


def _full_ranking(
    embeddings: np.ndarray, query_emb: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (all_scores, sorted_indices) for every candidate against the query."""
    if len(embeddings) == 0:
        return np.zeros(0), np.zeros(0, dtype=int)
    scores = embeddings @ query_emb
    order = np.argsort(-scores, kind="stable")
    return scores, order


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/functions", response_model=FunctionsResponse)
async def list_functions(req: FunctionsRequest) -> FunctionsResponse:
    timings: dict[str, int] = {}
    pipeline_steps: list[PipelineStep] = []
    tracker = progress.get_or_create(req.request_id) if req.request_id else None

    def emit(stage: str, status: str, message: str,
             percent: int | None = None, detail: dict | None = None) -> None:
        if tracker is not None:
            tracker.emit(stage, status, message, percent=percent, detail=detail)

    def record_step(
        key: str, title: str, status: str, summary: str,
        duration_ms: int, details: dict | None = None,
    ) -> None:
        pipeline_steps.append(
            PipelineStep(
                key=key, title=title, status=status,
                duration_ms=duration_ms, summary=summary,
                details=details or {},
            )
        )
        timings[key] = duration_ms

    # ---- 1. Fetch PR ----
    with _timer() as t_fetch_pr:
        try:
            owner, repo, number = parse_pr_url(req.pr_url)
            emit("fetch_pr", "running", "Fetching pull request metadata", percent=5)
            pr = await run_in_threadpool(get_pull_request, owner, repo, number)
            emit("fetch_pr", "done", f"{owner}/{repo}#{number}", percent=10)
        except GitHubError as exc:
            emit("fetch_pr", "error", str(exc))
            record_step(
                "fetch_pr", "Fetch pull request", "error",
                str(exc), t_fetch_pr(), {"status_code": exc.status_code},
            )
            emit("error", "error", str(exc))
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        record_step(
            "fetch_pr", "Fetch pull request", "done",
            f"{owner}/{repo}#{number}", t_fetch_pr(),
            {"title": pr.title, "base_sha": pr.base_sha[:7], "merged": pr.merged},
        )

    # ---- 2. Load/build functions (download + parse) ----
    with _timer() as t_parse:
        try:
            functions, stats, funcs_cached = await run_in_threadpool(
                _load_or_build_functions, owner, repo, pr.base_sha, emit,
            )
        except GitHubError as exc:
            emit("download_repo", "error", str(exc))
            record_step(
                "download_repo", "Download repository snapshot", "error",
                str(exc), t_parse(), {"status_code": exc.status_code},
            )
            emit("error", "error", str(exc))
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        cache_status_label = "cached" if funcs_cached else "done"
        emit("download_repo", cache_status_label,
             f"Repository snapshot {pr.base_sha[:7]} ready", percent=40)
        emit("parse_functions", cache_status_label,
             f"{stats['function_count']} candidate functions", percent=55)
        record_step(
            "download_repo", "Download repository snapshot",
            cache_status_label,
            f"{pr.base_sha[:7]} (base ref {pr.base_ref})", t_parse(),
        )
        record_step(
            "parse_functions", "Parse candidate functions",
            cache_status_label,
            f"{stats['function_count']} functions",
            t_parse(),
            {
                "python_files": stats["python_files"],
                "skipped_files": stats["skipped_files"],
                "test_files_excluded": stats["test_files_excluded"],
            },
        )

    # ---- 3. Embeddings ----
    with _timer() as t_embed:
        try:
            embeddings, embs_cached = await run_in_threadpool(
                _load_or_build_embeddings, owner, repo, pr.base_sha, functions, emit,
            )
        except ranker.RankerUnavailable as exc:
            emit("embed_functions", "error", str(exc))
            record_step(
                "embed_functions", "Compute function embeddings", "error",
                str(exc), t_embed(),
            )
            emit("error", "error", str(exc))
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        label = "cached" if embs_cached else "done"
        emit("embed_functions", label,
             f"{len(functions)} embeddings ready", percent=75)
        record_step(
            "embed_functions", "Compute function embeddings",
            label, f"{len(functions)} functions", t_embed(),
            {"shape": list(embeddings.shape)} if hasattr(embeddings, "shape") else {},
        )

    # ---- 4. Query embedding + ranking ----
    with _timer() as t_rank:
        try:
            query_emb = ranker.embed_query(pr.title, pr.body)
        except ranker.RankerUnavailable as exc:
            emit("embed_query", "error", str(exc))
            record_step("embed_query", "Embed query", "error", str(exc), t_rank())
            emit("error", "error", str(exc))
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        all_scores, sorted_indices = _full_ranking(embeddings, query_emb)
        emit("embed_query", "done", "Query embedded", percent=85)
        emit("rank", "done",
             f"Ranked {len(sorted_indices)} functions", percent=92)
        record_step(
            "embed_query", "Embed query", "done",
            f"{len(pr.title or '')}+{len(pr.body or '')} chars", t_rank(),
        )
        record_step(
            "rank", "Rank functions", "done",
            f"{len(sorted_indices)} ranked", t_rank(),
        )

    top_indices = sorted_indices[: req.top_k].tolist()

    # ---- 5. Ground truth (best-effort) ----
    gt_result: dict | None = None
    with _timer() as t_gt:
        if req.include_ground_truth:
            try:
                ranked_ids = [functions[i]["id"] for i in sorted_indices.tolist()]
                scores_by_id = {
                    functions[i]["id"]: float(all_scores[i])
                    for i in range(len(functions))
                }
                gt_result = await run_in_threadpool(
                    ground_truth.evaluate_ground_truth,
                    pr, functions, ranked_ids, scores_by_id,
                )
            except Exception as exc:  # pragma: no cover — defensive
                gt_result = None
                record_step(
                    "ground_truth", "Evaluate ground truth", "skipped",
                    f"error: {exc}", t_gt(),
                )
                emit("ground_truth", "skipped", f"error: {exc}", percent=96)
            else:
                gt_status = gt_result["status"]
                if gt_status == "available":
                    step_status = "done"
                elif gt_status in ("unavailable", "not_merged", "no_python_changes"):
                    # The wrapper returned cleanly but no real ground-truth data
                    # was produced — surface this as a skipped step.
                    step_status = "skipped"
                else:
                    step_status = "done"
                emit(
                    "ground_truth", step_status,
                    f"{gt_status} (matches: {gt_result.get('positive_count', 0)})",
                    percent=96,
                )
                pos_count = gt_result.get("positive_count", 0)
                match_word = "match" if pos_count == 1 else "matches"
                record_step(
                    "ground_truth", "Evaluate ground truth", step_status,
                    f"{gt_status} ({pos_count} {match_word})",
                    t_gt(),
                    {
                        "hits_at_1": gt_result.get("hits_at_1"),
                        "hits_at_10": gt_result.get("hits_at_10"),
                        "first_hit_rank": gt_result.get("first_hit_rank"),
                    },
                )
        else:
            emit("ground_truth", "skipped", "Disabled by request", percent=96)
            record_step(
                "ground_truth", "Evaluate ground truth", "skipped",
                "Disabled by request", 0,
            )

    # ---- 6. Done ----
    emit("done", "done", "Complete", percent=100)
    record_step("done", "Complete", "done", "ok", 0)

    # ---- Build the response ----
    query_info_dict = ranker.build_query_info(pr.title, pr.body)
    model_info_dict = ranker.get_model_info()
    score_dist = ranker.compute_score_distribution(all_scores, top_k=req.top_k)

    matched_ids: set[str] = set()
    if gt_result is not None and gt_result.get("status") == "available":
        matched_ids = set(gt_result.get("matched_function_ids") or [])

    base_url = f"https://github.com/{owner}/{repo}/blob/{pr.base_sha}"
    functions_out: list[FunctionInfo] = []
    for r, idx in enumerate(top_indices, start=1):
        fn = functions[idx]
        info_dict = {
            "id": fn["id"],
            "name": fn["name"],
            "class_name": fn.get("class_name"),
            "file": fn["file"],
            "start_line": fn["start_line"],
            "end_line": fn["end_line"],
            "code": fn["code"],
            "source_url": (
                f"{base_url}/{fn['file']}"
                f"#L{fn['start_line']}-L{fn['end_line']}"
            ),
            "rank": r,
            "score": float(all_scores[idx]),
            "is_ground_truth": (fn["id"] in matched_ids) if req.include_ground_truth else None,
        }
        if req.include_model_text:
            info_dict["model_text"] = fn["model_text"]
        functions_out.append(FunctionInfo(**info_dict))

    # Translate the ground-truth dict to the proper GroundTruthResult model so
    # pydantic can validate everything matches the contract.
    if gt_result is None:
        gt_model: GroundTruthResult | None = None
    else:
        gt_model = GroundTruthResult(
            status=gt_result["status"],
            reason=gt_result.get("reason"),
            changed_files_count=gt_result.get("changed_files_count", 0),
            changed_python_files=gt_result.get("changed_python_files", []),
            matched_function_ids=gt_result.get("matched_function_ids", []),
            matched_functions=[
                MatchedFunction(**m) for m in gt_result.get("matched_functions", [])
            ],
            unmatched_files=gt_result.get("unmatched_files", []),
            hits_at_1=gt_result.get("hits_at_1"),
            hits_at_3=gt_result.get("hits_at_3"),
            hits_at_5=gt_result.get("hits_at_5"),
            hits_at_10=gt_result.get("hits_at_10"),
            first_hit_rank=gt_result.get("first_hit_rank"),
            reciprocal_rank=gt_result.get("reciprocal_rank"),
            positive_count=gt_result.get("positive_count", 0),
        )

    return FunctionsResponse(
        pull_request=PullRequestInfo(**pr.__dict__),
        stats=Stats(**stats),
        cached=bool(funcs_cached and embs_cached),
        model=ranker.MODEL_NAME,
        functions=functions_out,
        cache=CacheStatus(
            functions_cached=funcs_cached,
            embeddings_cached=embs_cached,
            model_loaded=ranker.is_model_loaded(),
        ),
        timings_ms=timings,
        model_info=ModelInfo(**model_info_dict),
        query=QueryInfo(**query_info_dict),
        score_distribution=score_dist,
        pipeline_steps=pipeline_steps,
        ground_truth=gt_model,
    )


@app.delete("/api/cache", response_model=CacheDeleteResponse)
def clear_cache(
    target: Literal["all", "functions", "embeddings"] = "all",
    confirm: bool = False,
) -> CacheDeleteResponse:
    """Delete cached function lists and/or embeddings (P1 #5).

    Requires ``confirm=true`` to actually delete — without it the endpoint
    returns 400 so a stray click cannot wipe the cache.
    """
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Pass confirm=true to clear the cache.",
        )
    if target not in ("all", "functions", "embeddings"):
        raise HTTPException(status_code=400, detail=f"Invalid target: {target}")

    deleted = 0
    freed = 0
    if CACHE_DIR.exists():
        if target == "all":
            for f in CACHE_DIR.rglob("*"):
                if f.is_file():
                    freed += f.stat().st_size
                    f.unlink()
                    deleted += 1
        else:
            ext = ".json" if target == "functions" else ".npy"
            for f in CACHE_DIR.rglob(f"*{ext}"):
                if f.is_file():
                    freed += f.stat().st_size
                    f.unlink()
                    deleted += 1
        # Remove empty subdirs we may have just emptied.
        for d in sorted(CACHE_DIR.rglob("*"), reverse=True):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        if CACHE_DIR.exists() and not any(CACHE_DIR.iterdir()):
            CACHE_DIR.rmdir()
    return CacheDeleteResponse(
        status="cleared",
        target=target,
        deleted_files=deleted,
        freed_bytes=freed,
    )


_FUNCTIONS_FILE_RE = re.compile(r"^(?P<sha>.+)\.v(?P<ver>\d+)$")
_EMBEDDINGS_FILE_RE = re.compile(r"^(?P<sha>.+)\.v(?P<ver>\d+)\.(?P<model>.+)$")


def _scan_cache() -> tuple[list[CacheEntry], int]:
    """Walk ``CACHE_DIR`` and aggregate one ``CacheEntry`` per (owner, repo, sha, version)."""
    if not CACHE_DIR.exists():
        return [], 0
    entries: dict[tuple[str, str, str, int], dict] = {}
    total = 0
    for path in CACHE_DIR.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(CACHE_DIR)
        if len(rel.parts) < 2:
            continue
        owner_repo = rel.parts[0]
        if "__" not in owner_repo:
            continue
        owner, repo = owner_repo.split("__", 1)
        fname = rel.parts[-1]
        size = path.stat().st_size
        total += size

        if fname.endswith(".json"):
            m = _FUNCTIONS_FILE_RE.match(fname[: -len(".json")])
            if not m:
                continue
            sha = m.group("sha")
            ver = int(m.group("ver"))
            key = (owner, repo, sha, ver)
            entry = entries.setdefault(
                key,
                {
                    "owner": owner,
                    "repo": repo,
                    "sha": sha,
                    "version": ver,
                    "has_functions": False,
                    "embedding_models": [],
                    "size_bytes": 0,
                },
            )
            entry["has_functions"] = True
            entry["size_bytes"] += size
        elif fname.endswith(".npy"):
            m = _EMBEDDINGS_FILE_RE.match(fname[: -len(".npy")])
            if not m:
                continue
            sha = m.group("sha")
            ver = int(m.group("ver"))
            model_tag = m.group("model")
            key = (owner, repo, sha, ver)
            entry = entries.setdefault(
                key,
                {
                    "owner": owner,
                    "repo": repo,
                    "sha": sha,
                    "version": ver,
                    "has_functions": False,
                    "embedding_models": [],
                    "size_bytes": 0,
                },
            )
            if model_tag not in entry["embedding_models"]:
                entry["embedding_models"].append(model_tag)
            entry["size_bytes"] += size
        else:
            # Unknown file type — counted toward total_bytes already; skip the entry.
            continue

    sorted_entries = sorted(
        entries.values(), key=lambda e: e["size_bytes"], reverse=True
    )
    return [CacheEntry(**e) for e in sorted_entries], total


@app.get("/api/cache", response_model=CacheInfoResponse)
def list_cache() -> CacheInfoResponse:
    """List cached function lists and embeddings on disk."""
    entries, total_bytes = _scan_cache()
    return CacheInfoResponse(
        entries=entries,
        total_bytes=total_bytes,
        entry_count=len(entries),
    )


@app.get("/api/progress/{request_id}")
def stream_progress(request_id: str):
    """Server-Sent Events stream of progress for `request_id` (P1 #1)."""
    tracker = progress.get_or_create(request_id)
    return StreamingResponse(
        progress.stream_sse(tracker, max_total_seconds=_SSE_MAX_TOTAL_SECONDS),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
