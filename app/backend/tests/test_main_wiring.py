"""End-to-end tests for POST /api/functions (P1 #1, #2, #4, #5)."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import ground_truth, main, progress, ranker
from app.github import PullRequest
from app.main import app


def _sample_functions(n: int = 60) -> list[dict]:
    return [
        {
            "id": f"pkg/m.py/f{i}", "name": f"f{i}", "class_name": None, "file": "pkg/m.py",
            "start_line": i, "end_line": i, "code": f"def f{i}(): pass",
            "model_text": f"def f{i}(): pass",
        }
        for i in range(n)
    ]


def _sample_pr() -> PullRequest:
    return PullRequest(
        owner="o", repo="r", number=1, title="Fix f7", body="Body text",
        html_url="u", state="closed", merged=True,
        base_ref="main", base_sha="abc",
    )


def _sample_stats() -> dict:
    return {
        "python_files": 1, "skipped_files": 0, "test_files_excluded": 0,
        "function_count": 60,
        "skipped_too_big": 0, "skipped_invalid_python": 0, "skipped_other": 0,
        "async_functions_skipped": 0, "classes_seen": 0, "skipped_files_sample": [],
    }


@pytest.fixture
def client():
    return TestClient(app)


def _patch_everything(monkeypatch, *, tmp_path: Path, functions=None, pr=None, merged=True):
    if functions is None:
        functions = _sample_functions()
    if pr is None:
        pr = _sample_pr()
        pr.merged = merged
    monkeypatch.setattr(main, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(main, "get_pull_request", lambda *a: pr)
    monkeypatch.setattr(main, "_load_or_build_functions",
                        lambda *a, **k: (
                            functions, _sample_stats(), False))
    # Embedding: function i points further away from the query the further it is from f7
    monkeypatch.setattr(ranker, "embed_functions",
                        lambda texts, on_progress=None: np.array(
                            [[1.0 / (1 + abs(int(t.split('def f')[1].split('()')[0]) - 7))]
                             for t in texts]))
    monkeypatch.setattr(ranker, "embed_query", lambda title, body: np.array([1.0]))
    monkeypatch.setattr(ground_truth, "get_pull_request_files",
                        lambda *a, **k: [
                            {"filename": "pkg/m.py", "previous_filename": "pkg/m.py",
                             "status": "modified", "patch": "@@ -7 +7 @@\n-x\n+y\n"},
                        ])
    return pr, functions


def test_response_includes_cache_status(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    assert resp.status_code == 200
    data = resp.json()
    assert "cache" in data
    assert set(data["cache"]) == {"functions_cached", "embeddings_cached", "model_loaded"}
    # On a fresh request nothing was cached, model not loaded yet
    assert data["cache"]["functions_cached"] is False
    assert data["cache"]["embeddings_cached"] is False
    assert data["cache"]["model_loaded"] is False
    # cached aggregates both
    assert data["cached"] is False


def test_response_includes_timings_and_pipeline_steps(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    assert resp.status_code == 200
    data = resp.json()
    assert "timings_ms" in data
    for key in ("fetch_pr", "download_repo", "parse_functions", "embed_functions",
                "embed_query", "rank", "ground_truth"):
        assert key in data["timings_ms"]
    assert "pipeline_steps" in data
    keys = {step["key"] for step in data["pipeline_steps"]}
    assert {"fetch_pr", "parse_functions", "embed_functions", "embed_query", "rank",
            "ground_truth", "done"}.issubset(keys)
    for step in data["pipeline_steps"]:
        assert set(step) == {"key", "title", "status", "duration_ms", "summary", "details"}
        assert step["status"] in {"done", "cached", "skipped", "error"}


def test_response_includes_model_info_and_query(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    data = resp.json()
    assert data["model_info"]["name"] == ranker.MODEL_NAME
    assert data["model_info"]["query_prefix"] == ranker.QUERY_PREFIX
    assert data["query"]["prefix"] == ranker.QUERY_PREFIX
    assert data["query"]["title"] == "Fix f7"
    assert data["query"]["body"] == "Body text"
    assert data["query"]["title_chars"] == len("Fix f7")
    assert data["query"]["body_chars"] == len("Body text")
    assert data["query"]["total_chars"] == len(data["query"]["text"])


def test_response_includes_score_distribution(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    data = resp.json()
    sd = data["score_distribution"]
    assert sd is not None
    assert sd["count"] == 60
    assert sd["histogram"], "score distribution should include buckets"
    # top1-top2 gap computed
    assert sd["top1_minus_top2_gap"] is not None


def test_response_includes_ground_truth(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    data = resp.json()
    gt = data["ground_truth"]
    assert gt is not None
    assert gt["status"] == "available"
    # f7 is the ground truth
    assert "pkg/m.py/f7" in gt["matched_function_ids"]
    assert gt["hits_at_1"] is True
    assert gt["hits_at_10"] is True
    assert gt["first_hit_rank"] == 1
    # is_ground_truth is set on each FunctionInfo in the response (top-k only).
    by_id = {f["id"]: f for f in data["functions"]}
    # f7 is rank 1 (ground truth)
    assert by_id["pkg/m.py/f7"]["is_ground_truth"] is True
    # f6 is rank 2 (NOT ground truth) — must be False, not None
    assert "pkg/m.py/f6" in by_id
    assert by_id["pkg/m.py/f6"]["is_ground_truth"] is False


def test_top_k_param_respected(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={
        "pr_url": "https://github.com/o/r/pull/1", "top_k": 3,
    })
    data = resp.json()
    assert len(data["functions"]) == 3


def test_top_k_param_bounds_rejected(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={
        "pr_url": "https://github.com/o/r/pull/1", "top_k": 100,
    })
    assert resp.status_code == 422


def test_include_model_text_default_false(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    data = resp.json()
    for fn in data["functions"]:
        assert fn.get("model_text") is None


def test_include_model_text_true_populates_field(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={
        "pr_url": "https://github.com/o/r/pull/1", "include_model_text": True,
    })
    data = resp.json()
    for fn in data["functions"]:
        assert fn.get("model_text") is not None


def test_include_ground_truth_false_returns_none(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    resp = client.post("/api/functions", json={
        "pr_url": "https://github.com/o/r/pull/1", "include_ground_truth": False,
    })
    data = resp.json()
    assert data["ground_truth"] is None


def test_progress_tracker_receives_events(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    tracker = progress.get_or_create("req-progress-1")
    resp = client.post("/api/functions", json={
        "pr_url": "https://github.com/o/r/pull/1", "request_id": "req-progress-1",
    })
    assert resp.status_code == 200
    # Tracker should have terminal "done" event
    snapshot = tracker.snapshot()
    assert any(e["stage"] == "done" and e["status"] == "done" for e in snapshot)
    # Replay includes the expected stages
    stages = [e["stage"] for e in snapshot]
    for key in ("fetch_pr", "parse_functions", "embed_functions", "embed_query",
                "rank", "ground_truth", "done"):
        assert key in stages


def test_progress_eventually_streams_via_sse(client, tmp_path, monkeypatch):
    """Connecting to /api/progress/<id> while a request is in flight replays events."""
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    # Just check the GET endpoint works (events are recorded; the full SSE
    # behavior is tested in test_progress.py).
    resp = client.post("/api/functions", json={
        "pr_url": "https://github.com/o/r/pull/1", "request_id": "req-progress-2",
    })
    assert resp.status_code == 200
    with client.stream("GET", "/api/progress/req-progress-2") as stream:
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        # Should close quickly because the request is already done.
        chunks = []
        for line in stream.iter_lines():
            chunks.append(line)
            if "event: close" in line:
                break
    joined = "\n".join(chunks)
    assert '"stage":"done"' in joined


def test_backfill_old_v2_cache_lacks_new_stats(client, tmp_path, monkeypatch):
    """Existing v2 cache files written before the parser extension must still
    load and be backfilled with the new stats fields."""
    monkeypatch.setattr(main, "CACHE_DIR", tmp_path)
    # Pretend GitHub returns a PR; bypass parser entirely.
    pr = _sample_pr()
    monkeypatch.setattr(main, "get_pull_request", lambda *a: pr)

    # Write a v2 cache file that ONLY has the old stats fields.
    cache_dir = tmp_path / "o__r"
    cache_dir.mkdir(parents=True)
    legacy_stats = {"python_files": 1, "skipped_files": 0, "test_files_excluded": 0,
                    "function_count": 2}
    legacy_functions = [
        {"id": "x/m.py/f0", "name": "f0", "class_name": None, "file": "m.py",
         "start_line": 1, "end_line": 1, "code": "def f0(): pass", "model_text": "x"},
        {"id": "x/m.py/f1", "name": "f1", "class_name": None, "file": "m.py",
         "start_line": 2, "end_line": 2, "code": "def f1(): pass", "model_text": "y"},
    ]
    (cache_dir / "abc.v2.json").write_text(
        json.dumps({"functions": legacy_functions, "stats": legacy_stats})
    )
    # Skip embeddings too
    monkeypatch.setattr(ranker, "embed_functions",
                        lambda texts, on_progress=None: np.array([[1.0] for _ in texts]))
    monkeypatch.setattr(ranker, "embed_query", lambda title, body: np.array([1.0]))
    monkeypatch.setattr(ground_truth, "get_pull_request_files", lambda *a, **k: [])

    resp = client.post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    assert resp.status_code == 200
    data = resp.json()
    # Stats now have the new fields (backfilled with defaults)
    for key in ("skipped_too_big", "skipped_invalid_python", "skipped_other",
                "async_functions_skipped", "classes_seen", "skipped_files_sample"):
        assert key in data["stats"]
    assert data["stats"]["skipped_too_big"] == 0
    assert data["stats"]["skipped_files_sample"] == []
    assert data["cache"]["functions_cached"] is True


def test_ground_truth_falls_back_to_unavailable_on_error(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path)
    monkeypatch.setattr(
        ground_truth, "get_pull_request_files",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("network")),
    )
    resp = client.post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    assert resp.status_code == 200  # main ranking still succeeds
    data = resp.json()
    assert data["ground_truth"]["status"] == "unavailable"
    # Pipeline step is recorded as "skipped" with the error reason
    gt_step = next(s for s in data["pipeline_steps"] if s["key"] == "ground_truth")
    assert gt_step["status"] == "skipped"


def test_not_merged_returns_not_merged_status(client, tmp_path, monkeypatch):
    _patch_everything(monkeypatch, tmp_path=tmp_path, merged=False)
    resp = client.post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["ground_truth"]["status"] == "not_merged"


# ---------------------------------------------------------------------------
# _load_or_build_embeddings on_progress forwarding (bug #1 regression)
# ---------------------------------------------------------------------------

def test_load_or_build_embeddings_forwards_on_progress_to_encoder(tmp_path, monkeypatch):
    """``_load_or_build_embeddings`` must forward the ``on_progress`` callback
    to ``ranker.embed_functions`` so the encoder's inner events (running/done)
    reach the caller's SSE/progress tracker.

    Without the forward, only the outer manually-emitted "running" event would
    reach the caller — the encoder's "done" event would be lost.
    """
    import numpy as np

    from app import main, ranker

    # Force a cache miss: no embedding file exists in tmp_path.
    monkeypatch.setattr(main, "CACHE_DIR", tmp_path)

    # Capture every event the caller-facing callback receives.
    received: list[tuple[str, str, str, int | None, dict | None]] = []

    def cb(stage, status, message, percent, detail):
        received.append((stage, status, message, percent, detail))

    # Wrap ranker.embed_functions so we can confirm (a) it received the
    # ``on_progress`` kwarg and (b) invoking it dispatches inner events to cb.
    forwarded_args: dict = {}
    inner_events: list[tuple[str, str, str, int | None, dict | None]] = []

    def fake_embed_functions(model_texts, on_progress=None):
        forwarded_args["on_progress"] = on_progress
        if on_progress is not None:
            # What the real encoder emits — these are the events the caller
            # would lose without forwarding.
            on_progress("embed_functions", "running", f"Encoding {len(model_texts)} functions", None, None)
            inner_events.append(("embed_functions", "running", f"Encoding {len(model_texts)} functions", None, None))
            on_progress("embed_functions", "done", f"Encoded {len(model_texts)} functions", None, None)
            inner_events.append(("embed_functions", "done", f"Encoded {len(model_texts)} functions", None, None))
        return np.zeros((len(model_texts), 2), dtype=np.float32)

    monkeypatch.setattr(ranker, "embed_functions", fake_embed_functions)

    functions = [
        {"id": "pkg/m.py/f0", "name": "f0", "class_name": None, "file": "pkg/m.py",
         "start_line": 1, "end_line": 1, "code": "def f0(): pass", "model_text": "def f0(): pass"},
        {"id": "pkg/m.py/f1", "name": "f1", "class_name": None, "file": "pkg/m.py",
         "start_line": 2, "end_line": 2, "code": "def f1(): pass", "model_text": "def f1(): pass"},
    ]

    embs, from_cache = main._load_or_build_embeddings(
        "o", "r", "deadbeef", functions, on_progress=cb,
    )

    # Sanity: encoder ran, returned an array of the right shape, no cache hit.
    assert from_cache is False
    assert embs.shape == (2, 2)

    # The core regression assertion: the encoder was actually given our cb.
    assert forwarded_args["on_progress"] is cb, (
        "_load_or_build_embeddings did not forward on_progress to ranker.embed_functions"
    )

    # All inner events emitted by the encoder must reach our cb.
    stages_statuses = [(stage, status) for stage, status, *_ in received]
    assert ("embed_functions", "running") in stages_statuses
    assert ("embed_functions", "done") in stages_statuses, (
        "encoder's 'done' event was lost — on_progress was not forwarded"
    )
