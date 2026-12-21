"""Tests for the progress tracker and SSE stream (P1 #1)."""

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app import progress
from app.main import app


# ---------- ProgressTracker ----------

def test_tracker_emits_event_with_required_fields():
    tracker = progress.ProgressTracker("req-1")
    received: list[dict] = []
    tracker.add_listener(lambda e: received.append(e))
    tracker.emit("fetch_pr", "running", "Fetching PR", percent=10, detail={"a": 1})
    assert len(received) == 1
    event = received[0]
    assert event["stage"] == "fetch_pr"
    assert event["status"] == "running"
    assert event["message"] == "Fetching PR"
    assert event["percent"] == 10
    assert event["detail"] == {"a": 1}
    assert event["elapsed_ms"] >= 0


def test_tracker_replays_emitted_events_to_new_listeners():
    tracker = progress.ProgressTracker("req-2")
    tracker.emit("fetch_pr", "running", "Fetching", percent=5, detail=None)
    tracker.emit("download_repo", "done", "Downloaded", percent=30, detail=None)
    received = []
    tracker.add_listener(received.append)
    assert [e["stage"] for e in received] == ["fetch_pr", "download_repo"]


def test_tracker_done_event_signals_completion():
    tracker = progress.ProgressTracker("req-3")
    tracker.emit("done", "done", "ok")
    assert tracker.is_finished() is True


def test_tracker_error_event_signals_completion():
    tracker = progress.ProgressTracker("req-4")
    tracker.emit("error", "error", "boom")
    assert tracker.is_finished() is True


def test_tracker_running_event_does_not_signal_completion():
    tracker = progress.ProgressTracker("req-5")
    tracker.emit("fetch_pr", "running", "working")
    assert tracker.is_finished() is False


def test_tracker_intermediate_done_does_not_signal_completion():
    """Intermediate stages (e.g. fetch_pr) with status 'done' must not finish the tracker."""
    tracker = progress.ProgressTracker("req-5b")
    tracker.emit("fetch_pr", "done", "fetched")
    assert tracker.is_finished() is False


def test_tracker_remove_listener_stops_callbacks():
    tracker = progress.ProgressTracker("req-6")
    received: list[dict] = []
    listener = lambda e: received.append(e)
    tracker.add_listener(listener)
    tracker.emit("fetch_pr", "running", "first")
    tracker.remove_listener(listener)
    tracker.emit("download_repo", "running", "second")
    assert len(received) == 1


def test_tracker_thread_safety():
    tracker = progress.ProgressTracker("req-7")
    received: list[dict] = []
    lock = threading.Lock()

    def listener(e):
        with lock:
            received.append(e)

    tracker.add_listener(listener)
    errors: list[BaseException] = []

    def worker(start: int):
        try:
            for i in range(50):
                tracker.emit("fetch_pr", "running", f"msg {start}-{i}", percent=None)
        except BaseException as exc:  # pragma: no cover — surfaced via errors list
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(received) == 200


# ---------- Registry ----------

def test_registry_returns_same_tracker_for_same_request_id():
    a = progress.get_or_create("req-A")
    b = progress.get_or_create("req-A")
    assert a is b


def test_registry_bounded_retention(monkeypatch):
    # Force a tiny retention cap.
    monkeypatch.setattr(progress, "MAX_TRACKERS", 3)
    for i in range(5):
        progress.get_or_create(f"r-{i}")
    # New trackers evict the oldest; check size cap holds.
    assert progress.registry_size() <= 3


def test_registry_evicts_finished_trackers_first(monkeypatch):
    monkeypatch.setattr(progress, "MAX_TRACKERS", 2)
    progress.get_or_create("a").emit("done", "done", "ok")
    progress.get_or_create("b").emit("done", "done", "ok")
    progress.get_or_create("c")  # active
    progress.get_or_create("d")  # active — should evict 'a' or 'b'
    assert "c" in progress._registry_snapshot()
    assert "d" in progress._registry_snapshot()


def test_registry_unknown_request_id_returns_fresh_tracker():
    tracker = progress.get_or_create("fresh-1")
    assert tracker.is_finished() is False
    assert tracker.snapshot() == []


# ---------- SSE endpoint ----------

@pytest.fixture
def client():
    return TestClient(app)


def _parse_sse(raw: str) -> list[dict]:
    """Parse an SSE payload into a list of data-dicts (skip comments/keepalives)."""
    events: list[dict] = []
    for chunk in raw.split("\n\n"):
        for line in chunk.splitlines():
            if line.startswith("data: "):
                payload = line[len("data: "):].strip()
                if not payload:
                    continue
                try:
                    events.append(json.loads(payload))
                except json.JSONDecodeError:
                    continue
    return events


def test_sse_endpoint_replays_then_streams_until_done(client):
    tracker = progress.get_or_create("sse-1")
    # Pretend a previous stage already happened.
    tracker.emit("fetch_pr", "done", "fetched")

    collected: list[dict] = []

    def background_emit():
        time.sleep(0.05)
        tracker.emit("download_repo", "running", "downloading")
        time.sleep(0.05)
        tracker.emit("download_repo", "done", "downloaded")
        time.sleep(0.05)
        tracker.emit("done", "done", "ok")

    t = threading.Thread(target=background_emit, daemon=True)
    t.start()

    with client.stream("GET", "/api/progress/sse-1") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers.get("cache-control") == "no-cache"
        assert resp.headers.get("x-accel-buffering") == "no"
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("data: "):
                payload = line[len("data: "):].strip()
                if payload:
                    collected.append(json.loads(payload))
            if "event: close" in line:
                break
            if len(collected) >= 4:
                break
    t.join(timeout=2)

    stages = [e["stage"] for e in collected]
    statuses = [e["status"] for e in collected]
    assert stages[0] == "fetch_pr"
    assert stages[-1] == "done"
    assert statuses[-1] == "done"


def test_sse_endpoint_streams_already_finished_tracker(client):
    tracker = progress.get_or_create("sse-2")
    tracker.emit("fetch_pr", "done", "ok")
    tracker.emit("done", "done", "all done")

    with client.stream("GET", "/api/progress/sse-2") as resp:
        assert resp.status_code == 200
        chunks = list(resp.iter_lines())
    # All events should appear in the response (possibly across SSE frames).
    joined = "\n".join(chunks)
    assert '"stage": "fetch_pr"' in joined or '"stage":"fetch_pr"' in joined
    assert '"stage": "done"' in joined or '"stage":"done"' in joined


def test_sse_endpoint_handles_unknown_request_id(client, monkeypatch):
    """Unknown request id should yield an empty stream and close cleanly."""
    # Use a tiny keepalive so the stream's safety deadline fires quickly.
    monkeypatch.setattr(progress, "SSE_KEEPALIVE_SECONDS", 0.05)
    # Patch the endpoint to use a short max_total_seconds.
    from app import main as main_mod
    monkeypatch.setattr(main_mod, "_SSE_MAX_TOTAL_SECONDS", 0.2, raising=False)
    with client.stream("GET", "/api/progress/does-not-exist") as resp:
        assert resp.status_code == 200
        chunks = []
        deadline = time.monotonic() + 5
        for line in resp.iter_lines():
            chunks.append(line)
            if "event: close" in line:
                break
            if time.monotonic() > deadline:
                break
    joined = "\n".join(chunks)
    # No JSON data events
    assert "data: {" not in joined
    # Close marker present
    assert "event: close" in joined


def test_sse_endpoint_closes_on_error_event(client):
    tracker = progress.get_or_create("sse-err")
    tracker.emit("error", "error", "boom")
    with client.stream("GET", "/api/progress/sse-err") as resp:
        assert resp.status_code == 200
        chunks = list(resp.iter_lines())
    joined = "\n".join(chunks)
    assert "boom" in joined
