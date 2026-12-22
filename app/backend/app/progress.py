"""Per-request progress tracking and SSE streaming (P1 #1).

A tiny thread-safe in-memory registry maps ``request_id`` to a ``ProgressTracker``.
Each tracker remembers its emitted events so newly-attached listeners (e.g. an
SSE client that connects after the request already started) see the full
history. Retention is bounded so a long-running server never leaks memory.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import OrderedDict
from typing import Callable, Optional

# Tunables. Tests may monkeypatch these.
MAX_TRACKERS = 50
SSE_KEEPALIVE_SECONDS = 15.0

_TERMINAL_STAGES = ("done", "error")


class ProgressTracker:
    """Single-request progress log with optional pub/sub for SSE clients."""

    def __init__(self, request_id: str, now_fn: Callable[[], float] | None = None) -> None:
        self.request_id = request_id
        self._events: list[dict] = []
        self._listeners: list[Callable[[dict], None]] = []
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._finished = False
        self._start_time = (now_fn or time.monotonic)()
        self._now_fn = now_fn or time.monotonic

    # --- public API ------------------------------------------------------

    def emit(
        self,
        stage: str,
        status: str,
        message: str,
        percent: int | None = None,
        detail: dict | None = None,
    ) -> dict:
        """Append an event and notify listeners. Returns the stored event dict."""
        with self._lock:
            event = {
                "stage": stage,
                "status": status,
                "message": message,
                "percent": percent,
                "detail": detail,
                "elapsed_ms": int((self._now_fn() - self._start_time) * 1000),
            }
            self._events.append(event)
            if stage in _TERMINAL_STAGES:
                self._finished = True
                self._cond.notify_all()
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(event)
            except Exception:  # pragma: no cover — listeners must not crash emitters
                pass
        return event

    def add_listener(self, listener: Callable[[dict], None]) -> bool:
        """Register a listener, replay past events to it, return finished flag."""
        with self._lock:
            self._listeners.append(listener)
            replay = list(self._events)
            finished = self._finished
        for event in replay:
            try:
                listener(event)
            except Exception:
                pass
        return finished

    def remove_listener(self, listener: Callable[[dict], None]) -> None:
        with self._lock:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

    def is_finished(self) -> bool:
        with self._lock:
            return self._finished

    def snapshot(self) -> list[dict]:
        with self._lock:
            return list(self._events)


# ---------------------------------------------------------------------------
# Registry (bounded retention, thread-safe)
# ---------------------------------------------------------------------------

_registry: "OrderedDict[str, ProgressTracker]" = OrderedDict()
_registry_lock = threading.Lock()


def get_or_create(request_id: str) -> ProgressTracker:
    """Return the tracker for ``request_id``, creating one if needed."""
    with _registry_lock:
        existing = _registry.get(request_id)
        if existing is not None:
            _registry.move_to_end(request_id)
            return existing
        tracker = ProgressTracker(request_id)
        _registry[request_id] = tracker
        _evict_if_needed()
        return tracker


def _evict_if_needed() -> None:
    while len(_registry) > MAX_TRACKERS:
        # Prefer to evict finished trackers first so live ones stay alive.
        evicted = False
        for key in list(_registry.keys()):
            tracker = _registry[key]
            if tracker.is_finished():
                del _registry[key]
                evicted = True
                break
        if evicted:
            continue
        # Otherwise evict the oldest (LRU).
        oldest = next(iter(_registry))
        del _registry[oldest]


def registry_size() -> int:
    with _registry_lock:
        return len(_registry)


def _registry_snapshot() -> set[str]:
    with _registry_lock:
        return set(_registry.keys())


# ---------------------------------------------------------------------------
# SSE helpers (consumed by main.py's HTTP handler)
# ---------------------------------------------------------------------------

def stream_sse(tracker: ProgressTracker, max_total_seconds: float = 600.0) -> "list[str]":  # type: ignore[name-defined]
    """Return an iterator yielding SSE-formatted strings for ``tracker``.

    The generator:
      * replays past events,
      * emits live events as they happen,
      * closes with ``event: close`` after a terminal stage,
      * sends ``: keepalive`` comments so intermediaries don't time out,
      * closes after ``max_total_seconds`` if nothing ever happens — a safety
        net so the stream can never hang forever.

    The total wait is broken up by ``SSE_KEEPALIVE_SECONDS`` chunks so we can
    still emit keepalive comments during the wait.
    """
    q: "queue.Queue[dict]" = queue.Queue()

    def listener(event: dict) -> None:
        q.put(event)

    finished = tracker.add_listener(listener)
    deadline = time.monotonic() + max_total_seconds
    try:
        # Drain the historical replay first. ``add_listener`` synchronously
        # queued all past events; we yield them here in order.
        while True:
            try:
                event = q.get_nowait()
            except queue.Empty:
                break
            yield _format_event(event)
            if event["stage"] in _TERMINAL_STAGES:
                yield "event: close\ndata: \n\n"
                return

        # If the tracker was finished before we attached, we're done.
        if finished:
            yield "event: close\ndata: \n\n"
            return

        while True:
            wait = min(SSE_KEEPALIVE_SECONDS, max(0.0, deadline - time.monotonic()))
            if wait <= 0:
                yield "event: close\ndata: \n\n"
                return
            try:
                event = q.get(timeout=wait)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            yield _format_event(event)
            if event["stage"] in _TERMINAL_STAGES:
                yield "event: close\ndata: \n\n"
                break
    finally:
        tracker.remove_listener(listener)


def _format_event(event: dict) -> str:
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n"
