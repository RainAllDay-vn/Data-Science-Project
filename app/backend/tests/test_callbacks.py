"""Tests for the optional progress callbacks in download_snapshot and embed_functions."""


def test_download_snapshot_accepts_on_progress(monkeypatch, tmp_path):
    """download_snapshot invokes the progress callback twice (start + done)."""
    from pathlib import Path

    from app import github

    calls: list[tuple[str, str, str]] = []

    def fake_get(url, headers=None, stream=True, timeout=None):
        class _Resp:
            ok = True
            status_code = 200
            headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def iter_content(self, chunk_size):
                return iter([b"fake archive"])

        return _Resp()

    monkeypatch.setattr(github.requests, "get", fake_get)
    # Avoid tarfile extraction: pre-extract by patching tarfile.open.
    class _Tar:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extractall(self, path, filter=None):
            (Path(path) / "owner-repo-abc1234").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(github.tarfile, "open", lambda *a, **k: _Tar())

    events = []
    github.download_snapshot(
        "owner", "repo", "abc1234", tmp_path / "dest",
        on_progress=lambda stage, status, msg, percent, detail: events.append((stage, status, msg)),
    )
    assert len(events) >= 2
    assert events[0][0] == "download_repo" and events[0][1] == "running"
    assert events[-1][0] == "download_repo" and events[-1][1] == "done"


def test_download_snapshot_works_without_callback(monkeypatch, tmp_path):
    """Existing callers (no callback) must still work."""
    from pathlib import Path

    from app import github

    def fake_get(url, headers=None, stream=True, timeout=None):
        class _Resp:
            ok = True
            status_code = 200
            headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def iter_content(self, chunk_size):
                return iter([b"fake archive"])

        return _Resp()

    monkeypatch.setattr(github.requests, "get", fake_get)

    class _Tar:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extractall(self, path, filter=None):
            (Path(path) / "owner-repo-abc1234").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(github.tarfile, "open", lambda *a, **k: _Tar())

    # No callback supplied — must not raise.
    result = github.download_snapshot("owner", "repo", "abc1234", tmp_path / "dest")
    assert result.exists()


def test_embed_functions_works_without_callback():
    from app import ranker

    # Empty input still returns empty without raising.
    out = ranker.embed_functions([])
    assert out.shape == (0, 0)


def test_embed_functions_invokes_callback(monkeypatch):
    """The optional on_progress callback is called with running + done when present."""
    from app import ranker

    monkeypatch.setattr(ranker, "_encode", lambda texts: __import__("numpy").zeros((len(texts), 2)))
    events: list[tuple[str, str, str]] = []
    ranker.embed_functions(
        ["def a(): pass", "def b(): pass"],
        on_progress=lambda stage, status, msg, percent, detail: events.append((stage, status, msg)),
    )
    assert events[0][0] == "embed_functions" and events[0][1] == "running"
    assert events[-1][0] == "embed_functions" and events[-1][1] == "done"
