"""Tests for safe cache endpoints (P1 #5)."""

import json

import pytest
from fastapi.testclient import TestClient

from app import main, ranker
from app.main import app


def _setup_cache(tmp_path, monkeypatch):
    """Point the app at an isolated cache dir and write sample cache files."""
    monkeypatch.setattr(main, "CACHE_DIR", tmp_path)
    (tmp_path / "owner1__repo1").mkdir(parents=True)
    (tmp_path / "owner2__repo2").mkdir(parents=True)

    f1 = tmp_path / "owner1__repo1" / "sha1.v2.json"
    f1.write_text(json.dumps({"functions": [], "stats": {}}))
    e1 = tmp_path / "owner1__repo1" / "sha1.v2.model.npy"
    e1.write_bytes(b"\x93NUMPY" + b"\x00" * 32)  # pretend npy blob
    f2 = tmp_path / "owner2__repo2" / "sha2.v2.json"
    f2.write_text(json.dumps({"functions": [], "stats": {}}))
    e2 = tmp_path / "owner2__repo2" / "sha2.v2.model.npy"
    e2.write_bytes(b"\x93NUMPY" + b"\x00" * 64)
    return f1, e1, f2, e2


@pytest.fixture
def client():
    return TestClient(app)


def test_get_cache_returns_entries(client, tmp_path, monkeypatch):
    monkeypatch.setattr(ranker, "MODEL_NAME", "model")
    _setup_cache(tmp_path, monkeypatch)
    resp = client.get("/api/cache")
    assert resp.status_code == 200
    data = resp.json()
    assert data["entry_count"] >= 2
    assert {e["owner"] for e in data["entries"]} == {"owner1", "owner2"}
    assert data["total_bytes"] > 0
    # Sorted by size desc — bigger entry first
    sizes = [e["size_bytes"] for e in data["entries"]]
    assert sizes == sorted(sizes, reverse=True)
    # has_functions and embedding_models are populated
    entry = next(e for e in data["entries"] if e["owner"] == "owner1")
    assert entry["has_functions"] is True
    assert "model" in entry["embedding_models"]


def test_get_cache_handles_missing_directory(client, tmp_path, monkeypatch):
    # Point to a non-existent cache dir.
    monkeypatch.setattr(main, "CACHE_DIR", tmp_path / "does-not-exist")
    resp = client.get("/api/cache")
    assert resp.status_code == 200
    data = resp.json()
    assert data["entries"] == []
    assert data["entry_count"] == 0
    assert data["total_bytes"] == 0


def test_delete_cache_requires_confirm(client, tmp_path, monkeypatch):
    _setup_cache(tmp_path, monkeypatch)
    resp = client.delete("/api/cache")
    assert resp.status_code == 400
    assert "confirm" in resp.json()["detail"].lower()


def test_delete_cache_all_with_confirm(client, tmp_path, monkeypatch):
    _setup_cache(tmp_path, monkeypatch)
    resp = client.delete("/api/cache", params={"confirm": "true"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "cleared"
    assert data["target"] == "all"
    assert data["deleted_files"] >= 4
    assert data["freed_bytes"] > 0
    # Directory is gone or empty
    assert not any(tmp_path.rglob("*.json")) and not any(tmp_path.rglob("*.npy"))


def test_delete_cache_functions_only(client, tmp_path, monkeypatch):
    f1, e1, f2, e2 = _setup_cache(tmp_path, monkeypatch)
    resp = client.delete("/api/cache", params={"confirm": "true", "target": "functions"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["target"] == "functions"
    assert data["deleted_files"] == 2  # only the two .json files
    assert not f1.exists() and not f2.exists()
    assert e1.exists() and e2.exists()


def test_delete_cache_embeddings_only(client, tmp_path, monkeypatch):
    f1, e1, f2, e2 = _setup_cache(tmp_path, monkeypatch)
    resp = client.delete("/api/cache", params={"confirm": "true", "target": "embeddings"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["target"] == "embeddings"
    assert data["deleted_files"] == 2  # only the two .npy files
    assert f1.exists() and f2.exists()
    assert not e1.exists() and not e2.exists()


def test_delete_cache_invalid_target(client, tmp_path, monkeypatch):
    _setup_cache(tmp_path, monkeypatch)
    # FastAPI returns 422 for invalid Literal values; the explicit check in
    # the handler is a safety net for direct callers.
    resp = client.delete("/api/cache", params={"confirm": "true", "target": "bogus"})
    assert resp.status_code in (400, 422)


def test_delete_cache_when_empty(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "CACHE_DIR", tmp_path / "empty")
    resp = client.delete("/api/cache", params={"confirm": "true"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["deleted_files"] == 0
    assert data["freed_bytes"] == 0


def test_legacy_delete_still_clears_all():
    """Existing clients (no confirm) used the OLD behavior (clear all). The
    new behavior is to require confirm=true; we must NOT silently clear
    everything without confirmation."""
    # Verify the new endpoint behavior: missing confirm rejects with 400
    with TestClient(app) as c:
        resp = c.delete("/api/cache")
        assert resp.status_code == 400
