"""Tests for get_pull_request_files (P1 #2)."""

import json

import pytest

from app import github


class _Resp:
    def __init__(self, *, json_data=None, status_code=200, ok=True, headers=None):
        self._json = json_data
        self.status_code = status_code
        self.ok = ok
        self.headers = headers or {}

    def json(self):
        return self._json


def test_get_pull_request_files_single_page(monkeypatch):
    page = [
        {"filename": "pkg/a.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b\n"},
        {"filename": "pkg/b.py", "status": "added", "patch": "@@ -0,0 +1 @@\n+print()\n"},
    ]
    calls = []

    def fake_get(url, headers=None, timeout=None, params=None):
        calls.append((url, params))
        return _Resp(json_data=page, headers={"Link": ""})

    monkeypatch.setattr(github.requests, "get", fake_get)
    out = github.get_pull_request_files("o", "r", 7)
    assert out == page
    # First call hits per_page=100
    assert calls[0][0].endswith("/repos/o/r/pulls/7/files")
    assert calls[0][1] == {"per_page": 100, "page": 1}
    # No second page when Link header is missing
    assert len(calls) == 1


def test_get_pull_request_files_paginates_until_link_stops(monkeypatch):
    page1 = [{"filename": f"f{i}.py"} for i in range(3)]
    page2 = [{"filename": "last.py"}]

    def fake_get(url, headers=None, timeout=None, params=None):
        if params and params.get("page") == 1:
            return _Resp(json_data=page1, headers={"Link": '<next>; rel="next"'})
        return _Resp(json_data=page2, headers={"Link": ""})

    monkeypatch.setattr(github.requests, "get", fake_get)
    out = github.get_pull_request_files("o", "r", 9, max_pages=5)
    assert out == page1 + page2
    assert len(out) == 4


def test_get_pull_request_files_respects_max_pages(monkeypatch):
    calls = []

    def fake_get(url, headers=None, timeout=None, params=None):
        calls.append(params)
        # Always advertise a "next" link — max_pages should stop us.
        return _Resp(json_data=[{"filename": "x.py"}], headers={"Link": '<next>; rel="next"'})

    monkeypatch.setattr(github.requests, "get", fake_get)
    out = github.get_pull_request_files("o", "r", 1, max_pages=2)
    assert len(out) == 2  # two pages × one file each
    assert len(calls) == 2


def test_get_pull_request_files_raises_on_404(monkeypatch):
    def fake_get(url, headers=None, timeout=None, params=None):
        return _Resp(status_code=404, ok=False, headers={"X-RateLimit-Remaining": "5"})

    monkeypatch.setattr(github.requests, "get", fake_get)
    with pytest.raises(github.GitHubError) as exc_info:
        github.get_pull_request_files("o", "r", 999)
    assert exc_info.value.status_code == 404


def test_get_pull_request_files_raises_on_rate_limit(monkeypatch):
    def fake_get(url, headers=None, timeout=None, params=None):
        return _Resp(
            status_code=429, ok=False,
            headers={"X-RateLimit-Remaining": "0"},
        )

    monkeypatch.setattr(github.requests, "get", fake_get)
    with pytest.raises(github.GitHubError) as exc_info:
        github.get_pull_request_files("o", "r", 1)
    assert exc_info.value.status_code == 429
