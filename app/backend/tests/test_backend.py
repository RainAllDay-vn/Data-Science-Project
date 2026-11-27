from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.github import GitHubError, parse_pr_url
from app.main import app
from app.parser import extract_functions, extract_functions_from_source

SAMPLE = '''\
def top_level(x):
    def helper():
        return 1
    return helper() + x


class Session:
    @property
    def name(self):
        return "s"

    async def fetch(self, url):
        return url

    class Inner:
        def deep(self):
            pass
'''


def test_parse_pr_url():
    assert parse_pr_url("https://github.com/psf/requests/pull/6767") == ("psf", "requests", 6767)
    assert parse_pr_url("https://github.com/a/b.c/pull/1/files") == ("a", "b.c", 1)


@pytest.mark.parametrize(
    "bad",
    ["", "github.com/psf/requests", "https://github.com/psf/requests/issues/1", "https://gitlab.com/a/b/pull/1"],
)
def test_parse_pr_url_rejects_bad_links(bad):
    with pytest.raises(GitHubError):
        parse_pr_url(bad)


def test_extract_functions_from_source():
    funcs = extract_functions_from_source(SAMPLE, "pkg/session.py")
    ids = [f["id"] for f in funcs]
    assert ids == [
        "pkg/session.py/top_level",
        "pkg/session.py/Session/name",
        "pkg/session.py/Session/fetch",
        "pkg/session.py/Session/Inner/deep",
    ]  # nested helper() belongs to top_level, not listed separately
    name = funcs[1]
    assert name["start_line"] == 8  # includes the @property decorator
    assert name["code"].lstrip().startswith("@property")
    assert funcs[3]["class_name"] == "Session.Inner"


def test_extract_functions_skips_broken_files(tmp_path: Path):
    (tmp_path / "good.py").write_text("def ok():\n    pass\n")
    (tmp_path / "py2.py").write_text("print 'old python 2'\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.py").write_text("def nope(): pass\n")
    funcs, stats = extract_functions(tmp_path)
    assert [f["id"] for f in funcs] == ["good.py/ok"]
    assert stats == {"python_files": 2, "skipped_files": 1, "function_count": 1}


def test_api_rejects_bad_url():
    client = TestClient(app)
    resp = client.post("/api/functions", json={"pr_url": "not a link"})
    assert resp.status_code == 400
    assert "pull request link" in resp.json()["detail"]
