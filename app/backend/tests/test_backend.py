from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.github import GitHubError, parse_pr_url
from app.main import app
from app.parser import extract_functions, is_pytest_repo, top_folder_for

SESSIONS = '''def top_level(x):
    def helper():
        return 1
    return helper() + x

try:
    import ujson
except ImportError:
    def loads(s):
        return s

class Session:
    @property
    def name(self):
        return "s"

    @name.setter
    def name(self, v):
        pass

    async def fetch(self, url):
        return url

    class Inner:
        def deep(self):
            pass
'''


def make_repo(tmp_path: Path) -> Path:
    """A tiny repository, in a folder named like step 5's worktree."""
    repo = tmp_path / "requests"
    (repo / "requests").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "setup.py").write_text("def setup_helper():\n    pass\n")
    (repo / "requests" / "sessions.py").write_text(SESSIONS)
    (repo / "requests" / "old.py").write_text("print 'old python 2'\n")
    (repo / "tests" / "test_x.py").write_text("def test_a():\n    pass\n")
    return repo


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


def test_extract_functions_matches_step5(tmp_path: Path):
    """The app must list exactly the candidates step 5 builds for training."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "process"))
    from helpers.get_patch_info import find_py_or_non_dict_with_path
    from helpers.get_repo_structure import create_structure

    repo = make_repo(tmp_path)
    funcs, stats = extract_functions(repo, "psf", "requests")
    expected = find_py_or_non_dict_with_path(create_structure(str(repo)), cond=False)
    assert {f["id"]: f["model_text"] for f in funcs} == expected


def test_extract_functions_follows_pipeline_rules(tmp_path: Path):
    funcs, stats = extract_functions(make_repo(tmp_path), "psf", "requests")
    by_id = {f["id"]: f for f in funcs}
    assert set(by_id) == {
        "requests/setup.py/setup_helper",  # root files get the top folder as prefix
        "requests/sessions.py/top_level",
        "requests/sessions.py/helper",  # nested functions are listed on their own
        "requests/sessions.py/loads",  # functions inside try/if are found
        "requests/sessions.py/Session/name",  # getter and setter share one id
        "requests/sessions.py/Inner/deep",  # nested class: only the inner name
    }  # async functions and test files are not candidates
    assert by_id["requests/setup.py/setup_helper"]["file"] == "setup.py"
    name = by_id["requests/sessions.py/Session/name"]
    assert (name["start_line"], name["class_name"]) == (18, "Session")  # the setter wins, like in step 5
    # Existing fields plus the new P1 #4 diagnostics. The candidate list and
    # the existing counters must remain unchanged.
    assert stats == {
        "python_files": 4,
        "skipped_files": 1,
        "test_files_excluded": 1,
        "function_count": 6,
        "skipped_too_big": 0,
        "skipped_invalid_python": 1,
        "skipped_other": 0,
        "async_functions_skipped": 1,
        "classes_seen": 2,
        "skipped_files_sample": [
            {"file": "tests/test_x.py", "reason": "test",
             "detail": "test files are not candidates (matches training rules)"},
            {"file": "requests/old.py", "reason": "invalid_python",
             "detail": "file could not be parsed as valid Python"},
        ],
    }


def test_pytest_repos_keep_test_folders(tmp_path: Path):
    """pytest's code lives in src/_pytest/, so for pytest only test *file names* are dropped."""
    assert is_pytest_repo("pytest-dev") and not is_pytest_repo("psf")
    repo = make_repo(tmp_path)
    (repo / "_pytest").mkdir()
    (repo / "_pytest" / "runner.py").write_text("def run():\n    pass\n")

    ids = {f["id"] for f in extract_functions(repo, "psf", "requests")[0]}
    assert "_pytest/runner.py/run" not in ids

    funcs, stats = extract_functions(repo, "pytest-dev", "requests")
    ids = {f["id"] for f in funcs}
    assert "_pytest/runner.py/run" in ids
    assert "tests/test_x.py/test_a" not in ids
    assert stats["test_files_excluded"] == 1


def test_top_folder_for():
    assert top_folder_for("pvlib", "pvlib-python") == "pvlib-python"
    assert top_folder_for("Django", "Django") == "django"
    assert top_folder_for("someone", "tool") == "tool"


def test_api_rejects_bad_url():
    client = TestClient(app)
    resp = client.post("/api/functions", json={"pr_url": "not a link"})
    assert resp.status_code == 400
    assert "pull request link" in resp.json()["detail"]


def test_top_k_orders_by_score():
    import numpy as np

    from app.ranker import top_k

    funcs = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    query = np.array([0.0, 1.0])
    assert [i for i, _ in top_k(query, funcs, k=2)] == [2, 1]
    assert top_k(query, np.zeros((0, 2)), k=5) == []


def test_api_returns_ranked_top_functions(tmp_path: Path, monkeypatch):
    """Whole request with GitHub and the model replaced by fakes."""
    import numpy as np

    from app import main, ranker
    from app.github import PullRequest

    functions = [
        {"id": f"pkg/m.py/f{i}", "name": f"f{i}", "class_name": None, "file": "pkg/m.py",
         "start_line": i, "end_line": i, "code": f"def f{i}(): pass", "model_text": f"t{i}"}
        for i in range(60)
    ]
    pr = PullRequest(owner="o", repo="r", number=1, title="Fix f7", body="", html_url="u",
                     state="closed", merged=True, base_ref="main", base_sha="abc")
    monkeypatch.setattr(main, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(main, "get_pull_request", lambda *a: pr)
    monkeypatch.setattr(main, "_load_or_build_functions", lambda *a: (
        functions, {"python_files": 1, "skipped_files": 0, "test_files_excluded": 0, "function_count": 60}, False))
    # Function i points further away from the query the further it is from f7
    monkeypatch.setattr(ranker, "embed_functions", lambda texts, on_progress=None: np.array(
        [[1.0 / (1 + abs(int(t[1:]) - 7))] for t in texts]))
    monkeypatch.setattr(ranker, "embed_query", lambda title, body: np.array([1.0]))

    resp = TestClient(app).post("/api/functions", json={"pr_url": "https://github.com/o/r/pull/1"})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["functions"]) == main.TOP_K
    first = data["functions"][0]
    assert (first["id"], first["rank"], first["score"]) == ("pkg/m.py/f7", 1, 1.0)
    # include_model_text defaults to False, so the field is present-but-null.
    assert first["model_text"] is None
    assert data["model"] == ranker.MODEL_NAME
    assert list((tmp_path / "o__r").glob("*.npy"))  # embeddings were cached
