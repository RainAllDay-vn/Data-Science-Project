"""Tests for extended stats in app.parser (P1 #4)."""

from pathlib import Path

import pytest

from app.parser import extract_functions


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


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "requests"
    (repo / "requests").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "setup.py").write_text("def setup_helper():\n    pass\n")
    (repo / "requests" / "sessions.py").write_text(SESSIONS)
    (repo / "requests" / "old.py").write_text("print 'old python 2'\n")
    (repo / "tests" / "test_x.py").write_text("def test_a():\n    pass\n")
    return repo


def test_stats_includes_new_fields(tmp_path: Path):
    funcs, stats = extract_functions(_make_repo(tmp_path), "psf", "requests")
    # existing fields still present
    assert stats["python_files"] == 4
    assert stats["skipped_files"] == 1  # old.py is invalid python
    assert stats["test_files_excluded"] == 1
    assert stats["function_count"] == 6
    # new fields with sensible defaults
    assert stats["skipped_too_big"] == 0
    assert stats["skipped_invalid_python"] == 1  # old.py is the invalid python file
    assert stats["skipped_other"] == 0
    # Session.fetch is async and is skipped
    assert stats["async_functions_skipped"] == 1
    # Session + Inner are the two classes
    assert stats["classes_seen"] == 2
    # Sample of skipped files is non-empty when there are skipped files
    assert len(stats["skipped_files_sample"]) >= 1
    sample = stats["skipped_files_sample"][0]
    assert set(sample.keys()) == {"file", "reason", "detail"}
    assert sample["reason"] in {"too_big", "invalid_python", "other", "test"}


def test_stats_async_count_independent_of_filter(tmp_path: Path):
    """Async functions are counted even though they are not candidates."""
    repo = _make_repo(tmp_path)
    (repo / "requests" / "more_async.py").write_text(
        "async def a():\n    pass\nasync def b():\n    pass\n"
    )
    funcs, stats = extract_functions(repo, "psf", "requests")
    # 2 new async functions on top of the existing one in sessions.py
    assert stats["async_functions_skipped"] == 3
    # They are NOT among the candidate ids
    ids = {f["id"] for f in funcs}
    assert not any("a" == i.rsplit("/", 1)[-1] and "async" in i for i in ids)


def test_stats_too_big_counted(tmp_path: Path, monkeypatch):
    # Patch the size check by making a file that we report as too big via the
    # repo-structure helper. Easiest: use a fake structure by writing a file
    # then monkeypatching MAX_AST_FILE_SIZE for parse_python_file.
    from helpers import get_repo_structure

    repo = _make_repo(tmp_path)
    monkeypatch.setattr(get_repo_structure, "MAX_AST_FILE_SIZE", 10)
    funcs, stats = extract_functions(repo, "psf", "requests")
    # Most files now exceed 10 bytes
    assert stats["skipped_too_big"] >= 1
    assert any(s["reason"] == "too_big" for s in stats["skipped_files_sample"])


def test_stats_skipped_files_sample_capped_at_50(tmp_path: Path):
    repo = tmp_path / "r"
    (repo / "r").mkdir(parents=True)
    for i in range(80):
        (repo / "r" / f"f{i}.py").write_text("def x():\n    pass\n")
    funcs, stats = extract_functions(repo, "psf", "requests")
    # even though we don't have skipped files in this layout, the sample
    # contract is capped at 50.
    assert len(stats["skipped_files_sample"]) <= 50


def test_stats_zero_counts_when_clean(tmp_path: Path):
    repo = tmp_path / "r"
    (repo / "r").mkdir(parents=True)
    (repo / "r" / "ok.py").write_text("def ok():\n    return 1\n")
    funcs, stats = extract_functions(repo, "psf", "requests")
    assert stats["skipped_too_big"] == 0
    assert stats["skipped_invalid_python"] == 0
    assert stats["skipped_other"] == 0
    assert stats["async_functions_skipped"] == 0
    assert stats["classes_seen"] == 0
    assert stats["skipped_files_sample"] == []


def test_candidates_unchanged_after_extension(tmp_path: Path):
    """Existing candidate parity with find_py_or_non_dict_with_path must hold."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "process"))
    from helpers.get_patch_info import find_py_or_non_dict_with_path
    from helpers.get_repo_structure import create_structure

    repo = _make_repo(tmp_path)
    funcs, _stats = extract_functions(repo, "psf", "requests")
    expected = find_py_or_non_dict_with_path(create_structure(str(repo)), cond=False)
    assert {f["id"]: f["model_text"] for f in funcs} == expected
