"""Tests for the ground-truth evaluation helpers (P1 #2)."""

import pytest

from app import ground_truth


# ---------- parse_patch_hunks ----------

def test_parse_patch_hunks_modification():
    patch = (
        "@@ -10,3 +10,3 @@\n"
        " unchanged\n"
        "-old line\n"
        "+new line\n"
        " trailing\n"
    )
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 1
    h = hunks[0]
    assert h["old_start"] == 10
    # context line 10, deleted line 11
    assert h["old_lines"] == [11]
    assert h["new_start"] == 10


def test_parse_patch_hunks_pure_insertion_anchors_preceding_line():
    """A hunk with only `+` lines anchors to old_start - 1 (if old_start > 0)."""
    patch = (
        "@@ -20,0 +22,3 @@\n"
        "+new line A\n"
        "+new line B\n"
        "+new line C\n"
    )
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 1
    h = hunks[0]
    assert h["old_start"] == 20
    # No `-` lines, so anchor at old_start - 1
    assert h["old_lines"] == [19]


def test_parse_patch_hunks_pure_insertion_at_top_of_file_has_no_anchor():
    patch = "@@ -0,0 +1,2 @@\n+a\n+b\n"
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 1
    assert hunks[0]["old_lines"] == []


def test_parse_patch_hunks_insertion_after_context_anchors_on_context_line():
    """When a hunk has only context + `+` lines (no `-`), each insertion's
    anchor is the most recent context line BEFORE the first `+`, not
    ``old_start - 1``.

    Example from the bug report:
        @@ -10,4 +10,5 @@
         def foo():
             x = 1
        +    z = 3
             y = 2
             return x + y

    Old line 10 is ``def foo():``, old line 11 is ``x = 1``; the insertion is
    after old line 11, so the anchor must be 11, not 9.
    """
    patch = (
        "@@ -10,4 +10,5 @@\n"
        " def foo():\n"
        "     x = 1\n"
        "+    z = 3\n"
        "     y = 2\n"
        "     return x + y\n"
    )
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 1
    h = hunks[0]
    assert h["old_start"] == 10
    assert h["old_lines"] == [11]


def test_parse_patch_hunks_pure_no_context_insertion_falls_back_to_old_start_minus_1():
    """A hunk like ``@@ -X,0 +A,B @@`` with no context at all and old_start > 0
    falls back to anchoring at ``old_start - 1`` (the last existing line)."""
    patch = (
        "@@ -20,0 +22,3 @@\n"
        "+new line A\n"
        "+new line B\n"
        "+new line C\n"
    )
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 1
    h = hunks[0]
    assert h["old_start"] == 20
    assert h["old_lines"] == [19]


def test_parse_patch_hunks_multiple_insertion_clusters_in_context_only_hunk():
    """When a single hunk has several `+` clusters interleaved with context
    and no `-` lines, every insertion's anchor is the most recent context
    line before that cluster — deduped & sorted.

    Pattern:
        @@ -10,6 +10,9 @@
         ctx_a              <- old 10
        +insert_before_b    <- anchor = 10
         ctx_b              <- old 11
        +insert_before_c    <- anchor = 11
         ctx_c              <- old 12
        +insert_before_d    <- anchor = 12
         ctx_d              <- old 13
    """
    patch = (
        "@@ -10,6 +10,9 @@\n"
        " ctx_a\n"
        "+insert_before_b\n"
        " ctx_b\n"
        "+insert_before_c\n"
        " ctx_c\n"
        "+insert_before_d\n"
        " ctx_d\n"
    )
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 1
    h = hunks[0]
    assert h["old_start"] == 10
    # Three insertion clusters, each anchored on its preceding context line.
    # Deduped & sorted: [10, 11, 12]
    assert h["old_lines"] == [10, 11, 12]


def test_parse_patch_hunks_consecutive_insertions_share_context_anchor():
    """When several `+` lines appear in a row (single cluster), they share the
    same preceding context anchor — only one entry, not N."""
    patch = (
        "@@ -10,3 +10,6 @@\n"
        " ctx_a\n"           # old 10
        "+insert_1\n"        # cluster starts after ctx_a -> anchor 10
        "+insert_2\n"
        "+insert_3\n"
        " ctx_b\n"           # old 11
    )
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 1
    h = hunks[0]
    assert h["old_start"] == 10
    assert h["old_lines"] == [10]


def test_parse_patch_hunks_insertion_before_first_context_uses_old_start_minus_1():
    """If the first content line in the hunk is a `+` (no preceding context),
    fall back to ``old_start - 1`` for that cluster."""
    patch = (
        "@@ -20,3 +20,5 @@\n"
        "+inserted_first\n"
        " ctx_a\n"           # old 20
        "+inserted_middle\n" # anchor = 20
        " ctx_b\n"           # old 21
    )
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 1
    h = hunks[0]
    assert h["old_start"] == 20
    # First insertion has no preceding context -> old_start - 1 = 19
    # Second insertion has ctx_a (20) as its preceding context -> 20
    assert h["old_lines"] == [19, 20]


def test_parse_patch_hunks_multiple_hunks():
    patch = (
        "@@ -1,2 +1,2 @@\n"
        "-a\n"
        "+A\n"
        " ctx\n"
        "@@ -40,2 +40,3 @@\n"
        " ctx\n"
        "-b\n"
        "+B1\n"
        "+B2\n"
    )
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 2
    # First hunk: deletion at old line 1, then context at 2
    assert hunks[0]["old_lines"] == [1]
    # Second hunk: context at 40, deletion at 41
    assert hunks[1]["old_lines"] == [41]


def test_parse_patch_hunks_deletion_only():
    patch = "@@ -5,2 +5,0 @@\n-removed\n-trailing\n"
    hunks = ground_truth.parse_patch_hunks(patch)
    assert hunks[0]["old_lines"] == [5, 6]


def test_parse_patch_hunks_skips_metadata_lines():
    """Index/section/file headers in a multi-file diff don't produce hunks here."""
    patch = (
        "diff --git a/pkg/x.py b/pkg/x.py\n"
        "--- a/pkg/x.py\n"
        "+++ b/pkg/x.py\n"
        "@@ -1 +1 @@\n-old\n+new\n"
    )
    hunks = ground_truth.parse_patch_hunks(patch)
    assert len(hunks) == 1
    assert hunks[0]["old_lines"] == [1]


def test_parse_patch_hunks_empty_patch():
    assert ground_truth.parse_patch_hunks("") == []
    assert ground_truth.parse_patch_hunks("not a real patch") == []


# ---------- compute_ground_truth ----------

def _functions():
    """Sample base-commit candidate list. Indices match the input list order."""
    return [
        {"id": "pkg/a.py/foo", "name": "foo", "class_name": None, "file": "pkg/a.py", "start_line": 10, "end_line": 20},
        {"id": "pkg/a.py/bar", "name": "bar", "class_name": None, "file": "pkg/a.py", "start_line": 30, "end_line": 40},
        {"id": "pkg/a.py/Baz/qux", "name": "qux", "class_name": "Baz", "file": "pkg/a.py", "start_line": 50, "end_line": 60},
        {"id": "pkg/b.py/run", "name": "run", "class_name": None, "file": "pkg/b.py", "start_line": 1, "end_line": 5},
    ]


def test_compute_ground_truth_basic_match():
    pr_files = [
        {
            "filename": "pkg/a.py",
            "previous_filename": "pkg/a.py",
            "status": "modified",
            "patch": "@@ -15 +15 @@\n-old foo body\n+new foo body\n",
        }
    ]
    # foo is the only candidate whose range covers old line 15
    ranked = ["pkg/a.py/foo", "pkg/a.py/bar", "pkg/a.py/Baz/qux"]
    scores = {"pkg/a.py/foo": 0.9, "pkg/a.py/bar": 0.5, "pkg/a.py/Baz/qux": 0.1}
    gt = ground_truth.compute_ground_truth(pr_files, _functions(), ranked, scores)
    assert gt["status"] == "available"
    assert gt["matched_function_ids"] == ["pkg/a.py/foo"]
    assert gt["matched_functions"][0]["rank"] == 1
    assert gt["matched_functions"][0]["score"] == 0.9
    assert gt["hits_at_1"] is True
    assert gt["hits_at_3"] is True
    assert gt["hits_at_5"] is True
    assert gt["hits_at_10"] is True
    assert gt["first_hit_rank"] == 1
    assert gt["reciprocal_rank"] == 1.0
    assert gt["positive_count"] == 1


def test_compute_ground_truth_picks_narrowest_match():
    pr_files = [
        {
            "filename": "pkg/a.py", "previous_filename": "pkg/a.py", "status": "modified",
            "patch": "@@ -55 +55 @@\n-x\n+y\n",  # line 55 — only Baz/qux covers 50-60
        }
    ]
    ranked = ["pkg/a.py/foo", "pkg/a.py/Baz/qux", "pkg/a.py/bar"]
    scores = {fid: 0.5 for fid in ranked}
    gt = ground_truth.compute_ground_truth(pr_files, _functions(), ranked, scores)
    assert gt["matched_function_ids"] == ["pkg/a.py/Baz/qux"]
    assert gt["matched_functions"][0]["rank"] == 2


def test_compute_ground_truth_hits_at_3_false_when_outside_top3():
    pr_files = [
        {
            "filename": "pkg/a.py", "previous_filename": "pkg/a.py", "status": "modified",
            "patch": "@@ -35 +35 @@\n-x\n+y\n",
        }
    ]
    ranked = ["pkg/a.py/foo", "pkg/a.py/Baz/qux", "pkg/a.py/bar"]
    scores = {fid: 0.5 for fid in ranked}
    gt = ground_truth.compute_ground_truth(pr_files, _functions(), ranked, scores)
    assert gt["matched_function_ids"] == ["pkg/a.py/bar"]
    assert gt["matched_functions"][0]["rank"] == 3
    assert gt["hits_at_1"] is False
    assert gt["hits_at_3"] is True
    assert gt["hits_at_5"] is True
    assert gt["hits_at_10"] is True
    assert gt["first_hit_rank"] == 3
    assert gt["reciprocal_rank"] == pytest.approx(1 / 3)


def test_compute_ground_truth_unmatched_python_file_reported():
    pr_files = [
        {
            "filename": "pkg/a.py", "previous_filename": "pkg/a.py", "status": "modified",
            "patch": "@@ -500 +500 @@\n-x\n+y\n",  # line 500 is not in any candidate
        }
    ]
    ranked = ["pkg/a.py/foo"]
    scores = {"pkg/a.py/foo": 0.1}
    gt = ground_truth.compute_ground_truth(pr_files, _functions(), ranked, scores)
    assert gt["status"] == "available"
    assert gt["matched_function_ids"] == []
    assert gt["unmatched_files"] == ["pkg/a.py"]
    assert gt["hits_at_1"] is False
    assert gt["positive_count"] == 0


def test_compute_ground_truth_pure_addition_anchored():
    """Pure addition at line 35 should anchor to old line 34, which is inside bar (30-40)."""
    pr_files = [
        {
            "filename": "pkg/a.py", "previous_filename": "pkg/a.py", "status": "modified",
            "patch": "@@ -35,0 +36,2 @@\n+inserted\n+also\n",
        }
    ]
    ranked = ["pkg/a.py/foo", "pkg/a.py/bar"]
    scores = {"pkg/a.py/foo": 0.7, "pkg/a.py/bar": 0.4}
    gt = ground_truth.compute_ground_truth(pr_files, _functions(), ranked, scores)
    assert gt["matched_function_ids"] == ["pkg/a.py/bar"]


def test_compute_ground_truth_rename_uses_previous_filename():
    pr_files = [
        {
            "filename": "pkg/renamed.py",
            "previous_filename": "pkg/old_name.py",
            "status": "renamed",
            "patch": "@@ -1 +1 @@\n-x\n+y\n",
        }
    ]
    # Rename from pkg/old_name.py - we need a candidate at that path
    functions = [
        {"id": "pkg/old_name.py/run", "name": "run", "class_name": None, "file": "pkg/old_name.py", "start_line": 1, "end_line": 10},
    ]
    ranked = ["pkg/old_name.py/run"]
    scores = {"pkg/old_name.py/run": 0.9}
    gt = ground_truth.compute_ground_truth(pr_files, functions, ranked, scores)
    assert gt["matched_function_ids"] == ["pkg/old_name.py/run"]


def test_compute_ground_truth_added_file_skipped():
    """status == 'added' has no base function to attribute, so it produces no match."""
    pr_files = [
        {
            "filename": "pkg/new.py", "previous_filename": None,
            "status": "added", "patch": "@@ -0,0 +1,2 @@\n+a\n+b\n",
        }
    ]
    ranked = ["pkg/a.py/foo"]
    scores = {"pkg/a.py/foo": 0.9}
    gt = ground_truth.compute_ground_truth(pr_files, _functions(), ranked, scores)
    assert gt["status"] == "available"
    # New file is not "changed python files with no candidate match" — it
    # never existed on the base commit.
    assert "pkg/new.py" not in gt["unmatched_files"]
    assert gt["matched_function_ids"] == []
    assert gt["changed_python_files"] == ["pkg/new.py"]


def test_compute_ground_truth_no_python_files():
    pr_files = [
        {"filename": "README.md", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b\n"},
        {"filename": "data.json", "status": "added", "patch": "@@ -0,0 +1 @@\n+{}\n"},
    ]
    ranked = ["pkg/a.py/foo"]
    scores = {"pkg/a.py/foo": 0.1}
    gt = ground_truth.compute_ground_truth(pr_files, _functions(), ranked, scores)
    assert gt["status"] == "no_python_changes"
    assert gt["matched_function_ids"] == []


def test_compute_ground_truth_changed_python_files_list():
    pr_files = [
        {"filename": "pkg/a.py", "previous_filename": "pkg/a.py", "status": "modified", "patch": "@@ -15 +15 @@\n-x\n+y\n"},
        {"filename": "pkg/c.py", "previous_filename": "pkg/c.py", "status": "modified", "patch": "@@ -1 +1 @@\n-x\n+y\n"},
        {"filename": "README.md", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b\n"},
    ]
    ranked = ["pkg/a.py/foo"]
    scores = {"pkg/a.py/foo": 0.9}
    gt = ground_truth.compute_ground_truth(pr_files, _functions(), ranked, scores)
    assert gt["changed_python_files"] == ["pkg/a.py", "pkg/c.py"]
    assert gt["changed_files_count"] == 2
    # pkg/c.py is unmatched
    assert "pkg/c.py" in gt["unmatched_files"]


def test_compute_ground_truth_multiple_matches_per_file():
    """Two hunks in the same file matching two different functions."""
    pr_files = [
        {
            "filename": "pkg/a.py", "previous_filename": "pkg/a.py", "status": "modified",
            "patch": (
                "@@ -15 +15 @@\n-x\n+y\n"
                "@@ -35 +35 @@\n-a\n+b\n"
            ),
        }
    ]
    ranked = ["pkg/a.py/foo", "pkg/a.py/bar"]
    scores = {"pkg/a.py/foo": 0.9, "pkg/a.py/bar": 0.8}
    gt = ground_truth.compute_ground_truth(pr_files, _functions(), ranked, scores)
    assert set(gt["matched_function_ids"]) == {"pkg/a.py/foo", "pkg/a.py/bar"}
    assert gt["first_hit_rank"] == 1  # foo is rank 1
    assert gt["hits_at_1"] is True


# ---------- evaluate_ground_truth (top-level helper) ----------

def test_evaluate_ground_truth_not_merged_returns_not_merged_status():
    from app.github import PullRequest

    pr = PullRequest(
        owner="o", repo="r", number=1, title="t", body="", html_url="u",
        state="open", merged=False, base_ref="main", base_sha="abc",
    )
    result = ground_truth.evaluate_ground_truth(pr, _functions(), ["pkg/a.py/foo"], {})
    assert result["status"] == "not_merged"
    assert "not merged" in (result["reason"] or "").lower()


def test_evaluate_ground_truth_falls_back_to_unavailable_on_error(monkeypatch):
    from app.github import PullRequest

    pr = PullRequest(
        owner="o", repo="r", number=1, title="t", body="", html_url="u",
        state="closed", merged=True, base_ref="main", base_sha="abc",
    )
    monkeypatch.setattr(
        ground_truth, "get_pull_request_files",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("network")),
    )
    result = ground_truth.evaluate_ground_truth(pr, _functions(), ["pkg/a.py/foo"], {})
    assert result["status"] == "unavailable"
    assert "network" in (result["reason"] or "")


def test_evaluate_ground_truth_happy_path(monkeypatch):
    from app.github import PullRequest

    pr = PullRequest(
        owner="o", repo="r", number=1, title="t", body="", html_url="u",
        state="closed", merged=True, base_ref="main", base_sha="abc",
    )
    pr_files = [
        {
            "filename": "pkg/a.py", "previous_filename": "pkg/a.py",
            "status": "modified", "patch": "@@ -15 +15 @@\n-x\n+y\n",
        }
    ]
    monkeypatch.setattr(ground_truth, "get_pull_request_files", lambda *a, **k: pr_files)
    result = ground_truth.evaluate_ground_truth(
        pr, _functions(), ["pkg/a.py/foo"], {"pkg/a.py/foo": 0.9},
    )
    assert result["status"] == "available"
    assert result["matched_function_ids"] == ["pkg/a.py/foo"]
