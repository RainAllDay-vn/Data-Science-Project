"""Compute ground-truth function-localization metrics for merged pull requests.

Pure functions — no I/O. The wiring in main.py is responsible for fetching the
PR files via github.get_pull_request_files and translating any failure into a
`status="unavailable"` GroundTruthResult, so a transient GitHub error never
breaks the main ranking request.
"""

from __future__ import annotations

import re
from typing import Iterable

from .github import GitHubError, PullRequest, get_pull_request_files

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_patch_hunks(patch: str) -> list[dict]:
    """Parse a unified-diff patch and return per-hunk old-side line numbers.

    For pure-insertion hunks (no `-` lines, e.g. ``@@ -20,0 +22,2 @@``) the
    insertion is anchored to the line that exists just before the new content in
    the base file (``old_start - 1``). When context lines precede the first
    ``+`` line, each insertion cluster is anchored on the most recent context
    line instead — so multi-cluster context-only hunks yield one anchor per
    cluster (deduped & sorted). When the insertion is at the very top of a
    brand-new file (``@@ -0,0 +1,N @@``) there is no anchor and ``old_lines``
    is empty.
    """
    if not patch:
        return []
    hunks: list[dict] = []
    lines = patch.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        m = _HUNK_RE.match(lines[i])
        if not m:
            i += 1
            continue
        old_start = int(m.group(1))
        new_start = int(m.group(3))
        i += 1
        current_old = old_start
        old_lines: list[int] = []
        # Track the most recent context line so a `+` cluster can anchor on
        # the line it actually follows (not blindly on old_start - 1).
        last_context: int | None = None
        # Anchors for `+` clusters in a context-only hunk: one per cluster,
        # deduped. Used only when the hunk has no `-` lines.
        insertion_anchors: set[int] = set()
        in_plus_cluster = False
        while i < n:
            line = lines[i]
            if line.startswith("@@") or line.startswith("diff --git"):
                break
            if line.startswith("---") or line.startswith("+++"):
                i += 1
                continue
            if line.startswith("+"):
                if not in_plus_cluster:
                    # First line of a new `+` cluster: record its anchor.
                    if last_context is not None:
                        insertion_anchors.add(last_context)
                    elif old_start > 0:
                        insertion_anchors.add(old_start - 1)
                in_plus_cluster = True
                i += 1
                continue
            if line.startswith("-"):
                old_lines.append(current_old)
                current_old += 1
                in_plus_cluster = False
                i += 1
                continue
            if line.startswith("\\"):
                # "\ No newline at end of file" — metadata, no line movement.
                i += 1
                continue
            # Context line advances the old-side cursor.
            last_context = current_old
            current_old += 1
            in_plus_cluster = False
            i += 1
        # Context-only hunk with insertions (no `-`): use the per-cluster
        # anchors recorded above (deduped & sorted). This replaces the old
        # ``[old_start - 1]`` fallback that ignored preceding context lines.
        if not old_lines and insertion_anchors:
            old_lines = sorted(insertion_anchors)
        hunks.append(
            {"old_start": old_start, "new_start": new_start, "old_lines": old_lines}
        )
    return hunks


def _narrowest_function(file_funcs: list[dict], old_line: int) -> dict | None:
    """Pick the smallest function in `file_funcs` that contains `old_line`."""
    enclosing = [
        fn
        for fn in file_funcs
        if int(fn["start_line"]) <= old_line <= int(fn["end_line"])
    ]
    if not enclosing:
        return None
    return min(enclosing, key=lambda fn: fn["end_line"] - fn["start_line"])


def _file_changed_python_files(pr_files: Iterable[dict]) -> list[dict]:
    return [f for f in pr_files if str(f.get("filename", "")).endswith(".py")]


def compute_ground_truth(
    pr_files: list[dict],
    functions: list[dict],
    ranked_ids: list[str],
    scores_by_id: dict[str, float],
) -> dict:
    """Compute ground-truth metrics from PR file entries + base-commit candidates.

    Parameters
    ----------
    pr_files:
        Output of ``github.get_pull_request_files`` — one dict per changed file.
    functions:
        Candidate list for the base commit; each item has ``id``, ``file``,
        ``start_line``, ``end_line``, ``name``, optional ``class_name``.
    ranked_ids:
        All candidate IDs in best-first similarity order (rank 1 first).
    scores_by_id:
        Mapping ``id -> similarity score`` for the same candidates.

    Returns
    -------
    A dict shaped like ``GroundTruthResult`` with at minimum: status,
    changed_files_count, changed_python_files, matched_function_ids,
    matched_functions, unmatched_files, positive_count, hits_at_k,
    first_hit_rank, reciprocal_rank.
    """
    python_files = _file_changed_python_files(pr_files)
    if not python_files:
        return _build_result(
            status="no_python_changes",
            reason="The pull request touches no .py files.",
            matched_ids=[],
            matched_records=[],
            unmatched_files=[],
            changed_python_files=[],
            ranked_ids=ranked_ids,
            scores_by_id=scores_by_id,
        )

    # Pre-bucket functions by file for O(1) lookup per file.
    by_file: dict[str, list[dict]] = {}
    for fn in functions:
        by_file.setdefault(fn["file"], []).append(fn)

    matched_ids: set[str] = set()
    matched_records: dict[str, dict] = {}  # id -> record
    unmatched_files: list[str] = []
    changed_python_files: list[str] = []

    for entry in python_files:
        filename = entry.get("filename") or ""
        prev_filename = entry.get("previous_filename") or filename
        status = entry.get("status") or "modified"
        patch = entry.get("patch") or ""
        changed_python_files.append(filename)

        if status == "added":
            # Brand-new file: no base function to attribute. We still list it
            # in changed_python_files so the UI can show the breakdown.
            continue

        lookup_file = prev_filename if status == "renamed" else filename
        file_funcs = by_file.get(lookup_file, [])
        hunks = parse_patch_hunks(patch)
        file_matched_any = False

        for hunk in hunks:
            for old_line in hunk["old_lines"]:
                fn = _narrowest_function(file_funcs, old_line)
                if fn is None:
                    continue
                fid = fn["id"]
                matched_ids.add(fid)
                file_matched_any = True
                if fid not in matched_records:
                    matched_records[fid] = fn

        if not file_matched_any:
            # File has old-side hunks but none of the changed lines fall in a
            # candidate function (no candidates for that file, or the change
            # is outside every function body).
            unmatched_files.append(filename)

    return _build_result(
        status="available",
        reason=None,
        matched_ids=sorted(matched_ids),
        matched_records=[matched_records[fid] for fid in sorted(matched_ids)],
        unmatched_files=unmatched_files,
        changed_python_files=changed_python_files,
        ranked_ids=ranked_ids,
        scores_by_id=scores_by_id,
    )


def _build_result(
    *,
    status: str,
    reason: str | None,
    matched_ids: list[str],
    matched_records: list[dict],
    unmatched_files: list[str],
    changed_python_files: list[str],
    ranked_ids: list[str],
    scores_by_id: dict[str, float],
) -> dict:
    rank_lookup = {fid: idx + 1 for idx, fid in enumerate(ranked_ids)}
    matched_functions: list[dict] = []
    first_hit_rank: int | None = None
    for fn in matched_records:
        fid = fn["id"]
        rank = rank_lookup.get(fid)
        matched_functions.append(
            {
                "id": fid,
                "file": fn.get("file", ""),
                "name": fn.get("name", ""),
                "class_name": fn.get("class_name"),
                "rank": rank,
                "score": scores_by_id.get(fid),
            }
        )
        if rank is not None and (first_hit_rank is None or rank < first_hit_rank):
            first_hit_rank = rank

    hits_at = {k: False for k in (1, 3, 5, 10)}
    if first_hit_rank is not None:
        for k in hits_at:
            hits_at[k] = first_hit_rank <= k
    reciprocal_rank = (1.0 / first_hit_rank) if first_hit_rank else None

    return {
        "status": status,
        "reason": reason,
        "changed_files_count": len(changed_python_files),
        "changed_python_files": changed_python_files,
        "matched_function_ids": matched_ids,
        "matched_functions": matched_functions,
        "unmatched_files": unmatched_files,
        "hits_at_1": hits_at[1],
        "hits_at_3": hits_at[3],
        "hits_at_5": hits_at[5],
        "hits_at_10": hits_at[10],
        "first_hit_rank": first_hit_rank,
        "reciprocal_rank": reciprocal_rank,
        "positive_count": len(matched_ids),
    }


def evaluate_ground_truth(
    pr: PullRequest,
    functions: list[dict],
    ranked_ids: list[str],
    scores_by_id: dict[str, float],
) -> dict:
    """Top-level wrapper used by main.py.

    Returns a ``GroundTruthResult``-shaped dict. Failures to fetch PR files are
    caught and reported as ``status="unavailable"`` so the main ranking request
    never fails because of ground-truth diagnostics.
    """
    if not pr.merged:
        return _build_result(
            status="not_merged",
            reason="PR is not merged yet",
            matched_ids=[],
            matched_records=[],
            unmatched_files=[],
            changed_python_files=[],
            ranked_ids=ranked_ids,
            scores_by_id=scores_by_id,
        )
    try:
        pr_files = get_pull_request_files(pr.owner, pr.repo, pr.number)
    except GitHubError as exc:
        return _build_result(
            status="unavailable",
            reason=f"Could not fetch PR files: {exc}",
            matched_ids=[],
            matched_records=[],
            unmatched_files=[],
            changed_python_files=[],
            ranked_ids=ranked_ids,
            scores_by_id=scores_by_id,
        )
    except Exception as exc:  # pragma: no cover — defensive fallback
        return _build_result(
            status="unavailable",
            reason=f"Ground-truth evaluation failed: {exc}",
            matched_ids=[],
            matched_records=[],
            unmatched_files=[],
            changed_python_files=[],
            ranked_ids=ranked_ids,
            scores_by_id=scores_by_id,
        )

    return compute_ground_truth(pr_files, functions, ranked_ids, scores_by_id)


__all__ = [
    "parse_patch_hunks",
    "compute_ground_truth",
    "evaluate_ground_truth",
]
