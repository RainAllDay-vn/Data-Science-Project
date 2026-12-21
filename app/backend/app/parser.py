"""Find the candidate functions in a repository, using the training pipeline's own code.

The list of functions, their ids and the text given to the model all come from
the same helpers that step 5 uses (src/process/step5_get_train_by_repo.py):

  create_structure()               parses every .py file   (helpers/get_repo_structure.py)
  find_py_or_non_dict_with_path()  picks the candidates    (helpers/get_patch_info.py)

So the web app shows exactly the candidates the model was trained on. Do not
re-implement those rules here; change them in the pipeline instead.
"""

import ast
import os
import sys
from pathlib import Path

PROCESS_DIR = Path(__file__).resolve().parents[3] / "src" / "process"
if str(PROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(PROCESS_DIR))

from helpers.get_patch_info import find_py_or_non_dict_with_path  # noqa: E402
from helpers import get_repo_structure as _repo_structure  # noqa: E402
from helpers.get_repo_structure import create_structure, repo_to_top_folder  # noqa: E402


def _max_ast_file_size() -> int:
    """Resolve MAX_AST_FILE_SIZE at call time so tests can monkeypatch it."""
    return getattr(_repo_structure, "MAX_AST_FILE_SIZE")

_SKIPPED_SAMPLE_CAP = 50


def top_folder_for(owner: str, repo: str) -> str:
    """Folder name step 5 checks a repository out into.

    It matters because files in the repository root get it as an id prefix,
    e.g. "requests/setup.py/...". Same rule as RepoWorktreeContext.
    """
    full_name = f"{owner}/{repo}".lower()
    for name, folder in repo_to_top_folder.items():
        if name.lower() == full_name:
            return folder
    return repo


def is_pytest_repo(owner: str) -> bool:
    """Step 5 drops files with "test" anywhere in their path. For pytest's own
    repositories (`is_pytest = inst_id.startswith("pytest-dev__")`) it only drops
    files with "test" in the file name, since all of pytest lives in src/_pytest/."""
    return owner.lower() == "pytest-dev"


def _walk_files(structure: dict):
    """Yield (path_parts, file_entry) for every .py file, in the same order as
    find_py_or_non_dict_with_path, so repeated ids resolve to the same function."""
    stack = [(structure, [])]
    while stack:
        current, path = stack.pop()
        for key, value in current.items():
            current_path = path + [key]
            if key.endswith(".py") and isinstance(value, dict) and "functions" in value:
                yield current_path, value
            elif isinstance(value, dict):
                stack.append((value, current_path))


def _real_file(repo_dir: Path, parts: list[str]) -> str:
    """Map a structure path back to the file's path in the repository.

    create_structure puts root-level files under the top folder name
    ("requests/setup.py" for "setup.py"), so the GitHub link needs the real path.
    """
    if (repo_dir.joinpath(*parts)).is_file():
        return "/".join(parts)
    if parts[0] == repo_dir.name and len(parts) > 1:
        return "/".join(parts[1:])
    return "/".join(parts)


def _analyze_python_file(repo_dir: Path, real_file: str) -> tuple[int, int]:
    """Return (async_function_count, class_count) for a Python file.

    Used only for diagnostics: the candidate list is built from
    find_py_or_non_dict_with_path and must remain identical regardless of these
    counters.
    """
    path = repo_dir / real_file
    try:
        if not path.is_file():
            return 0, 0
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            source = fh.read()
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError):
        return 0, 0
    async_count = 0
    class_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef):
            async_count += 1
        elif isinstance(node, ast.ClassDef):
            class_count += 1
    return async_count, class_count


def _is_too_big(repo_dir: Path, real_file: str) -> bool:
    try:
        return os.path.getsize(repo_dir / real_file) > _max_ast_file_size()
    except OSError:
        return False


def extract_functions(repo_dir: Path, owner: str, repo: str) -> tuple[list[dict], dict]:
    """Return (functions, stats) for a repository checked out at `repo_dir`.

    `repo_dir` must be named top_folder_for(owner, repo), like step 5's worktree.
    """
    repo_dir = Path(repo_dir)
    include_tests = is_pytest_repo(owner)

    structure = create_structure(str(repo_dir))
    # Exactly the candidates step 5 builds: {id: text given to the model}
    candidates = find_py_or_non_dict_with_path(structure, cond=include_tests)

    # Line numbers and plain code for the page. The pipeline output has no file
    # paths or line numbers, so they are read from the same parsed structure.
    details: dict[str, dict] = {}
    stats = {
        "python_files": 0,
        "skipped_files": 0,
        "test_files_excluded": 0,
        "skipped_too_big": 0,
        "skipped_invalid_python": 0,
        "skipped_other": 0,
        "async_functions_skipped": 0,
        "classes_seen": 0,
        "skipped_files_sample": [],
    }
    for parts, entry in _walk_files(structure):
        file_id = "/".join(parts)
        real_file = _real_file(repo_dir, parts)
        stats["python_files"] += 1

        # parse_python_file returns text "" for unreadable or invalid Python;
        # create_structure stores empty entries for files over the size limit.
        text_empty = entry.get("text") == [] or entry.get("text") == ""
        too_big = _is_too_big(repo_dir, real_file)

        if too_big or text_empty:
            stats["skipped_files"] += 1
            reason = "too_big" if too_big else "invalid_python"
            if reason == "too_big":
                stats["skipped_too_big"] += 1
                detail: str | None = (
                    f"{os.path.getsize(repo_dir / real_file)} bytes > "
                    f"{_max_ast_file_size()} byte limit"
                )
            else:
                stats["skipped_invalid_python"] += 1
                detail = "file could not be parsed as valid Python"
            if len(stats["skipped_files_sample"]) < _SKIPPED_SAMPLE_CAP:
                stats["skipped_files_sample"].append(
                    {"file": real_file, "reason": reason, "detail": detail}
                )
        # Same test-file rule as find_py_or_non_dict_with_path
        elif "test" in parts[-1].lower() or (not include_tests and "test" in file_id.lower()):
            stats["test_files_excluded"] += 1
            if len(stats["skipped_files_sample"]) < _SKIPPED_SAMPLE_CAP:
                stats["skipped_files_sample"].append(
                    {
                        "file": real_file,
                        "reason": "test",
                        "detail": "test files are not candidates (matches training rules)",
                    }
                )
        else:
            async_count, class_count = _analyze_python_file(repo_dir, real_file)
            stats["async_functions_skipped"] += async_count
            stats["classes_seen"] += class_count

        def add(fun: dict, class_name: str | None) -> None:
            func_id = "/".join([file_id, class_name, fun["name"]] if class_name else [file_id, fun["name"]])
            details[func_id] = {
                "name": fun["name"],
                "class_name": class_name,
                "file": real_file,
                "start_line": fun["start_line"],
                "end_line": fun["end_line"],
                "code": "\n".join(fun["text"]),
            }

        for fun in entry.get("functions", []):
            add(fun, None)
        for cls in entry.get("classes", []):
            for fun in cls.get("methods", []):
                add(fun, cls["name"])

    functions = [
        {"id": func_id, **details[func_id], "model_text": model_text}
        for func_id, model_text in candidates.items()
    ]
    stats["function_count"] = len(functions)
    return functions, stats
