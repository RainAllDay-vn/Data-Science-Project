"""Find the candidate functions in a repository, using the training pipeline's own code.

The list of functions, their ids and the text given to the model all come from
the same helpers that step 5 uses (src/process/step5_get_train_by_repo.py):

  create_structure()               parses every .py file   (helpers/get_repo_structure.py)
  find_py_or_non_dict_with_path()  picks the candidates    (helpers/get_patch_info.py)

So the web app shows exactly the candidates the model was trained on. Do not
re-implement those rules here; change them in the pipeline instead.
"""

import os
import sys
from pathlib import Path

PROCESS_DIR = Path(__file__).resolve().parents[3] / "src" / "process"
if str(PROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(PROCESS_DIR))

from helpers.get_patch_info import find_py_or_non_dict_with_path  # noqa: E402
from helpers.get_repo_structure import (  # noqa: E402
    MAX_AST_FILE_SIZE,
    create_structure,
    repo_to_top_folder,
)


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
    stats = {"python_files": 0, "skipped_files": 0, "test_files_excluded": 0}
    for parts, entry in _walk_files(structure):
        file_id = "/".join(parts)
        real_file = _real_file(repo_dir, parts)
        stats["python_files"] += 1

        # parse_python_file returns text "" for unreadable or invalid Python;
        # create_structure stores empty entries for files over the size limit.
        too_big = (repo_dir / real_file).is_file() and os.path.getsize(repo_dir / real_file) > MAX_AST_FILE_SIZE
        if entry.get("text") == "" or too_big:
            stats["skipped_files"] += 1
        # Same test-file rule as find_py_or_non_dict_with_path
        elif "test" in parts[-1].lower() or (not include_tests and "test" in file_id.lower()):
            stats["test_files_excluded"] += 1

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
