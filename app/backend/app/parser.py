"""Find every function and method in a folder of Python code."""

import ast
from pathlib import Path

# Same limit as the data pipeline (src/process/helpers/get_repo_structure.py):
# files over 1 MB are usually generated code and are skipped.
MAX_FILE_BYTES = 1 * 1024 * 1024

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox"}


def extract_functions_from_source(source: str, file_path: str) -> list[dict]:
    """Return the functions defined in one Python file.

    Each function gets an `id` in the same format the training data uses:
      "path/to/file.py/function_name"         for a top-level function
      "path/to/file.py/ClassName/method_name" for a method
    Functions nested inside other functions are counted as part of their parent.
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    results: list[dict] = []

    def visit(body: list[ast.stmt], class_path: list[str]) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, class_path + [node.name])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                class_name = ".".join(class_path) or None
                # Include decorators (e.g. @property) in the code shown to the user
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                end = node.end_lineno or node.lineno
                results.append(
                    {
                        "id": "/".join([file_path, *class_path, node.name]),
                        "name": node.name,
                        "class_name": class_name,
                        "file": file_path,
                        "start_line": start,
                        "end_line": end,
                        "code": "\n".join(lines[start - 1 : end]),
                    }
                )

    visit(tree.body, [])
    return results


def extract_functions(repo_dir: Path) -> tuple[list[dict], dict]:
    """Walk a repository folder and collect functions from every .py file.

    Returns (functions, stats).
    """
    repo_dir = Path(repo_dir)
    functions: list[dict] = []
    stats = {"python_files": 0, "skipped_files": 0}

    for path in sorted(repo_dir.rglob("*.py")):
        rel_parts = path.relative_to(repo_dir).parts
        if any(part in SKIP_DIRS for part in rel_parts) or not path.is_file():
            continue
        stats["python_files"] += 1
        rel_path = "/".join(rel_parts)
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                stats["skipped_files"] += 1
                continue
            source = path.read_text(encoding="utf-8-sig", errors="replace")
            functions.extend(extract_functions_from_source(source, rel_path))
        except (SyntaxError, ValueError, RecursionError, OSError):
            # e.g. Python 2 code, or files that are not valid Python
            stats["skipped_files"] += 1

    stats["function_count"] = len(functions)
    return functions, stats
