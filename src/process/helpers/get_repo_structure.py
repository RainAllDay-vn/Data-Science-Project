"""
Git Repository Structure Extractor & Worktree Manager.
Provides persistent git worktree context for fast delta checkouts across commits,
AST parsing with size safeguards, and playground cleanup utilities.
"""

import argparse
import ast
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import uuid
from tqdm import tqdm

repo_to_top_folder = {
    "django/django": "django",
    "sphinx-doc/sphinx": "sphinx",
    "scikit-learn/scikit-learn": "scikit-learn",
    "sympy/sympy": "sympy",
    "pytest-dev/pytest": "pytest",
    "matplotlib/matplotlib": "matplotlib",
    "astropy/astropy": "astropy",
    "pydata/xarray": "xarray",
    "mwaskom/seaborn": "seaborn",
    "psf/requests": "requests",
    "pylint-dev/pylint": "pylint",
    "pallets/flask": "flask",
    "sqlfluff/sqlfluff": "sqlfluff",
    "marshmallow-code/marshmallow": "marshmallow",
    "pvlib/pvlib-python": "pvlib-python",
    "pylint-dev/astroid": "astroid",
    "pyvista/pyvista": "pyvista",
    "pydicom/pydicom": "pydicom",
}

# 1 MB AST parsing limit: skips auto-generated, minified, or massive bundle files
MAX_AST_FILE_SIZE = 1 * 1024 * 1024


def _safe_rmtree(path):
    """Safely delete directory trees on Windows, handling read-only git files and long paths."""
    if not os.path.exists(path):
        return

    def _remove_readonly(func, p, exc_info):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except Exception:
            pass

    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_remove_readonly)
        else:
            shutil.rmtree(path, onerror=_remove_readonly)
    except Exception:
        pass

    if os.path.exists(path):
        abs_path = os.path.abspath(path)
        if sys.platform.startswith("win") and not abs_path.startswith("\\\\?\\"):
            abs_path = "\\\\?\\" + abs_path
        for root, dirs, files in os.walk(abs_path, topdown=False):
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    os.chmod(fpath, stat.S_IWRITE)
                    os.unlink(fpath)
                except Exception:
                    pass
            for dname in dirs:
                dpath = os.path.join(root, dname)
                try:
                    os.rmdir(dpath)
                except Exception:
                    pass
        try:
            os.rmdir(abs_path)
        except Exception:
            pass


def _get_cache_dir(repo_name, playground_dir):
    cache_root = os.path.join(playground_dir, "cache")
    safe_name = repo_name.replace("/", "__") + ".git"
    return os.path.join(cache_root, safe_name)


def ensure_repo_cache(repo_name, playground_dir):
    """Ensure a local bare Git cache repository exists for repo_name and cleans stale locks."""
    cache_path = _get_cache_dir(repo_name, playground_dir)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if not os.path.exists(os.path.join(cache_path, "HEAD")):
        subprocess.run(
            ["git", "init", "--bare", cache_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                cache_path,
                "remote",
                "add",
                "origin",
                f"https://github.com/{repo_name}.git",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        subprocess.run(
            ["git", "-C", cache_path, "config", "core.longpaths", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

    # Clean stale lock files left behind by interrupted or killed processes
    for lock_name in ("shallow.lock", "index.lock", "HEAD.lock", "config.lock"):
        lock_file = os.path.join(cache_path, lock_name)
        if os.path.exists(lock_file):
            try:
                os.remove(lock_file)
            except OSError:
                pass

    return cache_path


def prefetch_repo_commits(repo_name, commits, playground_dir, chunk_size=50):
    """Pre-fetch any commits missing from the local bare cache in batches."""
    cache_path = ensure_repo_cache(repo_name, playground_dir)
    missing = []
    for commit in set(commits):
        if not commit:
            continue
        res = subprocess.run(
            ["git", "-C", cache_path, "cat-file", "-e", f"{commit}^{{commit}}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode != 0:
            missing.append(commit)

    if missing:
        for i in range(0, len(missing), chunk_size):
            chunk = missing[i : i + chunk_size]
            cmd = ["git", "-C", cache_path, "fetch", "--depth", "1", "origin"] + chunk
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                for commit in chunk:
                    subprocess.run(
                        ["git", "-C", cache_path, "fetch", "--depth", "1", "origin", commit],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
    return cache_path


def checkout_commit(repo_path, commit_id):
    """Checkout the specified commit in the given local git repository."""
    try:
        subprocess.run(
            ["git", "-C", repo_path, "-c", "core.longpaths=true", "checkout", "-f", "--detach", commit_id],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"Error checking out {commit_id} in {repo_path}: {e}")
    except Exception as e:
        print(f"Unexpected error checking out commit: {e}")


def create_worktree(repo_name, commit, target_worktree, playground_dir):
    """Create a detached Git worktree pointing to the local bare cache."""
    cache_path = ensure_repo_cache(repo_name, playground_dir)
    os.makedirs(os.path.dirname(target_worktree), exist_ok=True)
    subprocess.run(
        [
            "git",
            "-C",
            cache_path,
            "-c",
            "core.longpaths=true",
            "worktree",
            "add",
            "--force",
            "--detach",
            target_worktree,
            commit,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return target_worktree


def parse_python_file(file_path, file_content=None):
    """Parse a Python file to extract class and function definitions with line numbers."""
    if file_content is None:
        try:
            if os.path.exists(file_path) and os.path.getsize(file_path) > MAX_AST_FILE_SIZE:
                return [], [], ""
            with open(file_path, "r", encoding="utf-8", errors="replace") as file:
                file_content = file.read()
        except Exception:
            return [], [], ""
    else:
        if len(file_content) > MAX_AST_FILE_SIZE:
            return [], [], ""

    try:
        parsed_data = ast.parse(file_content)
    except Exception:
        return [], [], ""

    lines = file_content.splitlines()
    class_info = []
    function_names = []
    class_methods = set()

    for node in ast.walk(parsed_data):
        if isinstance(node, ast.ClassDef):
            methods = []
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    methods.append(
                        {
                            "name": item.name,
                            "start_line": item.lineno,
                            "end_line": item.end_lineno,
                            "text": lines[item.lineno - 1 : item.end_lineno],
                        }
                    )
                    class_methods.add(item.name)
            class_info.append(
                {
                    "name": node.name,
                    "start_line": node.lineno,
                    "end_line": node.end_lineno,
                    "methods": methods,
                }
            )
        elif isinstance(node, ast.FunctionDef):
            if node.name not in class_methods:
                function_names.append(
                    {
                        "name": node.name,
                        "start_line": node.lineno,
                        "end_line": node.end_lineno,
                        "text": lines[node.lineno - 1 : node.end_lineno],
                    }
                )

    del parsed_data
    return class_info, function_names, lines


def create_structure(directory_path):
    """Create the structure of the repository directory by parsing Python files."""
    structure = {}

    for root, _, files in os.walk(directory_path):
        repo_name = os.path.basename(directory_path)
        relative_root = os.path.relpath(root, directory_path)
        if relative_root == ".":
            relative_root = repo_name
        curr_struct = structure
        for part in relative_root.split(os.sep):
            if part not in curr_struct:
                curr_struct[part] = {}
            curr_struct = curr_struct[part]
        for file_name in files:
            if file_name.endswith(".py"):
                file_path = os.path.join(root, file_name)
                try:
                    if os.path.getsize(file_path) > MAX_AST_FILE_SIZE:
                        curr_struct[file_name] = {
                            "classes": [],
                            "functions": [],
                            "text": [],
                        }
                        continue
                except OSError:
                    pass
                class_info, function_names, file_lines = parse_python_file(file_path)
                curr_struct[file_name] = {
                    "classes": class_info,
                    "functions": function_names,
                    "text": file_lines,
                }
            else:
                curr_struct[file_name] = {}

    return structure


class RepoWorktreeContext:
    """
    Context manager managing a persistent worktree for a single repository worker.
    Allows fast in-place delta checkouts across multiple instances/commits without
    repeatedly creating and destroying worktrees on Windows NTFS (10x-15x faster).
    """

    def __init__(self, repo_name, repo_playground):
        self.repo_name = repo_name
        self.repo_playground = repo_playground
        self.top_folder = repo_to_top_folder.get(repo_name, repo_name.split("/")[-1])
        self.unique_worker = os.path.join(
            repo_playground, "workers", f"w_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        )
        self.target_worktree = os.path.join(self.unique_worker, self.top_folder)
        self.cache_path = _get_cache_dir(repo_name, repo_playground)
        self.current_commit = None

    def __enter__(self):
        return self

    def prefetch(self, commits, chunk_size=50):
        if not commits:
            return
        prefetch_repo_commits(self.repo_name, commits, self.repo_playground, chunk_size=chunk_size)

    def get_structure(self, commit_id, instance_id):
        if not commit_id:
            return None
        try:
            if not os.path.exists(self.target_worktree):
                create_worktree(self.repo_name, commit_id, self.target_worktree, self.repo_playground)
                self.current_commit = commit_id
            elif self.current_commit != commit_id:
                checkout_commit(self.target_worktree, commit_id)
                subprocess.run(
                    ["git", "-C", self.target_worktree, "-c", "core.longpaths=true", "clean", "-fdx"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.current_commit = commit_id

            structure = create_structure(self.target_worktree)
            return {
                "repo": self.repo_name,
                "base_commit": commit_id,
                "structure": structure,
                "instance_id": instance_id,
            }
        except Exception as e:
            print(f"Error extracting structure for {instance_id} at {commit_id}: {e}")
            return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            subprocess.run(
                ["git", "-C", self.cache_path, "worktree", "prune"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass
        _safe_rmtree(self.unique_worker)


def cleanup_orphaned_worktrees(repo_playground, max_age_hours=1.0):
    """
    Safely clean up orphaned worker worktree directories older than max_age_hours.
    Prevents deletion of worktrees actively used by running workers.
    Also executes `git worktree prune` across all bare cache repositories.
    """
    workers_dir = os.path.join(repo_playground, "workers")
    if not os.path.exists(workers_dir):
        return 0

    now = time.time()
    cutoff = now - (max_age_hours * 3600)
    cleaned_count = 0

    for item in os.listdir(workers_dir):
        item_path = os.path.join(workers_dir, item)
        if not os.path.isdir(item_path):
            continue
        try:
            mtime = os.path.getmtime(item_path)
            if mtime < cutoff:
                _safe_rmtree(item_path)
                cleaned_count += 1
        except Exception as e:
            print(f"Warning: could not clean orphaned worker {item}: {e}")

    cache_dir = os.path.join(repo_playground, "cache")
    if os.path.exists(cache_dir):
        for git_dir in os.listdir(cache_dir):
            git_path = os.path.join(cache_dir, git_dir)
            if os.path.isdir(git_path) and os.path.exists(os.path.join(git_path, "HEAD")):
                wt_dir = os.path.join(git_path, "worktrees")
                if os.path.exists(wt_dir) and os.listdir(wt_dir):
                    try:
                        subprocess.run(
                            ["git", "-C", git_path, "worktree", "prune"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    except Exception:
                        pass

    return cleaned_count


def get_project_structure_from_scratch(repo_name, commit_id, instance_id, repo_playground):
    """Fallback single-shot extraction for standalone instances."""
    with RepoWorktreeContext(repo_name, repo_playground) as ctx:
        res = ctx.get_structure(commit_id, instance_id)
        if res and "structure" in res:
            return res["structure"]
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Git repo structure extractor & playground maintenance")
    parser.add_argument("--cleanup", action="store_true", help="Clean up orphaned worker directories")
    parser.add_argument("--playground", type=str, default="data/playground", help="Playground directory path")
    parser.add_argument("--max_age_hours", type=float, default=1.0, help="Max age in hours for orphaned workers (default: 1.0)")
    args = parser.parse_args()

    if args.cleanup:
        c = cleanup_orphaned_worktrees(args.playground, args.max_age_hours)
        print(f"Cleaned up {c} orphaned worker directories in {args.playground}.")
