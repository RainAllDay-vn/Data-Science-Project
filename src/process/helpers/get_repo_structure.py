import argparse
import ast
import json
import os
import shutil
import subprocess
import uuid

import pandas as pd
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
    'pvlib/pvlib-python': 'pvlib-python', 
    'pylint-dev/astroid': 'astroid', 
    'pyvista/pyvista': 'pyvista', 
    'pydicom/pydicom': 'pydicom'
}


def checkout_commit(repo_path, commit_id):
    """Checkout the specified commit in the given local git repository."""
    subprocess.run(
        ["git", "-C", repo_path, "checkout", commit_id],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def clone_repo(repo_name, repo_playground):
    """Clones a repository into repo_playground/<top_folder>."""
    if repo_name not in repo_to_top_folder:
        repo_to_top_folder[repo_name] = repo_name.split('/')[-1]
    target_path = os.path.join(repo_playground, repo_to_top_folder[repo_name])
    try:
        subprocess.run(
            [
                "git",
                "clone",
                f"https://github.com/{repo_name}.git",
                target_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except Exception as e:
        print(f"Error cloning repository {repo_name}: {e}")
        return False


def process_repo_instances(instances, repo_playground):
    """
    Process all instances belonging to a single repository:
    1. Clones the repository ONCE into a unique playground folder.
    2. For each instance, checks out base_commit and extracts AST structure.
    3. Guarantees full cleanup of the cloned repository folder in a finally block.
    """
    if not instances:
        return []

    repo_name = instances[0]["repo"]
    if repo_name not in repo_to_top_folder:
        repo_to_top_folder[repo_name] = repo_name.split('/')[-1]

    unique_playground = os.path.join(repo_playground, str(uuid.uuid4()))
    os.makedirs(unique_playground, exist_ok=True)
    target_dir = os.path.join(unique_playground, repo_to_top_folder[repo_name])

    results = []
    try:
        ok = clone_repo(repo_name, unique_playground)
        if not ok or not os.path.exists(target_dir):
            print(f"Failed to clone {repo_name}. Skipping {len(instances)} tasks.")
            return []

        for inst in instances:
            commit_id = inst.get("base_commit")
            instance_id = inst.get("instance_id")
            if not commit_id:
                continue
            try:
                checkout_commit(target_dir, commit_id)
                structure = create_structure(target_dir)
                inst_copy = dict(inst)
                inst_copy["structure"] = {
                    "repo": repo_name,
                    "base_commit": commit_id,
                    "structure": structure,
                    "instance_id": instance_id,
                }
                results.append(inst_copy)
            except Exception as e:
                print(f"Error extracting structure for {instance_id} at {commit_id}: {e}")
        return results
    finally:
        if os.path.exists(unique_playground):
            shutil.rmtree(unique_playground, ignore_errors=True)


def get_project_structure_from_scratch(
    repo_name, commit_id, instance_id, repo_playground
):
    results = process_repo_instances(
        [{"repo": repo_name, "base_commit": commit_id, "instance_id": instance_id}],
        repo_playground
    )
    if results and "structure" in results[0]:
        return results[0]["structure"]
    return None



def parse_python_file(file_path, file_content=None):
    """Parse a Python file to extract class and function definitions with their line numbers.
    :param file_path: Path to the Python file.
    :return: Class names, function names, and file contents
    """
    if file_content is None:
        try:
            with open(file_path, "r") as file:
                file_content = file.read()
                parsed_data = ast.parse(file_content)
        except Exception as e:  # Catch all types of exceptions
            # print(f"Error in file {file_path}: {e}")
            return [], [], ""
    else:
        try:
            parsed_data = ast.parse(file_content)
        except Exception as e:  # Catch all types of exceptions
            # print(f"Error in file {file_path}: {e}")
            return [], [], ""

    class_info = []
    function_names = []
    class_methods = set()

    for node in ast.walk(parsed_data):
        if isinstance(node, ast.ClassDef):
            methods = []
            for n in node.body:
                if isinstance(n, ast.FunctionDef):
                    methods.append(
                        {
                            "name": n.name,
                            "start_line": n.lineno,
                            "end_line": n.end_lineno,
                            "text": file_content.splitlines()[
                                n.lineno - 1 : n.end_lineno
                            ],
                        }
                    )
                    class_methods.add(n.name)
            class_info.append(
                {
                    "name": node.name,
                    "start_line": node.lineno,
                    "end_line": node.end_lineno,
                    "text": file_content.splitlines()[
                        node.lineno - 1 : node.end_lineno
                    ],
                    "methods": methods,
                }
            )
        elif isinstance(node, ast.FunctionDef) and not isinstance(
            node, ast.AsyncFunctionDef
        ):
            if node.name not in class_methods:
                function_names.append(
                    {
                        "name": node.name,
                        "start_line": node.lineno,
                        "end_line": node.end_lineno,
                        "text": file_content.splitlines()[
                            node.lineno - 1 : node.end_lineno
                        ],
                    }
                )

    return class_info, function_names, file_content.splitlines()


def create_structure(directory_path):
    """Create the structure of the repository directory by parsing Python files.
    :param directory_path: Path to the repository directory.
    :return: A dictionary representing the structure.
    """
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
                class_info, function_names, file_lines = parse_python_file(file_path)
                curr_struct[file_name] = {
                    "classes": class_info,
                    "functions": function_names,
                    "text": file_lines,
                }
            else:
                curr_struct[file_name] = {}

    return structure
