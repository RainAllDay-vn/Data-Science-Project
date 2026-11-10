import multiprocessing
import os
import sys
import argparse
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from helpers.get_repo_structure import get_project_structure_from_scratch
    from helpers.get_patch_info import *
except ImportError:
    from get_repo_structure.get_repo_structure import get_project_structure_from_scratch
    from get_repo_structure.get_patch_info import *

PLAYGROUND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "playground"))


def load_structure(instance, cache=None):
    if cache is not None:
        key = (instance['repo'], instance['base_commit'])
        if key in cache:
            instance['structure'] = cache[key]
            return instance

    try:
        structure = get_project_structure_from_scratch(
            instance['repo'], instance['base_commit'], instance['instance_id'], PLAYGROUND_DIR
        )
    except Exception as e:
        print("Error: ", str(e), " while scraping repo: ", instance['repo'])
        return None 
    
    if cache is not None and structure:
        cache[key] = structure
    instance['structure'] = structure 
    return instance


def process_instance(instance):
    query = instance['problem_statement']
    structure = instance['structure']
    
    try:
        data = find_py_or_non_dict_with_path(structure['structure'], cond=instance["instance_id"].startswith('pytest-dev__'))
        patch_info = parse_patch_full(instance['patch'], structure)
    except Exception as e:
        print("Error: ", str(e), " while processing instance: ", instance["instance_id"])
        return []

    changed_funcs = set()
    for fle, hunks in patch_info.items():
        for hunk in hunks:
            if hunk['function_changed'] and not hunk['newly_added']:
                if hunk['class_changed']:
                    changed_funcs.add(f'{fle}/{hunk["class_changed"]}/{hunk["function_changed"]}')
                else:
                    changed_funcs.add(f'{fle}/{hunk["function_changed"]}')
    
    neg_ids, neg_content = [], []
    pos_ids, pos_content = [], []
    for func, content in data.items():
        if func not in changed_funcs:
            neg_ids.append(func)
            neg_content.append(content)
        else:
            pos_ids.append(func)
            pos_content.append(content)
    
    instances = []
    for i in range(len(pos_ids)):
        instances.append(dict(query=query, positive_id=pos_ids[i], positive_code=pos_content[i], negative_ids=neg_ids, 
                              negative_codes=neg_content, repo=instance['repo'], 
                              base_commit=instance['base_commit'], instance_id=instance['instance_id']))
    
    return instances


def process_file(args_tuple):
    in_file, out_file = args_tuple
    if os.path.exists(out_file) and os.path.getsize(out_file) > 0:
        return

    try:
        dataset = pq.read_table(in_file).to_pylist()
    except Exception as e:
        print(f"Error reading {in_file}: {e}")
        return

    repo_cache = {}
    instances_with_codebase = [load_structure(inst, repo_cache) for inst in dataset]
    instances_with_codebase = [inst for inst in instances_with_codebase if inst is not None]

    results = [process_instance(inst) for inst in instances_with_codebase]
    
    # Flatten the list of lists
    ds = [item for sublist in results for item in sublist]
    if ds:
        ds = Dataset.from_list(ds)
        ds.to_parquet(out_file)
    else:
        table = pa.Table.from_arrays(
            [pa.array([], type=pa.string()) for _ in range(3)]
            + [pa.array([], type=pa.list_(pa.string())) for _ in range(2)]
            + [pa.array([], type=pa.string()) for _ in range(3)],
            names=[
                "query", "positive_id", "positive_code",
                "negative_ids", "negative_codes",
                "repo", "base_commit", "instance_id"
            ]
        )
        pq.write_table(table, out_file)


def main(args):
    if os.path.isdir(args.data_path):
        os.makedirs(args.output_dir, exist_ok=True)
        files = [
            f for f in sorted(os.listdir(args.data_path))
            if f.endswith('.parquet') and not f.endswith('.tests.parquet')
        ]
        tasks = []
        for f in files:
            in_file = os.path.join(args.data_path, f)
            out_name = f.replace("-task-instances.parquet", "-pairs.parquet") if "-task-instances.parquet" in f else f.replace(".parquet", "-pairs.parquet")
            out_file = os.path.join(args.output_dir, out_name)
            if not args.overwrite and os.path.exists(out_file) and os.path.getsize(out_file) > 0:
                continue
            tasks.append((in_file, out_file))

        if args.limit and args.limit > 0:
            tasks = tasks[:args.limit]

        print(f"Total parquet files to process: {len(tasks)}")
        num_processes = args.num_workers if args.num_workers > 0 else int(os.cpu_count() / 2)

        if num_processes > 1 and len(tasks) > 1:
            with multiprocessing.Pool(processes=num_processes) as pool:
                list(tqdm(pool.imap_unordered(process_file, tasks), total=len(tasks), desc="Processing parquet files"))
        else:
            for task in tqdm(tasks, desc="Processing parquet files"):
                process_file(task)
    else:
        out_file = args.save_file_name
        if os.path.dirname(out_file):
            os.makedirs(os.path.dirname(out_file), exist_ok=True)
        process_file((args.data_path, out_file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default="data/tasks", help="Path to tasks parquet file or directory")
    parser.add_argument('--output_dir', type=str, default="data/step5_output_parquet", help="Output directory when data_path is a directory")
    parser.add_argument('--save_file_name', type=str, default="repo_contrastive_premined.parquet", help="Output parquet file when data_path is a single file")
    parser.add_argument('--num_workers', type=int, default=0, help="Number of workers for multiprocessing.Pool (0 = CPU count / 2)")
    parser.add_argument('--limit', type=int, default=-1, help="Limit number of files to process (-1 for all)")
    parser.add_argument('--overwrite', action="store_true", default=False, help="Overwrite existing output files")

    args = parser.parse_args()
    main(args)
