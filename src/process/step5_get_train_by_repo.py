import multiprocessing
import os
import sys
import gc
import json
import time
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

try:
    from group_repo_tiers import group_repositories, TIER_CONFIGS
except ImportError:
    TIER_CONFIGS = [
        {"name": "small",  "desc": "<= 5 instances",    "workers": 6, "min": 0,   "max": 5},
        {"name": "medium", "desc": "6 - 30 instances",   "workers": 12, "min": 6,   "max": 30},
        {"name": "large",  "desc": "31 - 100 instances", "workers": 1, "min": 31,  "max": 100},
        {"name": "heavy",  "desc": "> 100 instances",   "workers": 1, "min": 101, "max": 9999999},
    ]
    group_repositories = None

PLAYGROUND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "playground"))

# 64-bit offset schema to support large repositories without Arrow 2GB offset overflow
PAIRS_SCHEMA = pa.schema([
    ("query", pa.large_string()),
    ("positive_id", pa.large_string()),
    ("positive_code", pa.large_string()),
    ("negative_ids", pa.large_list(pa.large_string())),
    ("negative_codes", pa.large_list(pa.large_string())),
    ("repo", pa.large_string()),
    ("base_commit", pa.large_string()),
    ("instance_id", pa.large_string()),
])


def format_duration(seconds):
    hours, rem = divmod(int(seconds), 3600)
    minutes, sec = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {sec}s"
    elif minutes > 0:
        return f"{minutes}m {sec}s"
    else:
        return f"{sec}s"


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
        return {"file": in_file, "status": "skipped", "pairs": 0, "error": None}

    try:
        dataset = pq.read_table(in_file).to_pylist()
    except Exception as e:
        err = f"Error reading {in_file}: {e}"
        print(err)
        return {"file": in_file, "status": "error", "pairs": 0, "error": err}

    try:
        repo_cache = {}
        instances_with_codebase = [load_structure(inst, repo_cache) for inst in dataset]
        instances_with_codebase = [inst for inst in instances_with_codebase if inst is not None]

        results = [process_instance(inst) for inst in instances_with_codebase]
        
        # Flatten the list of lists
        ds = [item for sublist in results for item in sublist]
        tmp_file = out_file + ".tmp"
        if ds:
            table = pa.Table.from_pylist(ds, schema=PAIRS_SCHEMA)
            pq.write_table(table, tmp_file, compression="zstd")
        else:
            table = pa.Table.from_arrays(
                [pa.array([], type=f.type) for f in PAIRS_SCHEMA],
                schema=PAIRS_SCHEMA,
            )
            pq.write_table(table, tmp_file, compression="zstd")
        os.replace(tmp_file, out_file)
        return {"file": in_file, "status": "success", "pairs": len(ds), "error": None}
    except Exception as e:
        err = f"Error processing {in_file}: {e}"
        print(err)
        tmp_file = out_file + ".tmp"
        if os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except OSError:
                pass
        return {"file": in_file, "status": "error", "pairs": 0, "error": err}
    finally:
        gc.collect()


def ensure_tiers_loaded(tiers_file, data_path):
    if os.path.exists(tiers_file):
        with open(tiers_file, "r", encoding="utf-8") as f:
            return json.load(f)
    print(f"⚠️  Tiers file '{tiers_file}' not found. Generating now from '{data_path}'...")
    if group_repositories:
        return group_repositories(data_path, tiers_file)
    else:
        raise FileNotFoundError(f"Tiers file {tiers_file} not found and group_repositories could not be imported.")


def run_tier(tier_name, tier_info, tasks_list, args):
    tier_desc = tier_info.get("desc", "")
    default_workers = tier_info.get("workers", 1)
    num_processes = args.num_workers if args.num_workers > 0 else default_workers

    total_in_tier = len(tasks_list)
    pending_tasks = []
    already_done = 0

    for item in tasks_list:
        rel_task = item.get("task_file", "")
        in_file = os.path.abspath(os.path.join(os.path.dirname(args.tiers_file) if os.path.dirname(args.tiers_file) else ".", rel_task))
        if not os.path.exists(in_file):
            in_file = os.path.abspath(os.path.join(args.data_path, os.path.basename(rel_task)))

        base = os.path.basename(in_file)
        out_name = base.replace("-task-instances.parquet", "-pairs.parquet") if "-task-instances.parquet" in base else base.replace(".parquet", "-pairs.parquet")
        out_file = os.path.join(args.output_dir, out_name)

        if not args.overwrite and os.path.exists(out_file) and os.path.getsize(out_file) > 0:
            already_done += 1
            continue
        pending_tasks.append((in_file, out_file))

    if args.limit and args.limit > 0:
        pending_tasks = pending_tasks[:args.limit]

    print("\n" + "=" * 70)
    print(f"🚀 KHỞI ĐỘNG XỬ LÝ TIER: {tier_name.upper()}")
    print("=" * 70)
    print(f" • Quy mô Tier        : {tier_desc}")
    print(f" • Số lượng Workers   : {num_processes} workers (chống spike RAM)")
    print(f" • Tổng repos Tier    : {total_in_tier}")
    print(f" • Đã hoàn thành trước: {already_done}")
    print(f" • Cần xử lý lượt này : {len(pending_tasks)}")
    print("=" * 70)

    if not pending_tasks:
        print(f"✨ Tất cả {total_in_tier} repos thuộc Tier {tier_name.upper()} đã hoàn thành từ trước!")
        print(f"🛑 Hoàn tất Tier {tier_name.upper()} -> Đóng tiến trình.\n")
        return {
            "tier": tier_name,
            "total": total_in_tier,
            "already_done": already_done,
            "processed": 0,
            "errors": 0,
            "pairs": 0,
            "elapsed": 0
        }

    t0 = time.time()
    success_count = 0
    error_count = 0
    total_pairs = 0
    errors_list = []

    desc = f"Tier {tier_name.upper()} ({num_processes}w)"
    if num_processes > 1 and len(pending_tasks) > 1:
        with multiprocessing.Pool(processes=num_processes, maxtasksperchild=1) as pool:
            for res in tqdm(pool.imap_unordered(process_file, pending_tasks), total=len(pending_tasks), desc=desc):
                if res["status"] == "success":
                    success_count += 1
                    total_pairs += res["pairs"]
                elif res["status"] == "error":
                    error_count += 1
                    errors_list.append(res)
    else:
        for task in tqdm(pending_tasks, desc=desc):
            res = process_file(task)
            if res["status"] == "success":
                success_count += 1
                total_pairs += res["pairs"]
            elif res["status"] == "error":
                error_count += 1
                errors_list.append(res)

    elapsed = time.time() - t0
    avg_speed = elapsed / len(pending_tasks) if pending_tasks else 0

    print("\n" + "=" * 70)
    print(f"📊 BÁO CÁO HOÀN THÀNH TIER: {tier_name.upper()}")
    print("=" * 70)
    print(f" • Trạng thái         : HOÀN TẤT VÀ TẮT TIẾN TRÌNH")
    print(f" • Tổng repos Tier    : {total_in_tier}")
    print(f" • Đã có từ trước     : {already_done}")
    print(f" • Đã xử lý thành công: {success_count} repos")
    print(f" • Lỗi thất bại       : {error_count} repos")
    print(f" • Tổng contrastive pairs: {total_pairs:,} pairs")
    print(f" • Thời gian thực thi : {format_duration(elapsed)} (TB: {avg_speed:.2f}s/repo)")
    print(f" • Thư mục kết quả    : {args.output_dir}")
    if errors_list:
        print(" • Danh sách lỗi:")
        for err in errors_list[:5]:
            print(f"    - {os.path.basename(err['file'])}: {err['error']}")
    print("=" * 70 + "\n")

    return {
        "tier": tier_name,
        "total": total_in_tier,
        "already_done": already_done,
        "processed": success_count,
        "errors": error_count,
        "pairs": total_pairs,
        "elapsed": elapsed
    }


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    # Clean up orphaned worktree directories older than 1 hour from previous aborted runs
    try:
        from helpers.get_repo_structure import cleanup_orphaned_worktrees
        cleaned = cleanup_orphaned_worktrees(PLAYGROUND_DIR, max_age_hours=1.0)
        if cleaned > 0:
            print(f"🧹 Cleaned up {cleaned} orphaned worker worktrees in playground.")
    except Exception:
        pass

    # Single-file mode fallback
    if not os.path.isdir(args.data_path):
        out_file = args.save_file_name
        if os.path.dirname(out_file):
            os.makedirs(os.path.dirname(out_file), exist_ok=True)
        res = process_file((args.data_path, out_file))
        print("Completed single file:", res)
        return

    # Load pre-grouped tiers
    tiers_data = ensure_tiers_loaded(args.tiers_file, args.data_path)
    tier_configs = tiers_data["metadata"]["tier_configs"]
    tiers = tiers_data["tiers"]

    target_tier = args.tier.lower()
    if target_tier == "all":
        order = ["small", "medium", "large", "heavy"]
    elif "," in target_tier:
        order = [t.strip() for t in target_tier.split(",") if t.strip()]
        for t in order:
            if t not in tiers:
                print(f"❌ Error: Tier '{t}' not found. Available tiers: {list(tiers.keys())}")
                sys.exit(1)
    else:
        if target_tier not in tiers:
            print(f"❌ Error: Tier '{target_tier}' not found. Available tiers: {list(tiers.keys())}")
            sys.exit(1)
        order = [target_tier]

    print("\n" + "#" * 70)
    print(f"# PIPELINE STEP 5 - CHẠY THEO TIER: {', '.join(t.upper() for t in order)}")
    print("#" * 70)

    summary_reports = []
    for tier_name in order:
        tier_info = tier_configs.get(tier_name, {})
        tasks_list = tiers.get(tier_name, [])
        stats = run_tier(tier_name, tier_info, tasks_list, args)
        summary_reports.append(stats)

    if len(order) > 1:
        print("\n" + "#" * 70)
        print("# TỔNG KẾT TOÀN BỘ CÁC TIER ĐÃ THỰC HIỆN")
        print("#" * 70)
        for s in summary_reports:
            print(f" Tier {s['tier'].upper():<7}: Đã xử lý {s['processed']:>5} repos | {s['errors']} lỗi | {format_duration(s['elapsed'])}")
        print("#" * 70 + "\n")

    print("🏁 Toàn bộ tác vụ đã kết thúc thành công. Đóng chương trình.")
    sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 5: Extract contrastive code pairs grouped by tiers with adaptive concurrency")
    parser.add_argument('--tier', type=str, default="small",
                        help="Tier to execute: small, medium, large, heavy, comma-separated (e.g. 'small,medium'), or 'all' (default: small)")
    parser.add_argument('--tiers_file', type=str, default="data/repo_tiers.json",
                        help="Path to pre-grouped tiers JSON file (default: data/repo_tiers.json)")
    parser.add_argument('--data_path', type=str, default="data/tasks",
                        help="Path to tasks parquet file or directory")
    parser.add_argument('--output_dir', type=str, default="data/step5_output_parquet",
                        help="Output directory for processed parquet files")
    parser.add_argument('--save_file_name', type=str, default="repo_contrastive_premined.parquet",
                        help="Output parquet file when data_path is a single file")
    parser.add_argument('--num_workers', type=int, default=0,
                        help="Override number of workers (0 = use optimal per-tier default: small=6, medium=4, large=1, heavy=1)")
    parser.add_argument('--limit', type=int, default=-1,
                        help="Limit number of files to process per tier (-1 for all)")
    parser.add_argument('--overwrite', action="store_true", default=False,
                        help="Overwrite existing output files")

    args = parser.parse_args()
    main(args)
