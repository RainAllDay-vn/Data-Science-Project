"""
Step 5: Code Search Candidate & AST Extraction.
Extracts Python codebase structure at the base commit using Git worktrees,
identifies modified functions from pull request diff patches, and builds
contrastive (query, positive_function, negative_functions) candidate pairs.

Optimized for high-throughput and stability:
- Persistent worktree context (RepoWorktreeContext) for fast in-place delta checkouts.
- AST file size limits (1MB) to protect against generated or minified code.
- Chunked streaming Parquet writing (PAIRS_SCHEMA) with 64-bit offsets to prevent Arrow 2GB realloc OOM.
- Empty-schema Parquet generation for 0-task repos to guarantee downstream pipeline contract.
- Tier-based multiprocessing with isolated worker recycling (maxtasksperchild=1).
- Decoupled optional Google Drive synchronization to stream data and preserve local disk space.
"""

import argparse
import gc
import json
import multiprocessing
import os
import sys
import time
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from helpers.get_repo_structure import (
        RepoWorktreeContext,
        cleanup_orphaned_worktrees,
        get_project_structure_from_scratch,
    )
    from helpers.get_patch_info import find_py_or_non_dict_with_path, parse_patch_full
except ImportError:
    from get_repo_structure.get_repo_structure import (
        RepoWorktreeContext,
        cleanup_orphaned_worktrees,
        get_project_structure_from_scratch,
    )
    from get_repo_structure.get_patch_info import find_py_or_non_dict_with_path, parse_patch_full

try:
    from group_repo_tiers import group_repositories, TIER_CONFIGS
except ImportError:
    TIER_CONFIGS = [
        {"name": "small",  "desc": "<= 5 instances",    "workers": 6,  "min": 0,   "max": 5},
        {"name": "medium", "desc": "6 - 30 instances",   "workers": 12, "min": 6,   "max": 30},
        {"name": "large",  "desc": "31 - 100 instances", "workers": 12, "min": 31,  "max": 100},
        {"name": "heavy",  "desc": "> 100 instances",   "workers": 5,  "min": 101, "max": 9999999},
    ]
    group_repositories = None

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PLAYGROUND_DIR = os.path.join(PROJECT_ROOT, "data", "playground")
DEFAULT_MANIFEST_FILE = os.path.join(PROJECT_ROOT, "data", "step5_gdrive_manifest.json")
DEFAULT_GDRIVE_FOLDER_ID = "1BFyQMbosVbkQl1kCPdPzr5Za4hMG-t61"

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


def format_duration(seconds: float) -> str:
    hours, rem = divmod(int(seconds), 3600)
    minutes, sec = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {sec}s"
    elif minutes > 0:
        return f"{minutes}m {sec}s"
    return f"{sec}s"


def load_uploaded_manifest(manifest_path: str = DEFAULT_MANIFEST_FILE) -> set:
    """Load list of completed & archived file names from Google Drive manifest."""
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            uploaded = set()
            for repo, info in data.get("repos", {}).items():
                if isinstance(info, dict) and "file_name" in info:
                    uploaded.add(info["file_name"])
            return uploaded
        except Exception as e:
            print(f"⚠️ Warning loading cloud manifest {manifest_path}: {e}")
    return set()


def extract_pairs_from_instance(instance: dict, structure_data: dict) -> list[dict]:
    """Extract positive and negative functions for a single instance."""
    query = instance.get("problem_statement", "")
    inst_id = instance.get("instance_id", "")
    repo = instance.get("repo", "")
    base_commit = instance.get("base_commit", "")
    patch = instance.get("patch", "")

    if not structure_data or not query:
        return []

    try:
        is_pytest = inst_id.startswith("pytest-dev__")
        codebase_funcs = find_py_or_non_dict_with_path(structure_data.get("structure", {}), cond=is_pytest)
        patch_info = parse_patch_full(patch, structure_data)
    except Exception as e:
        print(f"⚠️ Error parsing patch for {inst_id}: {e}")
        return []

    changed_funcs = set()
    for fle, hunks in patch_info.items():
        for hunk in hunks:
            if hunk.get("function_changed") and not hunk.get("newly_added"):
                cls = hunk.get("class_changed")
                fn = hunk.get("function_changed")
                if cls:
                    changed_funcs.add(f"{fle}/{cls}/{fn}")
                else:
                    changed_funcs.add(f"{fle}/{fn}")

    neg_ids, neg_content = [], []
    pos_ids, pos_content = [], []
    for func, content in codebase_funcs.items():
        if func not in changed_funcs:
            neg_ids.append(func)
            neg_content.append(content)
        else:
            pos_ids.append(func)
            pos_content.append(content)

    pairs = []
    for i in range(len(pos_ids)):
        pairs.append({
            "query": query,
            "positive_id": pos_ids[i],
            "positive_code": pos_content[i],
            "negative_ids": neg_ids,
            "negative_codes": neg_content,
            "repo": repo,
            "base_commit": base_commit,
            "instance_id": inst_id,
        })
    return pairs


def process_file(args_tuple: tuple) -> dict:
    """Worker task processing a single repository task parquet file."""
    in_file, out_file = args_tuple

    if os.path.exists(out_file) and os.path.getsize(out_file) > 0:
        return {"file": in_file, "out_file": out_file, "status": "skipped", "pairs": 0, "error": None}

    try:
        dataset = pq.read_table(in_file).to_pylist()
    except Exception as e:
        err = f"Error reading {in_file}: {e}"
        return {"file": in_file, "out_file": None, "status": "error", "pairs": 0, "error": err}

    if not dataset:
        # Emit empty parquet file with schema to fulfill contract
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
        pq.write_table(pa.Table.from_batches([], schema=PAIRS_SCHEMA), out_file, compression="zstd")
        return {"file": in_file, "out_file": out_file, "status": "success", "pairs": 0, "error": None}

    repo_name = dataset[0].get("repo", "")
    all_commits = [inst.get("base_commit") for inst in dataset if inst.get("base_commit")]

    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    writer = pq.ParquetWriter(out_file, schema=PAIRS_SCHEMA, compression="zstd")

    total_pairs = 0
    chunk_buffer = []
    CHUNK_SIZE = 16

    try:
        with RepoWorktreeContext(repo_name, PLAYGROUND_DIR) as ctx:
            ctx.prefetch(all_commits)

            for inst in dataset:
                commit_id = inst.get("base_commit")
                instance_id = inst.get("instance_id")
                if not commit_id:
                    continue

                struct_obj = ctx.get_structure(commit_id, instance_id)
                if not struct_obj:
                    continue

                pairs = extract_pairs_from_instance(inst, struct_obj)
                for p in pairs:
                    chunk_buffer.append(p)
                    total_pairs += 1
                    if len(chunk_buffer) >= CHUNK_SIZE:
                        chunk_table = pa.Table.from_pylist(chunk_buffer, schema=PAIRS_SCHEMA)
                        writer.write_table(chunk_table)
                        chunk_buffer.clear()

            if chunk_buffer:
                chunk_table = pa.Table.from_pylist(chunk_buffer, schema=PAIRS_SCHEMA)
                writer.write_table(chunk_table)
                chunk_buffer.clear()
    except Exception as e:
        err = f"Error processing {repo_name}: {e}"
        try:
            writer.close()
        except Exception:
            pass
        if os.path.exists(out_file):
            try:
                os.remove(out_file)
            except OSError:
                pass
        return {"file": in_file, "out_file": None, "status": "error", "pairs": 0, "error": err}
    finally:
        try:
            writer.close()
        except Exception:
            pass
        gc.collect()

    return {"file": in_file, "out_file": out_file, "status": "success", "pairs": total_pairs, "error": None}


def ensure_tiers_loaded(tiers_file: str, data_path: str) -> dict:
    """Load or generate repository tier classification."""
    if os.path.exists(tiers_file):
        with open(tiers_file, "r", encoding="utf-8") as f:
            return json.load(f)

    if group_repositories is not None:
        print(f"📦 Generating tier classifications from {data_path} -> {tiers_file}...")
        return group_repositories(data_path, tiers_file)

    raise FileNotFoundError(f"Tiers file not found: {tiers_file}")


def run_tier(tier_name: str, tier_info: dict, tasks_list: list, args, uploader=None) -> dict:
    """Execute a single tier with appropriate process concurrency."""
    num_processes = args.num_workers if args.num_workers > 0 else tier_info.get("workers", 4)
    total_in_tier = len(tasks_list)

    if args.limit > 0:
        tasks_list = tasks_list[:args.limit]

    print(f"\n{'=' * 70}")
    print(f"▶ BẮT ĐẦU TIER: {tier_name.upper()} | {tier_info.get('desc', '')}")
    print(f" • Tổng số repo trong tier : {total_in_tier} (chạy: {len(tasks_list)})")
    print(f" • Số tiến trình đồng thời : {num_processes} workers (maxtasksperchild=1)")
    print(f"{'=' * 70}\n")

    uploaded_files = load_uploaded_manifest(args.manifest_path) if getattr(args, "auto_upload", False) else set()

    pending_tasks = []
    already_done = 0
    for task in tasks_list:
        in_file = task.get("file_path", "")
        out_name = os.path.basename(in_file).replace("-task-instances.parquet", "-pairs.parquet")
        out_file = os.path.join(args.output_dir, out_name)

        if not args.overwrite:
            if (os.path.exists(out_file) and os.path.getsize(out_file) > 0) or (out_name in uploaded_files):
                already_done += 1
                continue
        pending_tasks.append((in_file, out_file))

    print(f" • Đã hoàn thành trước đó : {already_done} repos")
    print(f" • Cần xử lý tiếp          : {len(pending_tasks)} repos\n")

    if not pending_tasks:
        print(f"✔ Tier {tier_name.upper()} đã hoàn tất toàn bộ. Bỏ qua.")
        return {"tier": tier_name, "total": total_in_tier, "already_done": already_done, "processed": 0, "errors": 0, "pairs": 0, "elapsed": 0}

    t0 = time.time()
    success_count = 0
    error_count = 0
    total_pairs = 0
    errors_list = []

    desc = f"Tier {tier_name.upper()} ({num_processes}w)"
    if num_processes >= 1 and len(pending_tasks) > 1:
        with multiprocessing.Pool(processes=num_processes, maxtasksperchild=1) as pool:
            for res in tqdm(pool.imap_unordered(process_file, pending_tasks), total=len(pending_tasks), desc=desc):
                if res["status"] == "success":
                    success_count += 1
                    total_pairs += res["pairs"]
                    if uploader and res.get("out_file"):
                        uploader.enqueue(res["out_file"], task_count=res["pairs"])
                elif res["status"] == "error":
                    error_count += 1
                    errors_list.append(res)
    else:
        for item in tqdm(pending_tasks, desc=desc):
            res = process_file(item)
            if res["status"] == "success":
                success_count += 1
                total_pairs += res["pairs"]
                if uploader and res.get("out_file"):
                    uploader.enqueue(res["out_file"], task_count=res["pairs"])
            elif res["status"] == "error":
                error_count += 1
                errors_list.append(res)

    if uploader:
        print(f"\n⏳ Đang đợi tiến trình đồng bộ Google Drive hoàn tất cho Tier {tier_name.upper()}...")
        uploader.wait_done()

    elapsed = time.time() - t0
    avg_speed = elapsed / len(pending_tasks) if pending_tasks else 0

    print(f"\n{'=' * 70}")
    print(f"📊 BÁO CÁO HOÀN THÀNH TIER: {tier_name.upper()}")
    print(f" • Xử lý thành công   : {success_count} repos ({total_pairs:,} pairs)")
    print(f" • Lỗi                : {error_count} repos")
    print(f" • Thời gian thực thi : {format_duration(elapsed)} (TB: {avg_speed:.2f}s/repo)")
    print(f"{'=' * 70}\n")

    return {
        "tier": tier_name,
        "total": total_in_tier,
        "already_done": already_done,
        "processed": success_count,
        "errors": error_count,
        "pairs": total_pairs,
        "elapsed": elapsed,
    }


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

<<<<<<< HEAD
    # Clean up orphaned worktree directories older than 1 hour from previous aborted runs
    try:
        from helpers.get_repo_structure import cleanup_orphaned_worktrees
        cleaned = cleanup_orphaned_worktrees(PLAYGROUND_DIR, max_age_hours=1.0)
        if cleaned > 0:
            print(f"🧹 Cleaned up {cleaned} orphaned worker worktrees in playground.")
    except Exception:
        pass
=======
    # Clean orphaned worktrees older than 1 hour
    cleaned = cleanup_orphaned_worktrees(PLAYGROUND_DIR, max_age_hours=1.0)
    if cleaned > 0:
        print(f"🧹 Cleaned up {cleaned} orphaned worker worktrees in playground.")
>>>>>>> 138bb7fac52943f01753feb2087f8b90f375130c

    # Clean orphaned worktrees older than 1 hour
    cleaned = cleanup_orphaned_worktrees(PLAYGROUND_DIR, max_age_hours=1.0)
    if cleaned > 0:
        print(f"🧹 Cleaned up {cleaned} orphaned worker worktrees in playground.")

    # Single-file mode fallback
    if not os.path.isdir(args.data_path):
        out_file = args.save_file_name
        if os.path.dirname(out_file):
            os.makedirs(os.path.dirname(out_file), exist_ok=True)
        res = process_file((args.data_path, out_file))
        print("Completed single file:", res)
        return

    tiers_data = ensure_tiers_loaded(args.tiers_file, args.data_path)
    tier_configs = tiers_data["metadata"]["tier_configs"]
    tiers = tiers_data["tiers"]

    target_tier = args.tier.lower()
    if target_tier == "all":
        order = ["small", "medium", "large", "heavy"]
    elif "," in target_tier:
        order = [t.strip() for t in target_tier.split(",") if t.strip()]
    else:
        order = [target_tier]

    print("\n" + "#" * 70)
    print(f"# PIPELINE STEP 5 - CHẠY THEO TIER: {', '.join(t.upper() for t in order)}")
    print("#" * 70)

    uploader = None
    if getattr(args, "auto_upload", False):
        try:
            from helpers.cloud_sync import AsyncDriveUploader
            uploader = AsyncDriveUploader(
                folder_id=args.gdrive_folder_id,
                manifest_path=args.manifest_path,
                delete_local=True
            )
            print("☁️  Tự động tải lên Google Drive & giải phóng đĩa cứng: BẬT")
        except Exception as e:
            print(f"⚠️ Warning: Could not initialize Google Drive uploader ({e}). Running purely locally.")

    summary_reports = []
    for tier_name in order:
        tier_info = tier_configs.get(tier_name, {})
        tasks_list = tiers.get(tier_name, [])
        stats = run_tier(tier_name, tier_info, tasks_list, args, uploader=uploader)
        summary_reports.append(stats)

    if uploader:
        uploader.close()

    if len(order) > 1:
        print("\n" + "#" * 70)
        print("# TỔNG KẾT TOÀN BỘ CÁC TIER ĐÃ THỰC HIỆN")
        print("#" * 70)
        for s in summary_reports:
            print(f" Tier {s['tier'].upper():<7}: Đã xử lý {s['processed']:>5} repos | {s['errors']} lỗi | {format_duration(s['elapsed'])}")
        print("#" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 5: Extract contrastive code pairs with Git worktree delta checkouts")
    parser.add_argument("--tier", type=str, default="small",
                        help="Tier to execute: small, medium, large, heavy, comma-separated, or 'all'")
    parser.add_argument("--tiers_file", type=str, default="data/repo_tiers.json",
                        help="Path to pre-grouped tiers JSON file")
    parser.add_argument("--data_path", type=str, default="data/tasks",
                        help="Path to tasks parquet file or directory")
    parser.add_argument("--output_dir", type=str, default="data/step5_output_parquet",
                        help="Output directory for processed parquet files")
    parser.add_argument("--save_file_name", type=str, default="repo_contrastive_premined.parquet",
                        help="Output parquet file when data_path is a single file")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="Override number of workers (0 = use optimal per-tier default: small=6, medium=12, large=12, heavy=5)")
    parser.add_argument("--limit", type=int, default=-1,
                        help="Limit number of files to process per tier (-1 for all)")
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="Overwrite existing output files")
    parser.add_argument("--auto_upload", action="store_true", default=False,
                        help="Auto-upload completed parquet files to Google Drive and delete local copies")
    parser.add_argument("--gdrive_folder_id", type=str, default=DEFAULT_GDRIVE_FOLDER_ID,
                        help="Google Drive target folder ID")
    parser.add_argument("--manifest_path", type=str, default=DEFAULT_MANIFEST_FILE,
                        help="Path to cloud manifest JSON file")

    args = parser.parse_args()
    main(args)
