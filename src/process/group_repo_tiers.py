import os
import glob
import json
import time
import argparse
import pyarrow.parquet as pq


TIER_CONFIGS = [
    {
        "name": "small",
        "desc": "<= 5 instances",
        "min": 0,
        "max": 5,
        "workers": 6
    },
    {
        "name": "medium",
        "desc": "6 - 30 instances",
        "min": 6,
        "max": 30,
        "workers": 10
    },
    {
        "name": "large",
        "desc": "31 - 100 instances",
        "min": 31,
        "max": 100,
        "workers": 1
    },
    {
        "name": "heavy",
        "desc": "> 100 instances",
        "min": 101,
        "max": 9999999,
        "workers": 1
    },
]


def group_repositories(data_path="data/tasks", output_json="data/repo_tiers.json"):
    t0 = time.time()
    files = [
        f for f in sorted(glob.glob(os.path.join(data_path, "*.parquet")))
        if not f.endswith(".tests.parquet")
    ]
    if not files:
        raise FileNotFoundError(f"No parquet files found in {data_path}")

    groups = {t["name"]: [] for t in TIER_CONFIGS}
    tier_stats = {
        t["name"]: {
            "name": t["name"],
            "desc": t["desc"],
            "workers": t["workers"],
            "min_limit": t["min"],
            "max_limit": t["max"],
            "repo_count": 0,
            "task_count": 0,
            "min_tasks": 999999,
            "max_tasks": 0,
        }
        for t in TIER_CONFIGS
    }

    for file_path in files:
        base_name = os.path.basename(file_path)
        if "-task-instances.parquet" in base_name:
            repo_name = base_name.replace("-task-instances.parquet", "")
        else:
            repo_name = base_name.replace(".parquet", "")

        try:
            num_tasks = pq.read_metadata(file_path).num_rows
        except Exception:
            num_tasks = 0

        for t in TIER_CONFIGS:
            if t["min"] <= num_tasks <= t["max"]:
                tier_name = t["name"]
                groups[tier_name].append({
                    "repo": repo_name,
                    "task_file": os.path.relpath(file_path, os.path.dirname(output_json) if os.path.dirname(output_json) else ".").replace("\\", "/"),
                    "num_tasks": num_tasks,
                })
                s = tier_stats[tier_name]
                s["repo_count"] += 1
                s["task_count"] += num_tasks
                s["min_tasks"] = min(s["min_tasks"], num_tasks)
                s["max_tasks"] = max(s["max_tasks"], num_tasks)
                break

    for s in tier_stats.values():
        if s["repo_count"] == 0:
            s["min_tasks"] = 0
        s["avg_tasks"] = round(s["task_count"] / s["repo_count"], 1) if s["repo_count"] > 0 else 0

    result = {
        "metadata": {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_repos": len(files),
            "total_tasks": sum(s["task_count"] for s in tier_stats.values()),
            "tier_configs": tier_stats,
        },
        "tiers": groups,
    }

    os.makedirs(os.path.dirname(output_json) if os.path.dirname(output_json) else ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    print("=" * 70)
    print(f" GROUP REPOSITORIES COMPLETED in {elapsed:.2f}s -> {output_json}")
    print("=" * 70)
    for t in TIER_CONFIGS:
        s = tier_stats[t["name"]]
        print(f" Tier {t['name'].upper():<7} ({s['desc']:<17}): {s['repo_count']:>5} repos | {s['task_count']:>7} tasks | {s['workers']} workers")
    print(f" TOTAL: {result['metadata']['total_repos']} repos, {result['metadata']['total_tasks']} tasks")
    print("=" * 70)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Group repository tasks into tiers based on task counts")
    parser.add_argument("--data_path", type=str, default="data/tasks", help="Directory containing task parquet files")
    parser.add_argument("--output_json", type=str, default="data/repo_tiers.json", help="Path to save grouped tiers JSON")
    args = parser.parse_args()

    group_repositories(args.data_path, args.output_json)
