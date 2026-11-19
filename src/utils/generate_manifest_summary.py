"""
Generates a consolidated summary and analytics report across
Step 5 (Candidate Extraction), Step 6 (Negative Mining), and Step 7 (Dataset Filtering).
"""

import json
import os
from datetime import datetime, timezone

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def generate_consolidated_summary():
    data_dir = os.path.join(PROJECT_ROOT, "data")
    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    p5 = os.path.join(data_dir, "step5_gdrive_manifest.json")
    p6 = os.path.join(data_dir, "step6_gdrive_manifest.json")
    p7 = os.path.join(data_dir, "step7_gdrive_manifest.json")

    m5 = json.load(open(p5, "r", encoding="utf-8")) if os.path.exists(p5) else {"repos": {}}
    m6 = json.load(open(p6, "r", encoding="utf-8")) if os.path.exists(p6) else {"repos": {}}
    m7 = json.load(open(p7, "r", encoding="utf-8")) if os.path.exists(p7) else {"repos": {}}

    s5_repos = set(m5["repos"].keys())
    s6_repos = set(m6["repos"].keys())
    s7_repos = set(m7["repos"].keys())

    excluded_14 = sorted(list(s5_repos - s6_repos))

    # Step 5 stats
    s5_bytes = sum(r.get("size_bytes", 0) for r in m5["repos"].values())
    s5_tasks = sum(r.get("task_count", 0) for r in m5["repos"].values())
    s5_with_tasks = sum(1 for r in m5["repos"].values() if r.get("task_count", 0) > 0)

    # Step 6 stats
    s6_bytes = sum(r.get("size_bytes", 0) for r in m6["repos"].values())
    s6_instances = sum(r.get("instances_count", 0) for r in m6["repos"].values())
    s6_non_zero = sum(1 for r in m6["repos"].values() if r.get("instances_count", 0) > 0)

    # Step 7 stats
    s7_bytes = sum(r.get("size_bytes", 0) for r in m7["repos"].values())
    s7_instances = sum(r.get("instances_count", 0) for r in m7["repos"].values())
    s7_non_zero = sum(1 for r in m7["repos"].values() if r.get("instances_count", 0) > 0)

    # Per-repo retention
    retentions = []
    for repo, d6 in m6["repos"].items():
        if repo in m7["repos"]:
            c6 = d6.get("instances_count", 0)
            c7 = m7["repos"][repo].get("instances_count", 0)
            if c6 > 0:
                retentions.append(c7 / c6)
    avg_retention = (sum(retentions) / len(retentions)) if retentions else 0.0

    summary = {
        "schema_version": "1.1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": "Data-Science-Project (DSP) - Issue-to-Code Retrieval",
        "overview": "Consolidated Manifest Summary across Step 5 (Candidate Extraction), Step 6 (Negative Mining), and Step 7 (Dataset Filtering)",
        "pipeline_funnel": {
            "step5_raw_pairs": {
                "step_name": "Step 5: Code Search Candidate & AST Extraction",
                "folder_name": m5.get("folder_name"),
                "folder_id": m5.get("folder_id"),
                "folder_url": f"https://drive.google.com/drive/folders/{m5.get('folder_id')}",
                "local_manifest_path": p5,
                "total_repositories": len(m5["repos"]),
                "total_tasks": s5_tasks,
                "repositories_with_tasks": s5_with_tasks,
                "repositories_with_zero_tasks": len(m5["repos"]) - s5_with_tasks,
                "total_size_bytes": s5_bytes,
                "total_size_gb": round(s5_bytes / (1024 ** 3), 3),
                "total_freed_local_bytes": m5.get("total_freed_local_bytes", s5_bytes),
                "first_created_at": m5.get("created_at"),
                "last_updated_at": m5.get("last_updated"),
            },
            "step6_negative_mining": {
                "step_name": "Step 6: CodeBERT Hard Negative Mining",
                "folder_name": m6.get("folder_name"),
                "folder_id": m6.get("folder_id"),
                "folder_url": f"https://drive.google.com/drive/folders/{m6.get('folder_id')}",
                "local_manifest_path": p6,
                "total_completed_repositories": len(m6["repos"]),
                "repositories_with_instances": s6_non_zero,
                "repositories_with_zero_instances": len(m6["repos"]) - s6_non_zero,
                "total_instances_mined": s6_instances,
                "total_size_bytes": s6_bytes,
                "total_size_gb": round(s6_bytes / (1024 ** 3), 3),
                "first_created_at": m6.get("created_at"),
                "last_updated_at": m6.get("last_updated"),
            },
            "step7_filtered_dataset": {
                "step_name": "Step 7: Dataset Filtering & Quality Guard",
                "folder_name": m7.get("folder_name"),
                "folder_id": m7.get("folder_id"),
                "folder_url": f"https://drive.google.com/drive/folders/{m7.get('folder_id')}",
                "local_manifest_path": p7,
                "total_completed_repositories": len(m7["repos"]),
                "repositories_with_instances": s7_non_zero,
                "repositories_with_zero_instances": len(m7["repos"]) - s7_non_zero,
                "total_instances_filtered": s7_instances,
                "total_size_bytes": s7_bytes,
                "total_size_gb": round(s7_bytes / (1024 ** 3), 3),
                "first_created_at": m7.get("created_at"),
                "last_updated_at": m7.get("last_updated"),
                "retention_metrics": {
                    "overall_instance_retention_percent": round((s7_instances / s6_instances) * 100, 2) if s6_instances else 0.0,
                    "average_repo_retention_percent": round(avg_retention * 100, 2),
                    "reduction_ratio": f"{s6_instances:,} -> {s7_instances:,}",
                },
            },
        },
        "repository_alignment": {
            "step5_repo_count": len(s5_repos),
            "step6_repo_count": len(s6_repos),
            "step7_repo_count": len(s7_repos),
            "perfect_match_step6_step7": (s6_repos == s7_repos),
            "excluded_from_step6_step7_count": len(excluded_14),
            "excluded_repositories": excluded_14,
        },
    }

    out_path_data = os.path.join(data_dir, "manifest_summary_steps_5_6_7.json")
    out_path_reports = os.path.join(reports_dir, "manifest_summary_steps_5_6_7.json")

    with open(out_path_data, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(out_path_reports, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Generated successfully: {out_path_data}")


if __name__ == "__main__":
    generate_consolidated_summary()
