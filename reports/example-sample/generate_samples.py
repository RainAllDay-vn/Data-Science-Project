import os
import json
import subprocess
import time
import pyarrow.parquet as pq

GDRIVE_BIN = r"C:\Users\thanh\.gemini\antigravity\plugin_data\gdrive\bin\gdrive-1015343799.exe"
TASKS_DIR = r"D:\Funfkfdkafda\DataS\Code\DSP\Data-Science-Project\data\tasks"
OUT_BASE_DIR = r"D:\Funfkfdkafda\DataS\Code\DSP\Data-Science-Project\reports\example-sample"

REPOS = [
    "universal-startfile",
    "broadcaster",
    "pytest-httpserver",
    "sphinx-prompt",
    "python-readchar",
    "defusedcsv",
    "asciitree",
    "base58",
    "nodejs-wheel",
    "easydict"
]

def download_file(file_id, out_path):
    cmd = [GDRIVE_BIN, "readonly", "download", file_id, "--out", out_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Download failed for {file_id}: {res.stderr}")
    return out_path

def parquet_to_json(parquet_path, json_path):
    tbl = pq.read_table(parquet_path)
    records = tbl.to_pylist()
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    return len(records)

def main():
    os.makedirs(OUT_BASE_DIR, exist_ok=True)

    with open(r"D:\Funfkfdkafda\DataS\Code\DSP\Data-Science-Project\data\step5_gdrive_manifest.json") as f:
        m5 = json.load(f)
    with open(r"D:\Funfkfdkafda\DataS\Code\DSP\Data-Science-Project\data\step6_gdrive_manifest.json") as f:
        m6 = json.load(f)
    with open(r"D:\Funfkfdkafda\DataS\Code\DSP\Data-Science-Project\data\step7_gdrive_manifest.json") as f:
        m7 = json.load(f)

    master_summary = []
    tmp_dir = os.path.join(OUT_BASE_DIR, "_tmp_download")
    os.makedirs(tmp_dir, exist_ok=True)

    t0 = time.time()
    for idx, repo in enumerate(REPOS, 1):
        print(f"\n[{idx}/10] Processing {repo}...")
        repo_dir = os.path.join(OUT_BASE_DIR, repo)
        os.makedirs(repo_dir, exist_ok=True)

        # 1. Step 5 Input: Task Instances
        task_parquet = os.path.join(TASKS_DIR, f"{repo}-task-instances.parquet")
        s5_in_json = os.path.join(repo_dir, "step5_input_task_instances.json")
        cnt_s5_in = parquet_to_json(task_parquet, s5_in_json)
        print(f"  • Step 5 Input  (Tasks)   : {cnt_s5_in} tasks -> step5_input_task_instances.json")

        # 2. Step 5 Output (Pairs)
        s5_id = m5["repos"][repo]["drive_file_id"]
        tmp_s5 = os.path.join(tmp_dir, f"{repo}-pairs.parquet")
        download_file(s5_id, tmp_s5)
        s5_out_json = os.path.join(repo_dir, "step5_output_candidate_pairs.json")
        cnt_s5_out = parquet_to_json(tmp_s5, s5_out_json)
        os.remove(tmp_s5)
        print(f"  • Step 5 Output (Pairs)   : {cnt_s5_out} pairs -> step5_output_candidate_pairs.json")

        # 3. Step 6 Output (Mined)
        s6_id = m6["repos"][repo]["drive_file_id"]
        tmp_s6 = os.path.join(tmp_dir, f"{repo}-mined.parquet")
        download_file(s6_id, tmp_s6)
        s6_out_json = os.path.join(repo_dir, "step6_output_mined_triples.json")
        cnt_s6_out = parquet_to_json(tmp_s6, s6_out_json)
        os.remove(tmp_s6)
        print(f"  • Step 6 Output (Mined)   : {cnt_s6_out} instances -> step6_output_mined_triples.json")

        # 4. Step 7 Output (Filtered)
        s7_id = m7["repos"][repo]["drive_file_id"]
        tmp_s7 = os.path.join(tmp_dir, f"{repo}-filtered.parquet")
        download_file(s7_id, tmp_s7)
        s7_out_json = os.path.join(repo_dir, "step7_output_filtered_dataset.json")
        cnt_s7_out = parquet_to_json(tmp_s7, s7_out_json)
        os.remove(tmp_s7)
        print(f"  • Step 7 Output (Filtered): {cnt_s7_out} instances -> step7_output_filtered_dataset.json")

        # Repo-specific summary
        repo_summary = {
            "repository": repo,
            "pipeline_funnel": {
                "step5_input_tasks": cnt_s5_in,
                "step5_output_candidate_pairs": cnt_s5_out,
                "step6_output_mined_triples": cnt_s6_out,
                "step7_output_filtered_instances": cnt_s7_out,
                "retention_rate_step6_to_step7": f"{(cnt_s7_out / cnt_s6_out * 100):.1f}%" if cnt_s6_out > 0 else "0%"
            },
            "drive_file_ids": {
                "step5_output_pairs_file_id": s5_id,
                "step6_output_mined_file_id": s6_id,
                "step7_output_filtered_file_id": s7_id
            },
            "generated_json_files": [
                "step5_input_task_instances.json",
                "step5_output_candidate_pairs.json",
                "step6_output_mined_triples.json",
                "step7_output_filtered_dataset.json"
            ]
        }
        with open(os.path.join(repo_dir, "repo_summary.json"), "w", encoding="utf-8") as f:
            json.dump(repo_summary, f, indent=2)

        master_summary.append(repo_summary)

    if os.path.exists(tmp_dir):
        os.rmdir(tmp_dir)

    # Master summary
    with open(os.path.join(OUT_BASE_DIR, "10_repos_funnel_summary.json"), "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2)

    print(f"\n✨ All 10 repositories successfully processed in {time.time() - t0:.1f}s!")

if __name__ == "__main__":
    main()
