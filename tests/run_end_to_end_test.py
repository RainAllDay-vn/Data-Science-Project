"""
Real end-to-end integration test running Step 5 -> Step 6 -> Step 7
on a small real repository task instance.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import pyarrow.parquet as pq

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PYTHON_EXE = sys.executable

def main():
    print("=" * 70)
    print("🧪 RUNNING END-TO-END PIPELINE INTEGRATION TEST")
    print("=" * 70)

    # Use a small real task file
    sample_repo_name = "asciitree"
    sample_task_file = os.path.join(PROJECT_ROOT, "data", "tasks", f"{sample_repo_name}-task-instances.parquet")
    if not os.path.exists(sample_task_file):
        # Fallback to another small repo
        import glob
        all_tasks = sorted(glob.glob(os.path.join(PROJECT_ROOT, "data", "tasks", "*-task-instances.parquet")), key=os.path.getsize)
        if not all_tasks:
            raise FileNotFoundError("No task files found in data/tasks!")
        sample_task_file = all_tasks[0]
        sample_repo_name = os.path.basename(sample_task_file).replace("-task-instances.parquet", "")

    print(f" • Selected test repository : {sample_repo_name}")
    print(f" • Source task file         : {sample_task_file} ({os.path.getsize(sample_task_file)} bytes)")

    test_dir = tempfile.mkdtemp(prefix="dsp_pipeline_test_")
    print(f" • Isolated test directory  : {test_dir}")

    step5_out_dir = os.path.join(test_dir, "step5_output")
    step6_out_dir = os.path.join(test_dir, "step6_output")
    step7_out_dir = os.path.join(test_dir, "step7_output")

    try:
        # ---------------------------------------------------------
        # Step 5: Candidate Extraction
        # ---------------------------------------------------------
        print("\n--- [Step 5/7] Running Step 5 Candidate Extraction ---")
        step5_script = os.path.join(PROJECT_ROOT, "src", "process", "step5_get_train_by_repo.py")
        step5_cmd = [
            PYTHON_EXE, step5_script,
            "--data_path", sample_task_file,
            "--save_file_name", os.path.join(step5_out_dir, f"{sample_repo_name}-pairs.parquet"),
            "--overwrite"
        ]
        res5 = subprocess.run(step5_cmd, capture_output=True, text=True)
        print("STDOUT:", res5.stdout)
        if res5.stderr:
            print("STDERR:", res5.stderr)
        assert res5.returncode == 0, f"Step 5 failed with return code {res5.returncode}"

        pairs_file = os.path.join(step5_out_dir, f"{sample_repo_name}-pairs.parquet")
        assert os.path.exists(pairs_file), f"Step 5 pairs file was not created: {pairs_file}"
        tbl5 = pq.read_table(pairs_file)
        print(f"✔ Step 5 output verified: {tbl5.num_rows} pairs created ({os.path.getsize(pairs_file)} bytes)")
        print(f"  Columns: {tbl5.column_names}")

        # ---------------------------------------------------------
        # Step 6: GPU Negative Mining
        # ---------------------------------------------------------
        print("\n--- [Step 6/7] Running Step 6 Negative Mining ---")
        step6_script = os.path.join(PROJECT_ROOT, "src", "process", "step6_repo_negative_mining.py")
        mined_file = os.path.join(step6_out_dir, f"{sample_repo_name}-mined.parquet")
        step6_cmd = [
            PYTHON_EXE, step6_script,
            "--data_path", pairs_file,
            "--save_file_name", mined_file,
            "--top_k_negatives", "10",
            "--batch_size", "8",
            "--overwrite"
        ]
        res6 = subprocess.run(step6_cmd, capture_output=True, text=True)
        print("STDOUT:", res6.stdout)
        if res6.stderr:
            print("STDERR:", res6.stderr)
        assert res6.returncode == 0, f"Step 6 failed with return code {res6.returncode}"

        assert os.path.exists(mined_file), f"Step 6 mined file was not created: {mined_file}"
        tbl6 = pq.read_table(mined_file)
        print(f"✔ Step 6 output verified: {tbl6.num_rows} instances mined ({os.path.getsize(mined_file)} bytes)")
        print(f"  Columns: {tbl6.column_names}")
        if tbl6.num_rows > 0:
            sample_row = tbl6.to_pylist()[0]
            print(f"  Positive score: {sample_row.get('positive_code_score')}, rank: {sample_row.get('positive_code_rank')}")
            print(f"  Negative count: {len(sample_row.get('negative_ids', []))}")

        # ---------------------------------------------------------
        # Step 7: Dataset Quality Filter
        # ---------------------------------------------------------
        print("\n--- [Step 7/7] Running Step 7 Dataset Quality Filter ---")
        step7_script = os.path.join(PROJECT_ROOT, "src", "process", "step7_filter_dataset.py")
        filtered_file = os.path.join(step7_out_dir, f"{sample_repo_name}-filtered.parquet")
        step7_cmd = [
            PYTHON_EXE, step7_script,
            "--data_path", mined_file,
            "--output_path", filtered_file,
            "--min_rank", "1",
            "--max_rank", "25",
            "--min_negatives", "0",
            "--overwrite"
        ]
        res7 = subprocess.run(step7_cmd, capture_output=True, text=True)
        print("STDOUT:", res7.stdout)
        if res7.stderr:
            print("STDERR:", res7.stderr)
        assert res7.returncode == 0, f"Step 7 failed with return code {res7.returncode}"

        assert os.path.exists(filtered_file), f"Step 7 filtered file was not created: {filtered_file}"
        tbl7 = pq.read_table(filtered_file)
        print(f"✔ Step 7 output verified: {tbl7.num_rows} instances retained ({os.path.getsize(filtered_file)} bytes)")
        print(f"  Columns: {tbl7.column_names}")

        # ---------------------------------------------------------
        # Pipeline Runner CLI Test (Local Mode)
        # ---------------------------------------------------------
        print("\n--- [Pipeline Runner] Testing pipeline_runner.py CLI local mode ---")
        runner_script = os.path.join(PROJECT_ROOT, "src", "process", "pipeline_runner.py")
        runner_cmd = [
            PYTHON_EXE, runner_script,
            "--mode", "step7",
            "--step6_output_dir", step6_out_dir,
            "--step7_output_dir", os.path.join(test_dir, "step7_runner_output"),
            "--overwrite"
        ]
        res_runner = subprocess.run(runner_cmd, capture_output=True, text=True)
        print("STDOUT:", res_runner.stdout)
        if res_runner.stderr:
            print("STDERR:", res_runner.stderr)
        assert res_runner.returncode == 0, f"pipeline_runner failed with return code {res_runner.returncode}"
        print("✔ pipeline_runner.py successfully ran Step 7 mode!")

        print("\n" + "=" * 70)
        print("🎉 ALL END-TO-END PIPELINE TESTS PASSED SUCCESSFULLY!")
        print("=" * 70)

    finally:
        shutil.rmtree(test_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
