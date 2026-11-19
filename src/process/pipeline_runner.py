"""
Unified End-to-End Pipeline Orchestrator.
Orchestrates Step 5 (Candidate Extraction), Step 6 (Negative Mining), and Step 7 (Dataset Filtering).

Execution Modes:
1. 'step5'         : Run Step 5 AST candidate extraction on local task datasets.
2. 'step6'         : Run Step 6 dense retrieval negative mining on Step 5 outputs.
3. 'step7'         : Run Step 7 quality filtering on Step 6 mined datasets.
4. 'step6_7'       : Sequential local execution of Step 6 followed by Step 7.
5. 'streaming_6_7' : Asynchronous sliding-window producer-consumer pipeline:
                     - Prefetcher: stages repo pairs (from Google Drive or local archive).
                     - GPU Worker: dense negative mining with In-VRAM FP16 caching.
                     - CPU Filter & Uploader: Step 7 filtering and background cloud sync.
                     - Disk Safety Governor: pauses staging if free disk drops below threshold.
6. 'all'           : End-to-end execution of Step 5 -> Step 6 -> Step 7.
"""

import argparse
import os
import queue
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
import pyarrow.parquet as pq

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)
PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_STOP_FLAG = os.path.join(PROJECT_ROOT, "STOP_PIPELINE")

# Cloud folder IDs
GDRIVE_STEP5_FOLDER = "1BFyQMbosVbkQl1kCPdPzr5Za4hMG-t61"
GDRIVE_STEP6_FOLDER = "1ofhljUQxmdv9DVUKT7QdAV8j6s-bn4ag"
GDRIVE_STEP7_FOLDER = "1CWMG-TTZpGyZ-4X3tkBy5hCTqYfQ_szV"


def get_free_disk_gb(path: str) -> float:
    try:
        usage = shutil.disk_usage(path)
        return usage.free / (1024 ** 3)
    except Exception:
        return 999.0


class StreamingPipelineRunner:
    """
    Asynchronous streaming producer-consumer pipeline runner.
    """

    def __init__(
        self,
        step5_manifest_path: str = os.path.join(DEFAULT_DATA_DIR, "step5_gdrive_manifest.json"),
        step6_manifest_path: str = os.path.join(DEFAULT_DATA_DIR, "step6_gdrive_manifest.json"),
        step7_manifest_path: str = os.path.join(DEFAULT_DATA_DIR, "step7_gdrive_manifest.json"),
        staging_dir: str = os.path.join(DEFAULT_DATA_DIR, "pipeline_staging"),
        model_name: str = "cornstack/CodeRankEmbed",
        gpu_batch_size: int = 28,
        top_k_negatives: int = 50,
        min_rank: int = 3,
        max_rank: int = 25,
        min_negatives: int = 1,
        max_seq_length: int = 1024,
        prefetch_limit: int = 3,
        upload_workers: int = 4,
        min_free_disk_gb: float = 20.0,
        stop_flag: str = DEFAULT_STOP_FLAG,
    ):
        from helpers.cloud_sync import load_manifest, save_manifest, download_single_file, upload_single_file

        self.step5_manifest_path = step5_manifest_path
        self.step6_manifest_path = step6_manifest_path
        self.step7_manifest_path = step7_manifest_path
        self.step5_manifest = load_manifest(step5_manifest_path)
        self.step6_manifest = load_manifest(step6_manifest_path)
        self.step7_manifest = load_manifest(step7_manifest_path)

        self.staging_dir = staging_dir
        self.step5_staging = os.path.join(staging_dir, "step5_pairs")
        self.step6_staging = os.path.join(staging_dir, "step6_mined")
        self.step7_staging = os.path.join(staging_dir, "step7_filtered")
        for d in [self.step5_staging, self.step6_staging, self.step7_staging]:
            os.makedirs(d, exist_ok=True)

        self.model_name = model_name
        self.gpu_batch_size = gpu_batch_size
        self.top_k_negatives = top_k_negatives
        self.min_rank = min_rank
        self.max_rank = max_rank
        self.min_negatives = min_negatives
        self.max_seq_length = max_seq_length
        self.prefetch_limit = prefetch_limit
        self.upload_workers = upload_workers
        self.min_free_disk_gb = min_free_disk_gb
        self.stop_flag = stop_flag

        self.download_single_file = download_single_file
        self.upload_single_file = upload_single_file
        self.save_manifest = save_manifest

        # Queues & Synchronization
        self.ready_for_gpu_queue = queue.Queue(maxsize=prefetch_limit)
        self.ready_for_upload_queue = queue.Queue()
        self.staged_repos_lock = threading.Lock()
        self.staged_repos = {}  # {repo: local_step5_pairs_path}
        self.manifest_lock = threading.Lock()
        self.stop_requested = threading.Event()

    def _prefetcher_thread(self, target_repos: list[str]):
        """Prefetches Step 5 pairs from cloud if not locally available."""
        for repo in target_repos:
            if self.stop_requested.is_set():
                break

            # Wait if disk space is low
            while get_free_disk_gb(self.staging_dir) < self.min_free_disk_gb:
                if self.stop_requested.is_set():
                    break
                time.sleep(5)

            repo_meta = self.step5_manifest.get("repos", {}).get(repo, {})
            file_id = repo_meta.get("file_id")
            file_name = repo_meta.get("file_name", f"{repo}-pairs.parquet")
            local_target = os.path.join(self.step5_staging, file_name)

            if not os.path.exists(local_target) or os.path.getsize(local_target) == 0:
                if file_id:
                    ok = self.download_single_file(file_id, local_target)
                    if not ok:
                        continue
                else:
                    continue

            with self.staged_repos_lock:
                self.staged_repos[repo] = local_target

            # Blocks if GPU worker is lagging behind
            self.ready_for_gpu_queue.put(repo)

        # Sentinel indicating prefetching is done
        self.ready_for_gpu_queue.put(None)

    def _upload_worker_thread(self):
        """Asynchronously uploads Step 6 and Step 7 outputs to cloud and frees staging."""
        while not self.stop_requested.is_set():
            try:
                item = self.ready_for_upload_queue.get(timeout=2.0)
            except queue.Empty:
                continue

            if item is None:
                self.ready_for_upload_queue.task_done()
                break

            repo, mined_path, filtered_path, m_cnt, f_cnt = item
            try:
                # 1. Upload Step 6
                s6_id = None
                if os.path.exists(mined_path) and os.path.getsize(mined_path) > 0:
                    s6_id = self.upload_single_file(mined_path, GDRIVE_STEP6_FOLDER)

                # 2. Upload Step 7
                s7_id = None
                if os.path.exists(filtered_path) and os.path.getsize(filtered_path) > 0:
                    s7_id = self.upload_single_file(filtered_path, GDRIVE_STEP7_FOLDER)

                # Update Manifests
                now_iso = datetime.now(timezone.utc).isoformat()
                with self.manifest_lock:
                    if s6_id:
                        self.step6_manifest["repos"][repo] = {
                            "file_id": s6_id,
                            "file_name": os.path.basename(mined_path),
                            "size_bytes": os.path.getsize(mined_path),
                            "instance_count": m_cnt,
                            "uploaded_at": now_iso,
                        }
                        self.save_manifest(self.step6_manifest_path, self.step6_manifest)

                    if s7_id:
                        self.step7_manifest["repos"][repo] = {
                            "file_id": s7_id,
                            "file_name": os.path.basename(filtered_path),
                            "size_bytes": os.path.getsize(filtered_path),
                            "instance_count": f_cnt,
                            "uploaded_at": now_iso,
                        }
                        self.save_manifest(self.step7_manifest_path, self.step7_manifest)

                # Reclaim local staging disk space
                for p in [mined_path, filtered_path]:
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
            except Exception as e:
                print(f"⚠️ Upload worker error on {repo}: {e}")
            finally:
                self.ready_for_upload_queue.task_done()

    def run_streaming(self, limit: int = -1):
        """Execute the asynchronous streaming pipeline."""
        from step6_repo_negative_mining import CachedRetrieverInference, process_parquet_file
        from step7_filter_dataset import filter_parquet_file

        all_step5 = self.step5_manifest.get("repos", {})
        step7_completed = set(self.step7_manifest.get("repos", {}).keys())
        target_repos = [r for r in all_step5.keys() if r not in step7_completed]

        if limit > 0:
            target_repos = target_repos[:limit]

        print(f"\n{'=' * 70}")
        print(f"🚀 ASYNCHRONOUS STREAMING PIPELINE (Step 6 Mining + Step 7 Filtering)")
        print(f"{'=' * 70}")
        print(f" • Total candidate repositories: {len(target_repos)}")
        print(f" • GPU Batch Size             : {self.gpu_batch_size}")
        print(f" • Sliding Window Prefetch    : {self.prefetch_limit} repos")
        print(f" • Concurrent Upload Workers  : {self.upload_workers}")
        print(f"{'=' * 70}\n")

        if not target_repos:
            print("✔ All repositories are already processed and synchronized!")
            return

        # Start prefetcher
        prefetch_t = threading.Thread(target=self._prefetcher_thread, args=(target_repos,), daemon=True)
        prefetch_t.start()

        # Start uploader pool
        upload_threads = []
        for _ in range(self.upload_workers):
            t = threading.Thread(target=self._upload_worker_thread, daemon=True)
            t.start()
            upload_threads.append(t)

        # Initialize GPU model once
        retriever = CachedRetrieverInference(
            model_name=self.model_name,
            batch_size=self.gpu_batch_size,
            max_seq_length=self.max_seq_length,
            fp16=True,
        )

        try:
            while True:
                if os.path.exists(self.stop_flag):
                    print("\n🛑 Graceful STOP_PIPELINE detected. Stopping...")
                    self.stop_requested.set()
                    break

                repo = self.ready_for_gpu_queue.get()
                if repo is None:
                    break

                with self.staged_repos_lock:
                    pairs_path = self.staged_repos.pop(repo, None)

                if not pairs_path or not os.path.exists(pairs_path):
                    continue

                mined_name = f"{repo}-mined.parquet"
                mined_path = os.path.join(self.step6_staging, mined_name)
                filtered_name = f"{repo}-filtered.parquet"
                filtered_path = os.path.join(self.step7_staging, filtered_name)

                # GPU Mining
                try:
                    m_cnt = process_parquet_file(pairs_path, mined_path, retriever, top_k=self.top_k_negatives)
                except Exception as e:
                    print(f"❌ Mining failed on {repo}: {e}")
                    m_cnt = 0

                # Reclaim Step 5 pairs file immediately
                if os.path.exists(pairs_path):
                    try:
                        os.remove(pairs_path)
                    except OSError:
                        pass

                # Step 7 Filter
                f_cnt = 0
                if os.path.exists(mined_path):
                    f_cnt = filter_parquet_file(
                        mined_path,
                        filtered_path,
                        min_rank=self.min_rank,
                        max_rank=self.max_rank,
                        min_negatives=self.min_negatives,
                    )

                # Enqueue for background upload and deletion
                self.ready_for_upload_queue.put((repo, mined_path, filtered_path, m_cnt, f_cnt))

        finally:
            self.stop_requested.set()
            prefetch_t.join(timeout=2.0)
            self.ready_for_upload_queue.join()
            for _ in upload_threads:
                self.ready_for_upload_queue.put(None)
            for t in upload_threads:
                t.join(timeout=2.0)

        print("\n🎉 Streaming Pipeline Session Complete!")


def run_local_step6_7(args):
    """Run Step 6 followed by Step 7 locally on disk."""
    import step6_repo_negative_mining
    import step7_filter_dataset

    print("\n▶ [1/2] Running Step 6 Negative Mining...")
    step6_repo_negative_mining.main(
        data_path=args.step5_output_dir,
        output_dir=args.step6_output_dir,
        model_name=args.model_name,
        batch_size=args.gpu_batch_size,
        top_k_negatives=args.top_k_negatives,
        limit=args.limit,
        overwrite=args.overwrite,
    )

    print("\n▶ [2/2] Running Step 7 Quality Filtering...")
    step7_filter_dataset.main(
        data_path=args.step6_output_dir,
        output_path=args.step7_output_dir,
        min_rank=args.min_rank,
        max_rank=args.max_rank,
        min_negatives=args.min_negatives,
        overwrite=args.overwrite,
    )


def main():
    parser = argparse.ArgumentParser(description="Unified Pipeline Runner for Steps 5, 6, and 7")
    parser.add_argument("--mode", type=str, default="step6_7",
                        choices=["step5", "step6", "step7", "step6_7", "streaming_6_7", "all"],
                        help="Pipeline execution mode")
    parser.add_argument("--tasks_dir", type=str, default="data/tasks", help="Tasks dataset input directory")
    parser.add_argument("--step5_output_dir", type=str, default="data/step5_output_parquet")
    parser.add_argument("--step6_output_dir", type=str, default="data/step6_output_mined")
    parser.add_argument("--step7_output_dir", type=str, default="data/step7_output_filtered")
    parser.add_argument("--model_name", type=str, default="cornstack/CodeRankEmbed")
    parser.add_argument("--gpu_batch_size", type=int, default=28)
    parser.add_argument("--top_k_negatives", type=int, default=50)
    parser.add_argument("--min_rank", type=int, default=3)
    parser.add_argument("--max_rank", type=int, default=25)
    parser.add_argument("--min_negatives", type=int, default=1)
    parser.add_argument("--prefetch_limit", type=int, default=3)
    parser.add_argument("--upload_workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    if args.mode == "step5":
        import step5_get_train_by_repo
        step5_args = argparse.Namespace(
            data_path=args.tasks_dir,
            output_dir=args.step5_output_dir,
            tier="all",
            tiers_file="data/repo_tiers.json",
            num_workers=0,
            limit=args.limit,
            overwrite=args.overwrite,
            auto_upload=False,
            save_file_name="repo_contrastive_premined.parquet",
        )
        step5_get_train_by_repo.main(step5_args)

    elif args.mode == "step6":
        import step6_repo_negative_mining
        step6_repo_negative_mining.main(
            data_path=args.step5_output_dir,
            output_dir=args.step6_output_dir,
            model_name=args.model_name,
            batch_size=args.gpu_batch_size,
            top_k_negatives=args.top_k_negatives,
            limit=args.limit,
            overwrite=args.overwrite,
        )

    elif args.mode == "step7":
        import step7_filter_dataset
        step7_filter_dataset.main(
            data_path=args.step6_output_dir,
            output_path=args.step7_output_dir,
            min_rank=args.min_rank,
            max_rank=args.max_rank,
            min_negatives=args.min_negatives,
            overwrite=args.overwrite,
        )

    elif args.mode == "step6_7":
        run_local_step6_7(args)

    elif args.mode == "streaming_6_7":
        runner = StreamingPipelineRunner(
            model_name=args.model_name,
            gpu_batch_size=args.gpu_batch_size,
            top_k_negatives=args.top_k_negatives,
            min_rank=args.min_rank,
            max_rank=args.max_rank,
            min_negatives=args.min_negatives,
            prefetch_limit=args.prefetch_limit,
            upload_workers=args.upload_workers,
        )
        runner.run_streaming(limit=args.limit)

    elif args.mode == "all":
        import step5_get_train_by_repo
        step5_args = argparse.Namespace(
            data_path=args.tasks_dir,
            output_dir=args.step5_output_dir,
            tier="all",
            tiers_file="data/repo_tiers.json",
            num_workers=0,
            limit=args.limit,
            overwrite=args.overwrite,
            auto_upload=False,
            save_file_name="repo_contrastive_premined.parquet",
        )
        step5_get_train_by_repo.main(step5_args)
        run_local_step6_7(args)


if __name__ == "__main__":
    main()
