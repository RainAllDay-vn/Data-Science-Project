"""
Google Drive Cloud Synchronization & Manifest Management Utility.
Provides robust background file streaming, upload/download verification,
and thread-safe manifest management to decouple local storage limits from dataset size.
"""

import hashlib
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone


def get_gdrive_bin() -> str:
    """Locate the gdrive CLI binary on system PATH or local project paths."""
    found = shutil.which("gdrive")
    if found:
        return found
    candidates = [
        os.path.expanduser("~/go/bin/gdrive.exe"),
        os.path.expanduser("~/go/bin/gdrive"),
        r"C:\Program Files\gdrive\gdrive.exe",
        r"D:\tools\gdrive\gdrive.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return "gdrive"


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest_path: str) -> dict:
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ Warning loading manifest {manifest_path}: {e}")
    return {"schema_version": "1.0", "repos": {}}


def save_manifest(manifest_path: str, data: dict):
    tmp_path = manifest_path + f".tmp_{os.getpid()}_{time.time_ns()}"
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, manifest_path)


def download_single_file(file_id: str, out_path: str, max_retries: int = 3, timeout_sec: int = 1800) -> bool:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    bin_cmd = get_gdrive_bin()
    for attempt in range(1, max_retries + 1):
        try:
            cmd = [bin_cmd, "files", "download", "--force", file_id, out_path]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=timeout_sec)
            if res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                return True
        except Exception:
            pass
        time.sleep(2 * attempt)
    return False


def upload_single_file(local_path: str, parent_id: str, max_retries: int = 3, timeout_sec: int = 1800) -> str | None:
    if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
        return None
    bin_cmd = get_gdrive_bin()
    for attempt in range(1, max_retries + 1):
        try:
            cmd = [bin_cmd, "files", "upload", "--parent", parent_id, local_path]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_sec)
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    parts = line.strip().split()
                    if parts and len(parts[0]) >= 20 and parts[0].isalnum():
                        return parts[0]
        except Exception:
            pass
        time.sleep(2 * attempt)
    return None


class AsyncDriveUploader:
    """
    Background worker pool that streams completed parquet files to Google Drive,
    updates the cloud manifest, and removes local files to reclaim disk space.
    """

    def __init__(
        self,
        folder_id: str,
        manifest_path: str,
        num_workers: int = 2,
        delete_local: bool = True
    ):
        self.folder_id = folder_id
        self.manifest_path = manifest_path
        self.delete_local = delete_local
        self.manifest = load_manifest(manifest_path)
        self.queue = queue.Queue()
        self.threads = []
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.upload_count = 0
        self.freed_bytes = 0

        for _ in range(num_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True)
            t.start()
            self.threads.append(t)

    def enqueue(self, out_file: str, repo_name: str | None = None, task_count: int = 0):
        if out_file and os.path.exists(out_file):
            self.queue.put((out_file, repo_name, task_count))

    def _worker_loop(self):
        while not self.stop_event.is_set():
            try:
                out_file, repo_name, task_count = self.queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                if not os.path.exists(out_file):
                    continue

                fsize = os.path.getsize(out_file)
                base_name = os.path.basename(out_file)
                if not repo_name:
                    repo_name = base_name.split("-")[0]

                # Check if already recorded in manifest
                with self.lock:
                    if repo_name in self.manifest.get("repos", {}):
                        self.queue.task_done()
                        continue

                file_id = upload_single_file(out_file, self.folder_id)
                if file_id:
                    with self.lock:
                        self.manifest["repos"][repo_name] = {
                            "file_id": file_id,
                            "file_name": base_name,
                            "size_bytes": fsize,
                            "task_count": task_count,
                            "uploaded_at": datetime.now(timezone.utc).isoformat(),
                        }
                        save_manifest(self.manifest_path, self.manifest)
                        self.upload_count += 1
                        self.freed_bytes += fsize

                    if self.delete_local and os.path.exists(out_file):
                        try:
                            os.remove(out_file)
                        except OSError:
                            pass
            except Exception as e:
                print(f"⚠️ Error uploading {out_file}: {e}")
            finally:
                self.queue.task_done()

    def wait_done(self):
        self.queue.join()

    def close(self):
        self.wait_done()
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=2.0)
