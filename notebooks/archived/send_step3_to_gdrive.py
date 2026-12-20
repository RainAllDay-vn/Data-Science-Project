"""Upload extracted local Step 3 files (/content/data) to Google Drive in parallel."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
import threading
import time

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

WORK_DIR = globals().get("WORK_DIR", "/content")
LOCAL_DATA_LINK = globals().get("LOCAL_DATA_LINK", os.path.join(WORK_DIR, "remote-data"))
SRC_DIR = os.path.join(WORK_DIR, "data")
DST_DIR = os.path.join(LOCAL_DATA_LINK, "step3_output")
WORKERS = 16
RETRIES = 3
CHUNK_SIZE = 8 * 1024 * 1024
LOG_INTERVAL_SEC = 5.0
FLUSH_AFTER_UPLOAD = False  # Set True to wait for Drive sync flush (unmounts /content/drive)

if not os.path.isdir(SRC_DIR):
    raise FileNotFoundError(f"Extracted folder not found: {SRC_DIR}")

file_pairs = []
dir_paths = set()
total_bytes = 0
for root, _, files in os.walk(SRC_DIR):
    rel_root = os.path.relpath(root, SRC_DIR)
    dst_root = DST_DIR if rel_root == "." else os.path.join(DST_DIR, rel_root)
    dir_paths.add(dst_root)
    for name in files:
        src_path = os.path.join(root, name)
        file_pairs.append((src_path, os.path.join(dst_root, name), os.path.getsize(src_path)))
        total_bytes += file_pairs[-1][2]

for d in sorted(dir_paths):
    os.makedirs(d, exist_ok=True)

stats_lock = threading.Lock()
copied_bytes = 0


def _add_copied_bytes(delta: int) -> None:
    global copied_bytes
    if delta:
        with stats_lock:
            copied_bytes += delta


def _copy_chunked(src: str, dst: str) -> None:
    """Copy a file in chunks while reporting live byte progress."""
    written = 0
    try:
        with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
            while buf := fsrc.read(CHUNK_SIZE):
                fdst.write(buf)
                n = len(buf)
                written += n
                _add_copied_bytes(n)
    except BaseException:
        _add_copied_bytes(-written)
        raise


def _send_one(item: tuple[str, str, int]) -> tuple[str, int]:
    """Copy a single file to Drive unless destination already exists with matching size."""
    src, dst, src_size = item
    if os.path.exists(dst) and os.path.getsize(dst) == src_size:
        return "skipped", src_size
    for attempt in range(1, RETRIES + 1):
        try:
            _copy_chunked(src, dst)
            return "copied", src_size
        except OSError:
            if attempt == RETRIES:
                raise
            time.sleep(0.5 * attempt)
    return "copied", src_size


total = len(file_pairs)
copied = skipped = done = 0
skipped_bytes = 0
errors = []
t0 = time.time()
last_log = t0
last_pbar_bytes = 0

print(
    f"Sending {total} files ({total_bytes / (1024 ** 3):.2f} GiB) "
    f"from {SRC_DIR} -> {DST_DIR} with {WORKERS} workers..."
)
pbar = tqdm(total=total_bytes, unit="B", unit_scale=True, unit_divisor=1024, desc="Uploading") if tqdm else None

try:
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        pending = {pool.submit(_send_one, item) for item in file_pairs}
        while pending:
            finished, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            for fut in finished:
                done += 1
                try:
                    status, fsize = fut.result()
                    if status == "copied":
                        copied += 1
                    else:
                        skipped += 1
                        skipped_bytes += fsize
                except Exception as exc:
                    errors.append(str(exc))

            now = time.time()
            elapsed = max(now - t0, 1e-6)
            with stats_lock:
                cur_copied_bytes = copied_bytes
            mb_s = cur_copied_bytes / (1024 * 1024) / elapsed
            files_s = copied / elapsed
            accounted_bytes = cur_copied_bytes + skipped_bytes

            if pbar is not None:
                delta = accounted_bytes - last_pbar_bytes
                if delta > 0:
                    pbar.update(delta)
                    last_pbar_bytes = accounted_bytes
                pbar.set_postfix_str(
                    f"{mb_s:.2f} MB/s | {files_s:.1f} files/s | "
                    f"files={done}/{total} (copy={copied}, skip={skipped}, err={len(errors)})"
                )
            elif now - last_log >= LOG_INTERVAL_SEC or not pending:
                pct = (accounted_bytes / total_bytes * 100.0) if total_bytes else 100.0
                rem_bytes = max(total_bytes - accounted_bytes, 0)
                eta_s = (rem_bytes / (cur_copied_bytes / elapsed)) if cur_copied_bytes > 0 else 0.0
                print(
                    f"[{pct:5.1f}%] files={done}/{total} | {mb_s:.2f} MB/s | {files_s:.1f} files/s | "
                    f"copied={copied} ({cur_copied_bytes / (1024 ** 2):.1f} MiB), skip={skipped}, "
                    f"err={len(errors)}, eta={eta_s:.0f}s"
                )
                last_log = now
finally:
    if pbar is not None:
        pbar.close()

elapsed = max(time.time() - t0, 1e-6)
print(
    f"Done in {elapsed:.1f}s | copied={copied} ({copied_bytes / (1024 ** 2):.1f} MiB @ "
    f"{copied_bytes / (1024 * 1024) / elapsed:.2f} MB/s), skipped={skipped}, errors={len(errors)}"
)

if errors:
    print("Sample errors:", errors[:5])
    raise RuntimeError(f"{len(errors)} file uploads failed; re-run cell to resume remaining files.")

if FLUSH_AFTER_UPLOAD:
    from google.colab import drive

    drive.flush_and_unmount()
    print("Drive flushed and unmounted.")
