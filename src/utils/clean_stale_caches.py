"""
Clean obsolete git bare caches and temporary test directories to reclaim disk space.
"""

import os
import shutil
import stat
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "playground", "cache")
BENCHMARK_DIR = os.path.join(PROJECT_ROOT, "data", "step5_heavy_benchmark")
TMP_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "tmp"))


def on_rm_error(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def main():
    print("=" * 70)
    print("🧹 CLEANING OBSOLETE DATA & RECLAIMING DISK SPACE")
    print("=" * 70)

    # 1. Clean playground git bare cache
    if os.path.exists(CACHE_DIR):
        entries = os.listdir(CACHE_DIR)
        total = len(entries)
        print(f" • Found {total} git bare repositories in cache: {CACHE_DIR}")
        deleted = 0
        t0 = time.time()
        for i, e in enumerate(entries, 1):
            p = os.path.join(CACHE_DIR, e)
            try:
                shutil.rmtree(p, onerror=on_rm_error)
                deleted += 1
            except Exception:
                pass

            if i % 250 == 0 or i == total:
                elapsed = time.time() - t0
                rate = deleted / elapsed if elapsed > 0 else 0
                print(f"   Deleted {deleted}/{total} repos ({deleted/total*100:.1f}%) | {rate:.1f} repos/sec")
        print(f"✅ Cleaned {deleted} bare git repos from {CACHE_DIR}")

    # 2. Clean temporary benchmark data
    if os.path.exists(BENCHMARK_DIR):
        try:
            shutil.rmtree(BENCHMARK_DIR, onerror=on_rm_error)
            print(f"✅ Cleaned benchmark dir: {BENCHMARK_DIR}")
        except Exception as e:
            print(f"⚠️ Could not remove benchmark dir: {e}")

    # 3. Clean workspace tmp dir
    if os.path.exists(TMP_DIR):
        tmp_files = os.listdir(TMP_DIR)
        print(f" • Cleaning {len(tmp_files)} files in {TMP_DIR}...")
        for f in tmp_files:
            fp = os.path.join(TMP_DIR, f)
            try:
                if os.path.isdir(fp):
                    shutil.rmtree(fp, onerror=on_rm_error)
                else:
                    os.remove(fp)
            except Exception:
                pass
        print(f"✅ Cleaned {TMP_DIR}")

    print("=" * 70)
    print("🎉 Cleanup completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
