"""Colab runtime setup: mount Google Drive, link remote-data, and install packages."""

import os
import subprocess
import sys

try:
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError("This setup script is intended to run inside Google Colab.") from exc

WORK_DIR = "/content"
GDRIVE_DATA_DIR = "/content/drive/MyDrive/Data Science/data"
LOCAL_DATA_LINK = os.path.join(WORK_DIR, "remote-data")
OUTPUT_DIR = "/content/drive/MyDrive/Data Science/colab_outputs"
PIP_PACKAGES = ["duckdb", "ujson"]

drive.mount("/content/drive")

if not os.path.exists(GDRIVE_DATA_DIR):
    raise FileNotFoundError(f"Drive data folder not found: {GDRIVE_DATA_DIR}")

os.chdir(WORK_DIR)
if os.path.islink(LOCAL_DATA_LINK) or not os.path.exists(LOCAL_DATA_LINK):
    if os.path.islink(LOCAL_DATA_LINK):
        os.unlink(LOCAL_DATA_LINK)
    os.symlink(GDRIVE_DATA_DIR, LOCAL_DATA_LINK)

os.makedirs(OUTPUT_DIR, exist_ok=True)

if PIP_PACKAGES:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP_PACKAGES], check=True)

print(f"Ready in {os.getcwd()} | remote-data -> {os.path.realpath(LOCAL_DATA_LINK)}")
print("Folders:", sorted(os.listdir(LOCAL_DATA_LINK)))
