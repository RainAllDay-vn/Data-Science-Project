# Repository Agent Instructions

## Colab Notebooks (`.ipynb`) Workflow
**NEVER** read or edit raw `*.ipynb` files directly with `read_file`, `edit_file`, or `write_file`.

All Colab notebook access goes through `notebooks/nb_sync.py` and the plain-text representations in `notebooks/remote/`:

- **List notebooks on Google Drive:**
  ```bash
  python3 notebooks/nb_sync.py list
  ```
- **Pull a notebook from Google Drive** (downloads into `notebooks/remote/<name>.ipynb` and generates `<name>.py` + `<name>.outputs.md`):
  ```bash
  python3 notebooks/nb_sync.py pull <name_or_remote_path>
  ```
- **Read & edit notebook code:**
  - Edit `notebooks/remote/<name>.py` (`# %% [code id=...]` / `# %% [markdown id=...]`).
  - Read `notebooks/remote/<name>.outputs.md` (and any extracted images in `notebooks/remote/<name>_assets/`) to inspect Colab execution outputs, plots, and tracebacks.
- **Keep `.ipynb` synced locally while editing:**
  ```bash
  python3 notebooks/nb_sync.py watch
  ```
  (Or run `python3 notebooks/nb_sync.py watch --once` for a single sync pass, or `python3 notebooks/nb_sync.py sync <name> --prefer py|ipynb` if a conflict occurs.)
- **Push updated notebook back to Google Drive** (automatically syncs any pending `<name>.py` edits into `<name>.ipynb` first, then uploads to the exact Drive path):
  ```bash
  python3 notebooks/nb_sync.py push <name>
  ```
