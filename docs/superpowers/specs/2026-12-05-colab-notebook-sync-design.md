# Colab Notebook Sync & Local Watcher Design

**Date:** 2026-12-05
**Status:** Approved

## Intent & Why
Run notebooks on Google Colab while letting AI agents pull/push notebooks via `rclone` and read or edit only plain Python and Markdown files—never raw `.ipynb` JSON.

## Goals
- Pull and push Colab notebooks between Google Drive (`gdrive:Data Science/notebooks/` and `gdrive:Colab Notebooks/`) and `notebooks/remote/` using explicit CLI commands.
- Maintain a clean editable `<name>.py` file and a read-only `<name>.outputs.md` sidecar (with extracted PNG assets) in `notebooks/remote/` via a local polling watcher and on `pull`/`push`.
- Preserve notebook metadata, cell metadata (`#@param`, `cellView`, cell IDs), and existing outputs for untouched cells when patching `<name>.py` edits back into `<name>.ipynb`.
- Instruct AI agents via `AGENTS.md` to use `notebooks/nb_sync.py`, `<name>.py`, and `<name>.outputs.md` instead of reading or editing `*.ipynb` directly.

## Non-Goals & Anti-Goals
- No background auto-pull or auto-push with Google Drive (to avoid colliding with Colab browser autosave).
- No local Colab notebook execution.
- No external Python dependencies (`jupytext`, `nbformat`, `watchdog` are not installed).

## Constraints
- Pure Python stdlib (`json`, `hashlib`, `base64`, `subprocess`, `argparse`, `time`, `pathlib`) + system `rclone` (`gdrive:` remote).
- Drive Colab notebooks (`application/vnd.google.colaboratory`) may lack a `.ipynb` extension on Drive (e.g., `tempipynb`, `eda`, `pipeline`), so remote paths must be tracked accurately for round-trip `rclone copyto`.
- `notebooks/remote/` is gitignored so downloaded notebooks and PNG assets are not committed accidentally.

## Approaches Considered
1. **Zero-dependency Python stdlib CLI + watcher (`notebooks/nb_sync.py`) — Chosen:** Uses stdlib `json` and SHA-256 hash-guarded polling, requires no package installs, preserves cell IDs/metadata/outputs cleanly, and generates `<name>.outputs.md` + extracted PNGs.
2. **`jupytext` + `watchdog`:** Requires installing external dependencies and does not produce an AI-friendly outputs/image sidecar.
3. **Full Drive auto-sync daemon:** Risk of overwriting or conflicting with an open Colab browser tab's autosave.

## Design Summary
- **Location:** `notebooks/nb_sync.py` (CLI + watcher), `tests/test_nb_sync.py`, `AGENTS.md`, `.gitignore` (`notebooks/remote/`).
- **Files under `notebooks/remote/`:**
  - `<name>.ipynb`: Raw nbformat v4 notebook synced with Drive.
  - `<name>.py`: Editable percent-style script (`# %% [code id=...]` / `# %% [markdown id=...]`, markdown lines prefixed with `# `).
  - `<name>.outputs.md`: Read-only cell output summary (execution counts, truncated stdout/stderr, tracebacks, and links to extracted `notebooks/remote/<name>_assets/*.png`).
  - `.nb_sync_state.json`: Maps `<name>` to its exact `gdrive:` remote path and stores last-synced SHA-256 hashes of `.ipynb` and `.py` to prevent watch feedback loops.
- **CLI Commands:**
  - `list`: Lists notebooks in `gdrive:Data Science/notebooks/` and `gdrive:Colab Notebooks/`.
  - `pull <name_or_remote_path>`: Downloads via `rclone copyto` into `notebooks/remote/<name>.ipynb` and renders `<name>.py` + `<name>.outputs.md`.
  - `push <name>`: Syncs `<name>.py` -> `<name>.ipynb` if modified, then uploads via `rclone copyto` to the recorded Drive path.
  - `watch`: Polls `notebooks/remote/` every `0.5s` (configurable `--interval`):
    - When `<name>.ipynb` hash changes (and `<name>.py` did not change simultaneously), regenerates `<name>.py` and `<name>.outputs.md`.
    - When `<name>.py` hash changes, patches `<name>.ipynb` (and refreshes `<name>.outputs.md` if cell structure changed).
    - If both change simultaneously, prioritizes `.ipynb` unless `.py` is explicitly synced, or logs a clear conflict warning without clobbering silently.
