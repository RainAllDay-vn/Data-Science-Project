# Colab Notebook Sync & Local Watcher Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a zero-dependency Python CLI and local polling watcher (`notebooks/nb_sync.py`) that syncs Colab `.ipynb` notebooks via `rclone` (`list`, `pull`, `push`) and keeps AI-friendly `<name>.py` and `<name>.outputs.md` representations synchronized with `<name>.ipynb` in `notebooks/remote/` so AI agents never read or edit raw `.ipynb` JSON.

**Architecture:** A single stdlib module `notebooks/nb_sync.py` handles bidirectional nbformat v4 `.ipynb` ↔ percent-style `.py` conversion (matching cells by `id`), read-only `.outputs.md` rendering with PNG asset extraction, SHA-256 hash-guarded polling (`watch`) backed by `.nb_sync_state.json`, and `rclone` subprocess commands (`list`, `pull`, `push`). `AGENTS.md` and `.gitignore` lock in the agent workflow and keep downloaded artifacts untracked.

**Tech Stack:** Python 3 stdlib (`json`, `hashlib`, `base64`, `re`, `subprocess`, `argparse`, `time`, `uuid`, `pathlib`, `unittest`), system `rclone` (`gdrive:` remote).

**Spec:** [docs/superpowers/specs/2026-12-05-colab-notebook-sync-design.md](file:///home/ubuntu/Workspace/Personal%20Projects/DS/docs/superpowers/specs/2026-12-05-colab-notebook-sync-design.md)

## Global Constraints

- Pure Python stdlib only — no external dependencies (`jupytext`, `nbformat`, `watchdog` must not be required).
- Drive Colab notebooks (`application/vnd.google.colaboratory`) may lack `.ipynb` extensions on Drive (e.g., `tempipynb`, `eda`, `pipeline`); remote paths must be tracked in `.nb_sync_state.json` for exact round-trip `rclone copyto`.
- No background auto-pull or auto-push with Google Drive (`watch` operates strictly on `notebooks/remote/`).
- Preserve top-level notebook metadata, cell metadata (`#@param`, `cellView`, `id`), and existing outputs of untouched cells when patching `<name>.py` back into `<name>.ipynb`.
- `notebooks/remote/` must be gitignored.

## Review Focus

1. **Echo-loop & simultaneous-edit conflict protection:** Writing `<name>.py` from `<name>.ipynb` in `watch` must update `.nb_sync_state.json` hashes so the next poll does not treat the generated `.py` as a user edit; if both `.ipynb` and `.py` changed since the last sync, `watch` must report `"conflict"` without overwriting either file.
2. **Markdown `# Title` round-trip fidelity:** Prefixing markdown lines with `# ` must escape existing markdown headings (e.g. `# Heading` becomes `# # Heading` in `.py`, and restores cleanly to `# Heading` in `.ipynb`) while empty lines become `#` and restore to `""`.
3. **Cell additions, deletions, and reordering in `.py`:** Adding a `# %%` block without `id=...` generates a fresh unique cell ID; removing a `# %%` block removes that cell from `.ipynb`; untouched cells retain their original `outputs`, `execution_count`, and `metadata` by `id`.
4. **Extensionless vs `.ipynb` Drive filenames:** Pulling `tempipynb` from `gdrive:Data Science/notebooks/tempipynb` creates `notebooks/remote/tempipynb.ipynb` locally while `push tempipynb` uploads back to `gdrive:Data Science/notebooks/tempipynb`; pulling `gdrive:Colab Notebooks/Untitled0.ipynb` strips `.ipynb` for the local stem (`Untitled0`) while pushing back to `gdrive:Colab Notebooks/Untitled0.ipynb`.
5. **Large outputs, ANSI tracebacks, and stale PNG assets:** `.outputs.md` strips ANSI escape sequences from `error` tracebacks, truncates oversized stdout/stderr/text outputs with a clear truncation marker, extracts `image/png` base64 payloads to `notebooks/remote/<name>_assets/`, and removes stale files in `<name>_assets/` when outputs are regenerated.

---

### Task 1: Notebook ↔ Percent `.py` & `.outputs.md` Codec

**Files:**
- Create: `notebooks/nb_sync.py`
- Test: `tests/test_nb_sync.py`

**Interfaces:**
- Produces:
  - `notebook_to_py(nb: dict) -> str`
  - `py_to_notebook(py_text: str, base_nb: dict | None = None) -> dict`
  - `render_outputs_md(nb: dict, assets_dir: Path, assets_rel_dir: str, max_output_lines: int = 80, max_output_chars: int = 8000) -> str`

- [ ] **Step 1: Write failing tests for `.ipynb` ↔ `.py` conversion and `.outputs.md` rendering**

In `tests/test_nb_sync.py`, add `TestNotebookCodec(unittest.TestCase)` covering:
- `test_roundtrip_preserves_metadata_outputs_and_markdown_headings`: converts a notebook with `colab` metadata, a markdown cell containing `# Title\n\nBody`, and two code cells (one with `#@param` metadata, `execution_count=3`, and `outputs=[...]`) via `notebook_to_py`, edits cell 1's code in the `.py` string, calls `py_to_notebook(edited_py, base_nb=orig_nb)`, and asserts:
  - top-level `metadata["colab"]` is unchanged,
  - markdown cell restores exact `# Title\n\nBody`,
  - untouched code cell keeps exact `outputs`, `execution_count == 3`, and `metadata`,
  - edited code cell has the new `source` and preserves its `id` and `metadata`.
- `test_add_delete_reorder_cells_in_py`: adds a new `# %%` cell without `id=`, deletes one existing cell, swaps order, calls `py_to_notebook`, and asserts cell count, new unique `id` assigned, and remaining untouched cell kept its `outputs`.
- `test_render_outputs_md_strips_ansi_truncates_and_extracts_png`: builds a notebook with a long 200-line stream output, an `error` output containing `\x1b[31mValueError\x1b[0m`, and a `display_data` `image/png` output (plus a pre-existing stale PNG file in `assets_dir`), calls `render_outputs_md(...)`, and asserts:
  - ANSI codes are stripped (`ValueError` present, `\x1b` absent),
  - long stream is truncated with `truncated`,
  - extracted PNG exists on disk and is linked in markdown,
  - stale PNG file was deleted.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/test_nb_sync.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'notebooks.nb_sync'` (or `ImportError`).

- [ ] **Step 3: Implement `notebook_to_py`, `py_to_notebook`, and `render_outputs_md` in `notebooks/nb_sync.py`**

Implement in `notebooks/nb_sync.py`:
- `notebook_to_py(nb: dict) -> str`:
  - Emit a header comment (`# Auto-generated by notebooks/nb_sync.py — edit cells below; do not edit raw .ipynb`).
  - For each cell, ensure/read `id` (fallback deterministic/short uuid if missing) and emit `# %% [code id=<id>]` or `# %% [markdown id=<id>]`.
  - Normalize `source` (`list[str] | str` -> `str`). For markdown cells, prefix every line with `# ` (or `#` for empty lines). For code cells, emit source lines verbatim.
- `py_to_notebook(py_text: str, base_nb: dict | None = None) -> dict`:
  - Parse cell headers matching `^# %%(?:\s+\[(code|markdown)(?:\s+id=([^\s\]]+))?\])?\s*$`. Ignore the auto-generated banner before the first `# %%` marker (if present; if no `# %%` marker exists at all, treat entire text as one code cell).
  - Unprefix markdown lines by removing leading `# ` (or lone `#`).
  - Match parsed cells by `id` against `base_nb["cells"]` to preserve `metadata`, `execution_count`, and `outputs` (reset `outputs=[]` and `execution_count=None` only when a code cell has never existed; if an existing code cell's `source` changed, preserve its `metadata` and `id` while keeping or optionally clearing—keep `metadata` and `id`, and preserve `outputs`/`execution_count` if `source` is unchanged, or set `outputs=[]`, `execution_count=None` when code source changed so stale outputs aren't misleading).
  - Preserve `base_nb["nbformat"]` (default `4`), `base_nb["nbformat_minor"]` (default `5`), and deep copy of `base_nb["metadata"]`. Store `source` as nbformat line list (`splitlines(keepends=True)`).
- `render_outputs_md(nb: dict, assets_dir: Path, assets_rel_dir: str, max_output_lines: int = 80, max_output_chars: int = 8000) -> str`:
  - Clear/recreate stale files in `assets_dir` only if `assets_dir` exists; write extracted `image/png` (and `image/jpeg`) base64 payloads as `cell_<idx>_<out_idx>.png` (create `assets_dir` only when at least one image exists).
  - Render per-cell sections for cells that have `outputs` (or `error`), stripping ANSI escape sequences (`\x1b\[[0-9;]*[A-Za-z]`), truncating text beyond `max_output_lines` or `max_output_chars`, and linking extracted images with standard Markdown `![cell <idx> output](<assets_rel_dir>/<filename>)`.

- [ ] **Step 4: Run tests to verify Task 1 passes**

Run: `python3 -m unittest tests/test_nb_sync.py -v`
Expected: PASS (3 tests in `TestNotebookCodec`).

- [ ] **Step 5: Commit**

```bash
git add notebooks/nb_sync.py tests/test_nb_sync.py
git commit -m "feat(notebooks): add nbformat v4 <-> percent py and outputs.md codec"
```

---

### Task 2: Sync State & Hash-Guarded Local Watcher

**Files:**
- Modify: `notebooks/nb_sync.py`
- Test: `tests/test_nb_sync.py`

**Interfaces:**
- Consumes: `notebook_to_py`, `py_to_notebook`, `render_outputs_md` from Task 1.
- Produces:
  - `load_state(state_path: Path) -> dict`
  - `save_state(state_path: Path, state: dict) -> None`
  - `sync_notebook_pair(ipynb_path: Path, state_path: Path, force_direction: str | None = None) -> str` (returns `"ipynb_to_py" | "py_to_ipynb" | "unchanged" | "conflict"`)
  - `watch_directory(remote_dir: Path, interval: float = 0.5, once: bool = False) -> dict[str, int]`

- [ ] **Step 1: Write failing tests for state tracking, bidirectional sync, echo-loop prevention, and conflict handling**

In `tests/test_nb_sync.py`, add `TestLocalWatcherSync(unittest.TestCase)` covering:
- `test_initial_ipynb_creates_py_and_outputs_and_no_echo_on_second_sync`: writes a sample `.ipynb` to a temp dir, calls `sync_notebook_pair(ipynb_path, state_path)`, asserts return `"ipynb_to_py"`, asserts `.py` and `.outputs.md` exist, calls `sync_notebook_pair` again immediately, and asserts return `"unchanged"`.
- `test_py_edit_patches_ipynb_without_echo`: after initial sync, edits `.py`, calls `sync_notebook_pair`, asserts return `"py_to_ipynb"`, asserts `.ipynb` contains updated code, calls `sync_notebook_pair` again, and asserts return `"unchanged"`.
- `test_updated_ipynb_regenerates_py_and_outputs`: after initial sync, updates `.ipynb` on disk (new cell output + new code), calls `sync_notebook_pair`, asserts return `"ipynb_to_py"`, and asserts `.py` and `.outputs.md` reflect the new `.ipynb`.
- `test_simultaneous_change_returns_conflict_without_clobbering`: after initial sync, modifies both `.ipynb` and `.py`, calls `sync_notebook_pair`, asserts return `"conflict"`, and asserts neither file was overwritten.
- `test_watch_directory_once_processes_all_ipynb_files`: places two `.ipynb` files in a temp dir, runs `watch_directory(tmp_path, once=True)`, and asserts both `.py` and `.outputs.md` pairs are generated.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/test_nb_sync.py -v`
Expected: FAIL with `ImportError` / `AttributeError` for `sync_notebook_pair` / `watch_directory`.

- [ ] **Step 3: Implement `load_state`, `save_state`, `sync_notebook_pair`, and `watch_directory` in `notebooks/nb_sync.py`**

Implement in `notebooks/nb_sync.py`:
- State file `.nb_sync_state.json` structure: `{"notebooks": {"<stem>": {"remote_path": str | None, "ipynb_sha256": str | None, "py_sha256": str | None}}}`. Atomic write via temp file + `os.replace`.
- `sync_notebook_pair(ipynb_path: Path, state_path: Path, force_direction: str | None = None) -> str`:
  - Compute current SHA-256 of `<stem>.ipynb` and `<stem>.py` (if `<stem>.py` exists).
  - If `force_direction == "ipynb_to_py"`, always regenerate `<stem>.py` and `<stem>.outputs.md` and update hashes in state.
  - Otherwise compare against recorded hashes in `state["notebooks"][stem]`:
    - If `.py` doesn't exist or (only `.ipynb` changed): generate `<stem>.py` and `<stem>.outputs.md`, update both hashes in state, return `"ipynb_to_py"`.
    - If only `.py` changed: parse `<stem>.py` with `base_nb` from `<stem>.ipynb`, write updated `<stem>.ipynb` atomically, refresh `<stem>.outputs.md`, update both hashes in state, return `"py_to_ipynb"`.
    - If both changed since last recorded hashes: return `"conflict"` without writing either file.
    - If neither changed: return `"unchanged"`.
- `watch_directory(remote_dir: Path, interval: float = 0.5, once: bool = False) -> dict[str, int]`:
  - Ensure `remote_dir` exists; loop `sorted(remote_dir.glob("*.ipynb"))`, calling `sync_notebook_pair` and printing concise timestamped status lines on non-`"unchanged"` actions (and clear warning on `"conflict"`). Exit cleanly on `once=True` or `KeyboardInterrupt`.

- [ ] **Step 4: Run tests to verify Task 2 passes**

Run: `python3 -m unittest tests/test_nb_sync.py -v`
Expected: PASS (all tests in `TestNotebookCodec` and `TestLocalWatcherSync`).

- [ ] **Step 5: Commit**

```bash
git add notebooks/nb_sync.py tests/test_nb_sync.py
git commit -m "feat(notebooks): add hash-guarded local watcher and sync state"
```

---

### Task 3: `rclone` CLI Commands (`list`, `pull`, `push`, `watch`)

**Files:**
- Modify: `notebooks/nb_sync.py`
- Test: `tests/test_nb_sync.py`

**Interfaces:**
- Consumes: `load_state`, `save_state`, `sync_notebook_pair`, `watch_directory` from Task 2.
- Produces:
  - `DEFAULT_REMOTE_DIRS = ("gdrive:Data Science/notebooks", "gdrive:Colab Notebooks")`
  - `list_remote_notebooks(runner=subprocess.run) -> list[dict[str, str]]`
  - `pull_notebook(name_or_path: str, remote_dir: Path, runner=subprocess.run) -> Path`
  - `push_notebook(name: str, remote_dir: Path, runner=subprocess.run) -> str`
  - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Write failing tests for `list`, `pull`, `push`, and `main` CLI**

In `tests/test_nb_sync.py`, add `TestRcloneCli(unittest.TestCase)` using fake `runner` callables:
- `test_list_remote_notebooks_parses_rclone_lsjson`: mocks `rclone lsjson` for both default Drive folders and verifies returned list contains `remote_path`, `name`, `size`, `mod_time`, `mime_type`.
- `test_pull_extensionless_and_suffixed_notebooks`:
  - Pulling `"tempipynb"` resolves via `rclone lsjson` to `"gdrive:Data Science/notebooks/tempipynb"`, copies it to `remote_dir / "tempipynb.ipynb"`, generates `tempipynb.py` and `tempipynb.outputs.md`, and stores `"remote_path": "gdrive:Data Science/notebooks/tempipynb"` in `.nb_sync_state.json`.
  - Pulling `"gdrive:Colab Notebooks/Untitled0.ipynb"` writes `remote_dir / "Untitled0.ipynb"`, generates `Untitled0.py` + `Untitled0.outputs.md`, and records `"remote_path": "gdrive:Colab Notebooks/Untitled0.ipynb"`.
- `test_push_syncs_pending_py_edits_then_uploads_to_exact_remote_path`: edits `tempipynb.py`, calls `push_notebook("tempipynb", remote_dir, runner=fake_runner)`, asserts `.ipynb` was updated with the `.py` edit BEFORE `rclone copyto` was invoked with `(str(remote_dir / "tempipynb.ipynb"), "gdrive:Data Science/notebooks/tempipynb")`.
- `test_push_raises_when_remote_path_unknown`: calling `push_notebook("unknown", remote_dir)` without a tracked remote path (or explicit `--remote`) raises `ValueError`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/test_nb_sync.py -v`
Expected: FAIL with `ImportError` / `AttributeError` for `list_remote_notebooks`, `pull_notebook`, `push_notebook`.

- [ ] **Step 3: Implement `list_remote_notebooks`, `pull_notebook`, `push_notebook`, and `main` in `notebooks/nb_sync.py`**

Implement in `notebooks/nb_sync.py`:
- `list_remote_notebooks`: runs `rclone lsjson <dir>` on each `DEFAULT_REMOTE_DIRS` entry (filtering `not entry["IsDir"]` and `entry["Name"].endswith(".ipynb") or entry.get("MimeType") == "application/vnd.google.colaboratory"`).
- `pull_notebook(name_or_path: str, remote_dir: Path, runner=subprocess.run) -> Path`:
  - If `":"` in `name_or_path`, use as exact `remote_path`; else look up matching entry in `list_remote_notebooks(runner)` by exact name or stem.
  - Derive local stem: strip trailing `.ipynb` if present (`Path(remote_path).name`, removing `.ipynb` suffix).
  - Run `rclone copyto <remote_path> <remote_dir>/<stem>.ipynb` (via temp file + `os.replace` so partial downloads don't trigger corrupt reads).
  - Record `remote_path` in `.nb_sync_state.json` and call `sync_notebook_pair(ipynb_path, state_path, force_direction="ipynb_to_py")` (writing `<stem>.py` and `<stem>.outputs.md` even on re-pull).
- `push_notebook(name: str, remote_dir: Path, runner=subprocess.run, remote_path: str | None = None) -> str`:
  - Normalize `name` (strip `.ipynb`/`.py` suffix if given).
  - Resolve `remote_path` from argument or `.nb_sync_state.json` (raise `ValueError` if missing).
  - Run `sync_notebook_pair` first; if `"conflict"`, raise `RuntimeError` rather than pushing conflicting state.
  - Run `rclone copyto <remote_dir>/<stem>.ipynb <remote_path>`.
- `main(argv: list[str] | None = None) -> int`:
  - `argparse` subcommands: `list`, `pull <target>`, `push <name> [--remote <path>]`, `watch [--interval 0.5] [--once]`, with `--dir` defaulting to `notebooks/remote`.

- [ ] **Step 4: Run tests to verify Task 3 passes**

Run: `python3 -m unittest tests/test_nb_sync.py -v`
Expected: PASS (all tests in `tests/test_nb_sync.py`).

- [ ] **Step 5: Commit**

```bash
git add notebooks/nb_sync.py tests/test_nb_sync.py
git commit -m "feat(notebooks): add rclone list, pull, push, and watch CLI"
```

---

### Task 4: Agent Guardrails (`AGENTS.md`, `.gitignore`) & End-to-End Smoke Verification

**Files:**
- Create: `AGENTS.md`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: `notebooks/nb_sync.py` CLI from Task 3.

- [ ] **Step 1: Add `notebooks/remote/` to `.gitignore`**

Append `notebooks/remote/` under `# Data & logs` (or a `# Notebooks` section) in `.gitignore`.

- [ ] **Step 2: Create `AGENTS.md` at repo root**

Document clearly for any AI agent working in this repository:
- Never read or edit `*.ipynb` files directly with `read_file`, `edit_file`, or `write_file`.
- Use `python3 notebooks/nb_sync.py list` / `pull <name>` / `push <name>` / `watch` to sync Colab notebooks into `notebooks/remote/`.
- Read and edit `notebooks/remote/<name>.py`, and read `notebooks/remote/<name>.outputs.md` (and any linked PNGs in `notebooks/remote/<name>_assets/`) for Colab execution outputs and tracebacks.
- If `watch` is not running, run `python3 notebooks/nb_sync.py push <name>` (which syncs `<name>.py` -> `<name>.ipynb` automatically before uploading) or sync locally.

- [ ] **Step 3: Run full test suite and CLI smoke test**

Run:
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 notebooks/nb_sync.py --help
python3 notebooks/nb_sync.py list
```
Expected: All unit tests pass, `--help` prints all 4 subcommands (`list`, `pull`, `push`, `watch`), and `list` displays the Colab notebooks on `gdrive:`.

- [ ] **Step 4: Commit**

```bash
git add AGENTS.md .gitignore
git commit -m "docs: add AGENTS.md notebook workflow rule and ignore notebooks/remote"
```
