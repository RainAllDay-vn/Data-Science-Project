# Colab Notebook Workflow

`notebooks/nb_sync.py` lets you edit notebooks as plain Python, run them on a Colab VM over SSH (`ssh colab`), and sync the executed `.ipynb` back into AI-readable files (`.py`, `.outputs.md`, and `*_assets/`).

## 1. Pull / Edit / Sync Drive Notebooks

Each notebook lives as a flat set of files in `notebooks/eda/` (`<name>.ipynb`, `<name>.py`, `<name>.outputs.md`, `<name>.pdf`, plus `<name>_assets/` when a notebook has plot outputs).

```bash
# List notebooks on Google Drive
python3 notebooks/nb_sync.py list

# Pull a notebook into notebooks/eda/ and generate <name>.py + <name>.outputs.md + <name>.pdf
python3 notebooks/nb_sync.py pull eda

# Keep local <name>.py <-> <name>.ipynb in sync
python3 notebooks/nb_sync.py sync notebooks/eda/eda.py
python3 notebooks/nb_sync.py watch --dir notebooks/eda
```

## 2. Run a Notebook on the Colab VM via Tailscale SSH and Sync Outputs Back

The Colab VM joins the Tailscale network with node name `colab` (reachable via `ssh colab` or its Tailscale MagicDNS hostname). Check `tailscale status` if you need to verify the node is online:

```bash
# 1. Sync pending .py edits into .ipynb
python3 notebooks/nb_sync.py sync notebooks/<name>/<name>.py --prefer py

# 2. Copy to Colab VM, execute, and copy executed .ipynb back
scp notebooks/<name>/<name>.ipynb colab:/content/<name>.ipynb
ssh colab "jupyter nbconvert --to notebook --execute --inplace /content/<name>.ipynb"
scp colab:/content/<name>.ipynb notebooks/<name>/<name>.ipynb

# 3. Regenerate .py, .outputs.md, and *_assets/ from the executed .ipynb
python3 notebooks/nb_sync.py sync notebooks/<name>/<name>.py --prefer ipynb

# 4. Optionally push the updated notebook back to Google Drive
python3 notebooks/nb_sync.py push notebooks/<name>/<name>.py
```

What `nb_sync.py sync` produces next to the `.ipynb`:
- `<name>.ipynb`: Executed notebook returned from the Colab VM (with cell outputs)
- `<name>.py`: Editable percent-format script (`# %% [code id=...]`)
- `<name>.outputs.md`: Truncated, ANSI-clean Markdown of stdout/stderr/errors and image links
- `<name>_assets/`: Extracted PNG/JPEG plots referenced by `<name>.outputs.md`
- `<name>.pdf`: PDF snapshot of the executed notebook (see below)

## 3. PDF Snapshots

Every `sync`/`pull`/`push`/`watch` pass that changes `.ipynb` or `.py` also (re)generates `<name>.pdf` next to the notebook. No-op syncs skip PDF regeneration, so `watch` loops stay fast. PDF conversion uses `nbconvert --to pdf` (LaTeX/xelatex); if that fails and `google-chrome` is on PATH, it falls back to HTML + headless-Chrome printing. Intermediates (`.tex`, `.aux`, `.html`) are built in a temp directory, never beside the notebook.

```bash
# Force a PDF (re)export after ensuring the .ipynb is synced
python3 notebooks/nb_sync.py pdf eda

# Skip PDF generation entirely
python3 notebooks/nb_sync.py sync eda --no-pdf
python3 notebooks/nb_sync.py pull eda --no-pdf
```

The converter Python is discovered lazily: `sys.executable` if it has `nbconvert`, else `.venv/bin/python`; if neither has `nbconvert`, install it (`.venv/bin/pip install nbconvert`) plus a LaTeX toolchain or Chrome.

## 4. Standalone Helper `.py` Scripts

For standalone scripts without `# %%` cells (such as archived utilities in `notebooks/archived/`), copy and run them directly on the Colab VM over `ssh colab`:

```bash
scp notebooks/archived/<script>.py colab:/content/<script>.py
ssh colab "python3 /content/<script>.py"
```
