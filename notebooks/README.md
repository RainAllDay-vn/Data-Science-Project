# Colab Notebook Workflow

`notebooks/nb_sync.py` lets you edit notebooks as plain Python, run them on a Colab VM over SSH (`ssh colab`), and sync the executed `.ipynb` back into AI-readable files (`.py`, `.outputs.md`, and `*_assets/`).

## 1. Pull / Edit / Sync Drive Notebooks

```bash
# List notebooks on Google Drive
python3 notebooks/nb_sync.py list

# Pull a notebook into notebooks/remote/<name>/ and generate <name>.py + <name>.outputs.md
python3 notebooks/nb_sync.py pull eda --dir notebooks/remote/eda

# Keep local <name>.py <-> <name>.ipynb in sync
python3 notebooks/nb_sync.py sync notebooks/remote/eda/eda.py
python3 notebooks/nb_sync.py watch --dir notebooks/remote/eda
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
python3 notebooks/nb_sync.py push notebooks/remote/<name>/<name>.py
```

What `nb_sync.py sync` produces next to the `.ipynb`:
- `<name>.ipynb`: Executed notebook returned from the Colab VM (with cell outputs)
- `<name>.py`: Editable percent-format script (`# %% [code id=...]`)
- `<name>.outputs.md`: Truncated, ANSI-clean Markdown of stdout/stderr/errors and image links
- `<name>_assets/`: Extracted PNG/JPEG plots referenced by `<name>.outputs.md`

## 3. Standalone Helper `.py` Scripts

For standalone scripts without `# %%` cells (such as archived utilities in `notebooks/archived/`), copy and run them directly on the Colab VM over `ssh colab`:

```bash
scp notebooks/archived/<script>.py colab:/content/<script>.py
ssh colab "python3 /content/<script>.py"
```
