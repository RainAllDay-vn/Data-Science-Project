# Colab Notebook Workflow

`google-colab-cli` (`colab`) and `notebooks/nb_sync.py` let you edit notebooks as plain Python, run them on Google Colab, and sync the executed `.ipynb` back into AI-readable files (`.py`, `.outputs.md`, and `*_assets/`).

## 1. One-Time Authentication

Run a read-only `colab` command in an interactive terminal to authorize your Google account:

```bash
colab sessions
```

> **Note on Linux keyring:** `colab` caches its OAuth token in the OS keyring. If the desktop keyring is locked (e.g., in a headless/SSH session), unlock it first or configure Application Default Credentials (`--auth adc`) with `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`.

## 2. Pull / Edit / Sync Drive Notebooks

```bash
# List notebooks on Google Drive
python3 notebooks/nb_sync.py list

# Pull a notebook into notebooks/remote/ and generate <name>.py + <name>.outputs.md
python3 notebooks/nb_sync.py pull eda

# Keep local <name>.py <-> <name>.ipynb in sync
python3 notebooks/nb_sync.py sync eda
python3 notebooks/nb_sync.py watch
```

## 3. Run a Notebook on Colab and Sync Outputs Back

```bash
# Sync pending .py edits -> run on a fresh Colab runtime -> replace .ipynb with outputs -> regenerate .py + .outputs.md
python3 notebooks/nb_sync.py run eda --gpu T4

# Also mount Google Drive, reuse/keep a named session, or push back to Drive
python3 notebooks/nb_sync.py run eda -s dev --drivemount --keep --timeout 0 --push

# Or run a notebook directly by path (e.g. notebooks/my_exp.ipynb or a percent-format .py with `# %%` cells)
python3 notebooks/nb_sync.py run notebooks/my_exp.ipynb --gpu T4
```

What `nb_sync.py run` produces next to the `.ipynb`:
- `<name>.ipynb`: Executed notebook returned from Colab (with cell outputs)
- `<name>.py`: Editable percent-format script (`# %% [code id=...]`)
- `<name>.outputs.md`: Truncated, ANSI-clean Markdown of stdout/stderr/errors and image links
- `<name>_assets/`: Extracted PNG/JPEG plots referenced by `<name>.outputs.md`

## 4. Plain Helper `.py` Scripts

For standalone scripts without `# %%` cells (such as `notebooks/archived/colab_setup.py`), use `colab run` directly:

```bash
colab run notebooks/archived/colab_setup.py
```
