#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

VENV_PY="$REPO_ROOT/.venv/bin/python"
JUPYTER_BIN="$REPO_ROOT/.venv/bin/jupyter"
NOTEBOOK_DIR="$REPO_ROOT/notebooks/eda"
NOTEBOOK_PY="$NOTEBOOK_DIR/eda.py"
NOTEBOOK_IPYNB="$NOTEBOOK_DIR/eda.ipynb"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'EOF'
Usage: scripts/launch_eda.sh [--no-watch] [JUPYTER_LAB_ARGS...]

Syncs notebooks/eda/eda.py -> eda.ipynb (+ eda.pdf), starts notebooks/nb_sync.py watch
in the background (unless --no-watch is passed), and launches JupyterLab opening
notebooks/eda/eda.ipynb.

Examples:
  ./scripts/launch_eda.sh
  ./scripts/launch_eda.sh --no-browser --port 8889
  ./scripts/launch_eda.sh --no-browser --ip=0.0.0.0
EOF
    exit 0
fi

if [[ ! -x "$JUPYTER_BIN" ]]; then
    echo "Error: Jupyter binary not found at $JUPYTER_BIN (run: .venv/bin/python -m pip install jupyterlab)" >&2
    exit 1
fi

ENABLE_WATCH=1
JUPYTER_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--no-watch" ]]; then
        ENABLE_WATCH=0
    else
        JUPYTER_ARGS+=("$arg")
    fi
done

# Strict RAM cap + heap trimming for the JupyterLab kernel and its children:
# EDA_MAX_RAM_MB feeds eda_helpers.memory (default 1,536 MB); MALLOC_TRIM_THRESHOLD_
# (128 MiB, in KiB) makes glibc return freed arenas to the OS instead of hoarding them.
export EDA_MAX_RAM_MB="${EDA_MAX_RAM_MB:-1536}"
export MALLOC_TRIM_THRESHOLD_=131072

"$VENV_PY" "$REPO_ROOT/notebooks/nb_sync.py" sync "$NOTEBOOK_PY"

WATCH_PID=""
cleanup() {
    if [[ -n "$WATCH_PID" ]] && kill -0 "$WATCH_PID" 2>/dev/null; then
        kill "$WATCH_PID" 2>/dev/null || true
        wait "$WATCH_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [[ "$ENABLE_WATCH" -eq 1 ]]; then
    "$VENV_PY" "$REPO_ROOT/notebooks/nb_sync.py" watch --dir "$NOTEBOOK_DIR" &
    WATCH_PID=$!
fi

"$JUPYTER_BIN" lab "$NOTEBOOK_IPYNB" "${JUPYTER_ARGS[@]}"
