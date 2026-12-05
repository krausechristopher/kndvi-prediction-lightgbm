#!/usr/bin/bash
#SBATCH --job-name=kamay_kndvi_climatology
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=9
#SBATCH --mem=64G
 
# ---------------------------------------------------------------------------
# Entry point for the kNDVI prediction challenge. Produces results/solution.npz.
#
# Works both as a bare `./run.sh` and via `sbatch run.sh`:
#   * cd's to $SLURM_SUBMIT_DIR when submitted with sbatch, else to the script's
#     own directory, so it always runs from the project root.
#   * Data path defaults to ./data; override with the
#     KNDVI_DATA_DIR environment variable for local development.
#   * Uses `srun` only when inside a Slurm allocation ($SLURM_JOB_ID set).
#
# Idempotent: safe to re-run. Installing uv and syncing the pinned environment
# are no-ops when already present; --no-dev keeps the graded run to the runtime
# dependencies (numpy, tomlkit, lightgbm, scikit-learn).
# ---------------------------------------------------------------------------
 
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
 
# --- 1. Ensure uv is available (install only if missing) -------------------
# On the cluster uv normally lives in ~/.local/bin; add it to PATH up front so
# an existing install is found before we consider installing.
export PATH="$HOME/.local/bin:$HOME/.uv/bin:$PATH"
 
if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found -- installing to ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh
    export PATH="$HOME/.local/bin:$PATH"
fi
 
# Hard fail if uv is still unavailable: never proceed with a broken environment.
if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is not available after installation attempt." >&2
    exit 1
fi
echo "using uv: $(command -v uv) ($(uv --version))"
 
# --- 2. Sync the pinned environment from uv.lock ---------------------------
# --frozen: fail rather than silently re-resolving if lockfile and pyproject
# disagree, guaranteeing the exact pinned versions are used.
# --no-dev: install only runtime deps (numpy, tomlkit, lightgbm, scikit-learn);
# the analysis-only dev group (matplotlib, shap, numba) is not needed to produce
# the solution and stays out of the graded run.
uv sync --frozen --no-dev
 
# --- 3. Resolve the data directory -----------------------------------------
# Default to the cluster data path so a bare `./run.sh` on SC finds the data too.
# Override with KNDVI_DATA_DIR (e.g. the local VM path) for development.
DATA_DIR="${KNDVI_DATA_DIR:-./data}"
echo "data dir: $DATA_DIR"
 
# --- 4. Run the analysis ---------------------------------------------------
# Use srun only when inside a Slurm allocation; otherwise run directly so a
# bare ./run.sh works on a login node or in an interactive session.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    srun uv run --no-dev code/train.py "$DATA_DIR"
else
    uv run --no-dev code/train.py "$DATA_DIR"
fi