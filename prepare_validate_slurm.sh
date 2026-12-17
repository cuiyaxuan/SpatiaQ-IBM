#!/usr/bin/env bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -p general
#SBATCH --job-name=v12-full64-prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v12-full64-prepare-%j.log

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the project directory}"
cd "$PROJECT_DIR"
mkdir -p prepared results logs
.venv/bin/python prepare_full.py
.venv/bin/python validate_full.py
.venv/bin/python -m pytest -q tests

