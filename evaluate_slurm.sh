#!/usr/bin/env bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -p general
#SBATCH --job-name=v12-full64-eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/v12-full64-eval-%j.log

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the project directory}"
cd "$PROJECT_DIR"
.venv/bin/python evaluate_full.py

