#!/usr/bin/env bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -p general
#SBATCH --job-name=v12-full64-submit
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v12-full64-submit-%j.log

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the project directory}"
cd "$PROJECT_DIR"
BATCH=${1:?Usage: sbatch submit_batch_slurm.sh base_01|base_03|base_04a|base_04b|topup}
.venv/bin/python submit_ibm_batch.py --batch "$BATCH"

