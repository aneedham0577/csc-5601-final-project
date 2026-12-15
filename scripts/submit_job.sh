#!/bin/bash

# Job name
#SBATCH --job-name=csc5601_genre

# Allocation account (MSOE teaching cluster examples: students, ai_club, sdp)
#SBATCH --account=students

# Slurm log files live separately from experiment directories.
# %x = job name, %j = job ID
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

# Time limit (DD-HH:MM)
#SBATCH --time=1-0:0

# Partition to submit to (teaching GPU partition)
#SBATCH --partition=teaching --gpus=1

# Number of CPU cores to use
#SBATCH --cpus-per-task=16 --tasks=1

# Memory per node
#SBATCH --mem=32G

mkdir -p results slurm_logs

# Default: full LogReg vs Transformer comparison.
# Examples:
#   sbatch scripts/submit_job.sh
#   sbatch scripts/submit_job.sh -- --skip-baseline --epochs 30 --results-dir ./results_transformer
if [[ -x .venv/bin/python ]]; then
  PYTHON=".venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
  PYTHON="uv run python"
else
  PYTHON="python3"
fi

srun $PYTHON -u src/worker.py --results-dir ./results "$@"
