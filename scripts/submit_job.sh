#!/bin/bash

# Job name
#SBATCH --job-name=csc5601_qqp

# Allocation account
#SBATCH --account=undergrad_research

# Slurm log files live separately from experiment directories.
# %x = job name, %j = job ID (e.g. csc5601_imdb_12345.out)
#SBATCH --output=slurm_logs/%x_%j.out

# Error log files live separately from experiment directories.
# %x = job name, %j = job ID (e.g. csc5601_imdb_12345.err)
#SBATCH --error=slurm_logs/%x_%j.err

# Time limit (DD-HH:MM)
#SBATCH --time=2-0:0

# Partition to submit to (teaching GPU partition)
#SBATCH --partition=teaching --gpus=1

# Number of CPU cores to use
#SBATCH --cpus-per-task=16 --tasks=1

# Memory per node
#SBATCH --mem=32G

mkdir -p results slurm_logs

# Launch experiment via dedicated worker
srun uv run python -u src/worker.py "$@"
