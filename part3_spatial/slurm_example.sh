#!/bin/bash
# =============================================================================
# Running Part III under SLURM (e.g. Berzelius). Two options; pick one.
#
# Option A (simplest): one job that takes N GPUs on one node and lets the launcher
# start one worker per GPU. Submit it several times to use several nodes: all jobs
# share OUTPUT_ROOT on the cluster filesystem and split the work via claim files.
#
#   sbatch slurm_example.sh
#
# Option B: a job array of single-GPU workers, e.g. 16 of them:
#
#   sbatch --array=0-15 --gpus 1 --wrap "python -m part3.worker --config config.yaml --device cuda:0"
#
# Every worker skips finished and running tasks, so jobs can be resubmitted freely
# after a time limit or a crash.
# =============================================================================
#SBATCH -J part3_spatial
#SBATCH --gpus 4                 # any number
#SBATCH -t 1-00:00:00
#SBATCH --output logs/%j_part3.out

set -e
cd "$SLURM_SUBMIT_DIR"           # the folder that contains run.py
mkdir -p logs

# Activate your environment here, e.g.:
# source ~/miniconda3/bin/activate weak_prior

python run.py make-masks
python run.py run --gpus all --poll 300
