#!/bin/bash
#SBATCH -J weak_inpainting
#SBATCH --gpus 1
#SBATCH -t 08:00:00
#SBATCH --array=0-8
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=yifanlu@kth.se
#SBATCH --output /proj/berzelius-2024-331/users/x_yiflu/weak-diffusion-priors-inverse-problem/logs/%A_%a_inpainting.out
#SBATCH --error /proj/berzelius-2024-331/users/x_yiflu/weak-diffusion-priors-inverse-problem/logs/%A_%a_inpainting.err

set -e

PROJECT=/proj/berzelius-2024-331/users/x_yiflu/weak-diffusion-priors-inverse-problem

DATA_ROOT=/home/x_yiflu/dataset/Datasets/data_paper

PYTHON=/proj/berzelius-2024-331/users/x_yiflu/.conda/envs/weak_prior/bin/python

cd "$PROJECT"

DATASETS=(celeba bedroom church)
MODELS=(celeba bedroom church)

DATASET=${DATASETS[$((SLURM_ARRAY_TASK_ID / 3))]}
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID % 3))]}

echo "======================================"
echo "Job ID:   $SLURM_JOB_ID"
echo "Array ID: $SLURM_ARRAY_TASK_ID"
echo "Dataset:  $DATASET"
echo "Prior:    $MODEL"
echo "Task:     inpainting"
echo "Start:    $(date)"
echo "======================================"

"$PYTHON" -u weak_recon.py \
    --gpu 0 \
    --task inpainting \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --data_path "$DATA_ROOT" \
    --start 0 \
    --end 100 \
    --seed 42 \
    --lr 0.02 \
    --iters 1000 \
    --optimizer AdamOnSphere \
    --early_stop holdout_simple \
    --early_stop_best_k 100 \
    --early_stop_ratio 0.9 \
    --save_path reproduction_results/ours

echo "Finished: $(date)"
