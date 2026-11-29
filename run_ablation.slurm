#!/bin/bash
#SBATCH -J weak_ablation
#SBATCH --gpus 1
#SBATCH -t 08:00:00
#SBATCH --array=0-15
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=yifanlu@kth.se
#SBATCH --output /proj/berzelius-2024-331/users/x_yiflu/weak-diffusion-priors-inverse-problem/logs/%A_%a_ablation.out
#SBATCH --error /proj/berzelius-2024-331/users/x_yiflu/weak-diffusion-priors-inverse-problem/logs/%A_%a_ablation.err

set -e

PROJECT=/proj/berzelius-2024-331/users/x_yiflu/weak-diffusion-priors-inverse-problem

DATA_ROOT=/home/x_yiflu/dataset/Datasets/data_paper

PYTHON=/proj/berzelius-2024-331/users/x_yiflu/.conda/envs/weak_prior/bin/python

cd "$PROJECT"

TASKS=(inpainting gaussian)
DATASETS=(bedroom church)
OPTIMIZERS=(Adam AdamOnSphere)
EARLY_STOPS=(variance holdout_simple)

ID=$SLURM_ARRAY_TASK_ID

TASK=${TASKS[$((ID / 8))]}
DATASET=${DATASETS[$((ID / 4 % 2))]}
OPTIMIZER=${OPTIMIZERS[$((ID / 2 % 2))]}
EARLY_STOP=${EARLY_STOPS[$((ID % 2))]}

MODEL=$DATASET

if [ "$TASK" = "inpainting" ]; then
    RATIO=0.9
else
    RATIO=0.8
fi

if [ "$OPTIMIZER" = "Adam" ]; then
    OPT_NAME=adam
else
    OPT_NAME=adamsphere
fi

if [ "$EARLY_STOP" = "variance" ]; then
    ES_NAME=variance
else
    ES_NAME=holdout
fi

SAVE_PATH="reproduction_results/ablation/${OPT_NAME}_${ES_NAME}"

echo "======================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Array ID:     $ID"
echo "Table:        5"
echo "Task:         $TASK"
echo "Dataset:      $DATASET"
echo "Prior:        $MODEL"
echo "Optimizer:    $OPTIMIZER"
echo "Early Stop:   $EARLY_STOP"
echo "Train Ratio:  $RATIO"
echo "Save Path:    $SAVE_PATH"
echo "Start:        $(date)"
echo "======================================"

"$PYTHON" -u weak_recon.py \
    --gpu 0 \
    --task "$TASK" \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --data_path "$DATA_ROOT" \
    --start 0 \
    --end 50 \
    --seed 42 \
    --lr 0.02 \
    --iters 1000 \
    --optimizer "$OPTIMIZER" \
    --early_stop "$EARLY_STOP" \
    --early_stop_best_k 100 \
    --early_stop_ratio "$RATIO" \
    --save_path "$SAVE_PATH"

echo "Finished: $(date)"
