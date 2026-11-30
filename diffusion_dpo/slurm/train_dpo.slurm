#!/bin/bash

#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=04:00:00

set -e
set -o pipefail

module load pytorch-conda
conda activate ~/envs/delta-env

cd ~/Generative-AI-Project

export PROJECT_WORK=/work/hdd/bjop/$USER/art-of-alignment
export XDG_CACHE_HOME=/work/hdd/bjop/$USER/.cache
export HF_HOME=$XDG_CACHE_HOME/huggingface
export TORCH_HOME=$XDG_CACHE_HOME/torch

AESTHETIC="$1"

PREFERENCES="$PROJECT_WORK/data/preferences/full"
OUTPUT="$PROJECT_WORK/checkpoints/adapters_steps1200"

mkdir -p "$OUTPUT"

echo "Training adapter: $AESTHETIC"
date
nvidia-smi

python -u diffusion_dpo/train_dpo.py \
    --aesthetic "$AESTHETIC" \
    --preferences "$PREFERENCES" \
    --out "$OUTPUT" \
    --max_steps 1200 \
    --save_every 50 \
    --batch_size 1 \
    --grad_accum 4 \
    --lr 1e-5 \
    --beta 5000 \
    --rank 8 \
    --resolution 1024 \
    --seed 42

echo "TRAINING COMPLETE"
date