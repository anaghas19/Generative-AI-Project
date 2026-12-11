#!/bin/bash

#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=01:00:00

set -e
set -o pipefail

module load pytorch-conda
conda activate ~/envs/delta-env

export PROJECT_WORK=/work/hdd/bjop/$USER/art-of-alignment
export XDG_CACHE_HOME=/work/hdd/bjop/$USER/.cache
export HF_HOME=$XDG_CACHE_HOME/huggingface
export TORCH_HOME=$XDG_CACHE_HOME/torch
export MPLBACKEND=Agg

cd ~/Generative-AI-Project/eval_script

AESTHETIC="$1"
AESTHETIC_NAME="${AESTHETIC//_/ }"

PROMPTS="$PROJECT_WORK/data/evaluation/heldout_prompts.csv"
REFERENCE="$PROJECT_WORK/data/evaluation/data/reference"
LORA="$PROJECT_WORK/checkpoints/adapters_steps1200/$AESTHETIC/final"

IMAGES="$PROJECT_WORK/eval_ncsa1200/$AESTHETIC"
RESULTS="$PROJECT_WORK/eval_results_ncsa1200/$AESTHETIC"

mkdir -p "$(dirname "$IMAGES")"
mkdir -p "$(dirname "$RESULTS")"

test -f "$PROMPTS"
test -d "$REFERENCE"
test -d "$LORA"

echo "Evaluating $AESTHETIC"
date
nvidia-smi

EXTRA_ARGS=()

if [ "$AESTHETIC" != "universal" ]; then
    EXTRA_ARGS+=(--only_aesthetic "$AESTHETIC_NAME")
fi

echo "STAGE 1: GENERATE"

python -u generate.py \
    --prompts "$PROMPTS" \
    --seeds 0 1 \
    --lora "$LORA" \
    --out "$IMAGES" \
    "${EXTRA_ARGS[@]}"

echo "STAGE 2: SCORE"

python -u score.py \
    --images "$IMAGES" \
    --reference_dir "$REFERENCE" \
    --out "$RESULTS"

echo "EVALUATION COMPLETE"
date
