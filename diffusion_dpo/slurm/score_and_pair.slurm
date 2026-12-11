#!/bin/bash

#SBATCH --job-name=score-pair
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

cd ~/Generative-AI-Project

export PROJECT_WORK=/work/hdd/bjop/$USER/art-of-alignment
export XDG_CACHE_HOME=/work/hdd/bjop/$USER/.cache
export HF_HOME=$XDG_CACHE_HOME/huggingface
export TORCH_HOME=$XDG_CACHE_HOME/torch
export MPLBACKEND=Agg

CANDIDATES="$PROJECT_WORK/data/candidates/full"
SCORES="$PROJECT_WORK/data/scores"
PREFERENCES="$PROJECT_WORK/data/preferences/full"

mkdir -p "$SCORES" "$PREFERENCES"

echo "======================================"
echo "STAGE 1: VERIFY GENERATED IMAGES"
echo "======================================"

date

for aesthetic in dreamcore clean_girl dark_cottagecore sunkissed cyberpunk; do

    count=$(find "$CANDIDATES/$aesthetic" -name "*.png" | wc -l)

    echo "$aesthetic: $count images"

    if [ "$count" -ne 2400 ]; then
        echo "ERROR: Expected 2400 images"
        exit 1
    fi

done

echo "======================================"
echo "STAGE 2: SCORE ALL IMAGES"
echo "======================================"

date

python -u diffusion_dpo/score_candidates.py \
    --candidates "$CANDIDATES" \
    --heads reward_full/heads.pt \
    --out "$SCORES/full_scores.csv" \
    --batch_size 32

echo "======================================"
echo "STAGE 3: BUILD TOP-BOTTOM PAIRS"
echo "======================================"

date

python -u diffusion_dpo/build_pairs.py \
    --scores "$SCORES/full_scores.csv" \
    --out "$PREFERENCES" \
    --strategy top_bottom \
    --min_gap 0

echo "======================================"
echo "STAGE 4: ANALYZE REWARD DISTRIBUTIONS"
echo "======================================"

date

python -u diffusion_dpo/analyze_rewards.py \
    --scores "$SCORES/full_scores.csv" \
    --out "$SCORES/analysis"

echo "======================================"
echo "PIPELINE COMPLETE"
echo "======================================"

date
