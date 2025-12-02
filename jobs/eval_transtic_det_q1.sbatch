#!/bin/bash
#SBATCH --job-name=eval_transtic_det_q1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_det_q1.%j.out
#SBATCH --error=logs/eval_det_q1.%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate transtic

cd /WAVE/users2/unix/wkong/compress396/lora

python examples/detection.py \
    --config config/eval/eval_transtic_det_1.yaml \
    --TEST
