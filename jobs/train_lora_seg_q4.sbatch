#!/bin/bash
#SBATCH --job-name=train_lora_seg_q4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/train_lora_seg_q4.%j.out
#SBATCH --error=logs/train_lora_seg_q4.%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate transtic
cd /WAVE/users2/unix/wkong/compress396/lora
python -u examples/segmentation.py --config config/train/train_lora_seg_q4.yaml
