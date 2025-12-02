#!/bin/bash
#SBATCH --job-name=eval_lora_det_all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/eval_lora_det_all.%j.out
#SBATCH --error=logs/eval_lora_det_all.%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate transtic
cd /WAVE/users2/unix/wkong/compress396/lora

CONFIGS=(
  config/eval/eval_lora_det_q1.yaml
  config/eval/eval_lora_det_q2.yaml
  config/eval/eval_lora_det_q3.yaml
  config/eval/eval_lora_det_q4.yaml
)

for cfg in "${CONFIGS[@]}"; do
  echo ">>> Evaluating ${cfg}"
  python -u examples/detection.py --config "$cfg" -T
  echo "<<< Done ${cfg}"
done
