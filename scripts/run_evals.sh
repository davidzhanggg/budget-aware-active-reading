#!/bin/sh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00 
#SBATCH --output=ablation_eval_%j.txt

cd /home/s2890878/mlpractical/mlp_coursework2 
source /home/s2890878/miniconda3/bin/activate mlp

export HF_TOKEN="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"

echo "Starting Inference Pipeline for JSONs..."

echo "Running Main Model (0.3)..."
python -u evaluate_ablation.py --peft_model "s2277161/active-reader-grpo-v1-5k" --output_file "eval_main_1k.json" --max_samples 1000

echo "Running 0.1 Penalty Model..."
python -u evaluate_ablation.py --peft_model "s2277161/active-reader-grpo-ew0.1" --output_file "eval_ew0.1_1k.json" --max_samples 1000

echo "Running 0.05 Penalty Model..."
python -u evaluate_ablation.py --peft_model "s2277161/active-reader-grpo-ew0.05" --output_file "eval_ew0.05_1k.json" --max_samples 1000

echo "Running 0.02 Penalty Model..."
python -u evaluate_ablation.py --peft_model "s2277161/active-reader-grpo-ew0.02" --output_file "eval_ew0.02_1k.json" --max_samples 1000

echo "All 4 JSON files successfully generated!"