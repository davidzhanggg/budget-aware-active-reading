#!/bin/bash
#SBATCH --job-name=active_reader_grpo
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out

source ~/llm_env/bin/activate
mkdir -p ~/logs
cd ~

export PYTORCH_ALLOC_CONF=expandable_segments:True

python -u grpo_training.py \
    --sft_model_path ./active-reader-adapters \
    --data_path ./hotpot_train_v1.1.json \
    --output_dir ./grpo-checkpoints \
    --adapter_dir ./grpo-adapters \
    --max_samples 10000 \
    --num_generations 4 \
    --epochs 1 \
    --batch_size 1 \
    --grad_accum 4 \
    --lr 1e-6 \
    --beta 0 \
    --max_completion_length 512 \
    --resume_from_checkpoint ./grpo-checkpoints/checkpoint-1100 \
    --push_to_hub s2277161/active-reader-grpo-v1