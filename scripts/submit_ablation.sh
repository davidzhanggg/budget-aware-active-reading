#!/bin/bash
# Submit three GRPO ablation jobs with different efficiency_weight values.
# Run with: bash submit_ablation.sh

for EW in 0.02 0.05 0.1; do
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=grpo_ew${EW}
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/grpo_ew${EW}_%j.out

source ~/llm_env/bin/activate
mkdir -p ~/logs
cd ~

export PYTORCH_ALLOC_CONF=expandable_segments:True

python -u grpo_training.py \
    --sft_model_path ./active-reader-adapters \
    --data_path ./hotpot_train_v1.1.json \
    --output_dir ./grpo-checkpoints-ew${EW} \
    --adapter_dir ./grpo-adapters-ew${EW} \
    --max_samples 5000 \
    --num_generations 4 \
    --epochs 1 \
    --batch_size 1 \
    --grad_accum 4 \
    --lr 1e-6 \
    --beta 0 \
    --max_completion_length 512 \
    --efficiency_weight ${EW} \
    --push_to_hub s2277161/active-reader-grpo-ew${EW}
EOF
    echo "Submitted job for efficiency_weight=${EW}"
done
