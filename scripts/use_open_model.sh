#!/bin/bash
# Run baselines with an open (non-gated) model

# Options for open models:
# 1. TinyLlama (1.1B) - Fast, smaller performance
# 2. Phi-2 (2.7B) - Good performance, small size
# 3. Mistral-7B-Instruct - Similar to Llama-3, open

echo "=========================================="
echo "Running Baselines with Open Model"
echo "=========================================="
echo ""
echo "Available open models:"
echo "  1. TinyLlama-1.1B (fastest, lower quality)"
echo "  2. microsoft/phi-2 (good balance)"
echo "  3. mistralai/Mistral-7B-Instruct-v0.2 (best quality)"
echo ""

# Default to Phi-2 (good balance)
MODEL_NAME="${MODEL_NAME:-microsoft/phi-2}"

echo "Using model: $MODEL_NAME"
echo ""

# Export and run
export MODEL_NAME
bash baselines/run_all_baselines.sh --test
