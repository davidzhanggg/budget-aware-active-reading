#!/bin/bash
# Master script to run all baseline models sequentially
#
# Usage:
#   bash baselines/run_all_baselines.sh [--test]
#
# Options:
#   --test    Run with only 10 questions for quick testing

set -e  # Exit on error

echo "=========================================="
echo "Running All Baseline Models"
echo "=========================================="

# Configuration
GOLD_FILE="${GOLD_FILE:-data/hotpotqa_dev_distractor.json}"
CHUNK_FILE="${CHUNK_FILE:-data/chunks_paragraph.json}"
RESULTS_DIR="${RESULTS_DIR:-results}"
MODEL_NAME="${MODEL_NAME:-meta-llama/Meta-Llama-3-8B-Instruct}"
MAX_QUESTIONS=""

# Parse arguments
if [[ "$1" == "--test" ]]; then
    echo "TEST MODE: Running with only 10 questions"
    MAX_QUESTIONS="--max_questions 10"
fi

echo "Configuration:"
echo "  Gold file: $GOLD_FILE"
echo "  Chunk file: $CHUNK_FILE"
echo "  Results dir: $RESULTS_DIR"
echo "  Model: $MODEL_NAME"
echo ""

# Create results directory
mkdir -p "$RESULTS_DIR"

# Check if required files exist
if [ ! -f "$GOLD_FILE" ]; then
    echo "Error: Gold file not found: $GOLD_FILE"
    echo "Please set GOLD_FILE environment variable or place file at default location"
    exit 1
fi

if [ ! -f "$CHUNK_FILE" ]; then
    echo "Error: Chunk file not found: $CHUNK_FILE"
    echo "Please run preprocess_chunk_mapping.py first or set CHUNK_FILE environment variable"
    exit 1
fi

# ========================================
# 1. Random Baseline (Lower Bound)
# ========================================
echo ""
echo "=========================================="
echo "1/3: Running Random Baseline (K=2)"
echo "=========================================="

python baselines/run_random.py \
    --gold_file "$GOLD_FILE" \
    --chunk_file "$CHUNK_FILE" \
    --output "$RESULTS_DIR/baseline_random_k2.json" \
    --k 2 \
    --model_name "$MODEL_NAME" \
    --seed 42 \
    $MAX_QUESTIONS

echo "✓ Random baseline complete"

# ========================================
# 2. RAG Baseline (Competitor)
# ========================================
echo ""
echo "=========================================="
echo "2/3: Running Standard RAG Baseline (K=2)"
echo "=========================================="

python baselines/run_standard_rag.py \
    --gold_file "$GOLD_FILE" \
    --chunk_file "$CHUNK_FILE" \
    --output "$RESULTS_DIR/baseline_rag_top2.json" \
    --k 2 \
    --model_name "$MODEL_NAME" \
    $MAX_QUESTIONS

echo "✓ RAG baseline complete"

# ========================================
# 3. Full Context Baseline (Upper Bound)
# ========================================
echo ""
echo "=========================================="
echo "3/3: Running Full Context Baseline"
echo "=========================================="

python baselines/run_full_context.py \
    --gold_file "$GOLD_FILE" \
    --chunk_file "$CHUNK_FILE" \
    --output "$RESULTS_DIR/baseline_full_context.json" \
    --model_name "$MODEL_NAME" \
    $MAX_QUESTIONS

echo "✓ Full context baseline complete"

# ========================================
# 4. Validate all outputs
# ========================================
echo ""
echo "=========================================="
echo "Validating Baseline Outputs"
echo "=========================================="

for baseline in "baseline_random_k2" "baseline_rag_top2" "baseline_full_context"; do
    echo ""
    echo "Validating $baseline..."
    python validate_predictions.py \
        "$RESULTS_DIR/${baseline}.json" \
        "$GOLD_FILE" \
        || echo "Warning: Validation failed for $baseline"
done

# ========================================
# 5. Generate comparison plots
# ========================================
echo ""
echo "=========================================="
echo "Generating Comparison Plots"
echo "=========================================="

python baselines/plot_baselines.py \
    --gold_file "$GOLD_FILE" \
    --chunk_map "$CHUNK_FILE" \
    --results_dir "$RESULTS_DIR" \
    --output_dir "plots"

echo ""
echo "=========================================="
echo "ALL BASELINES COMPLETE!"
echo "=========================================="
echo "Results saved to: $RESULTS_DIR/"
echo "Plots saved to: plots/"
echo ""
echo "Next steps:"
echo "  1. Review plots/baseline_comparison.md for metrics"
echo "  2. Check plots/*.png for visualizations"
echo "  3. Compare your model against these baselines"
echo ""
