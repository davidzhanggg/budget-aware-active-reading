# Baseline Models for Budget-Aware Active Retrieval

This directory contains implementations of three baseline models that establish performance bounds for the budget-aware active reading task on HotpotQA.

## Overview

### 1. Full Context Baseline (Upper Bound)
**File:** `run_full_context.py`

Reads ALL available chunks for each question - the "passive reader" approach.

- **Purpose:** Establishes the maximum achievable accuracy (upper bound)
- **Strategy:** No chunk selection; feeds all 10 chunks to the model
- **Cost:** Maximum token usage (no budget awareness)
- **Expected Performance:** Highest F1 score, lowest token reduction rate

```bash
python baselines/run_full_context.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_file data/chunks_paragraph.json \
    --output results/baseline_full_context.json
```

### 2. Standard RAG Baseline (Competitor)
**File:** `run_standard_rag.py`

Traditional retrieval-augmented generation using BM25 for chunk selection.

- **Purpose:** Represents state-of-the-art retrieval-based QA
- **Strategy:** Select Top-K chunks using BM25 lexical similarity
- **Cost:** Moderate (K=2 by default)
- **Expected Performance:** Good F1 with reasonable token reduction

```bash
python baselines/run_standard_rag.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_file data/chunks_paragraph.json \
    --output results/baseline_rag_top2.json \
    --k 2
```

**Alternative:** Use TF-IDF instead of BM25:
```bash
python baselines/run_standard_rag.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_file data/chunks_paragraph.json \
    --output results/baseline_rag_tfidf.json \
    --use_tfidf
```

### 3. Random Selection Baseline (Lower Bound)
**File:** `run_random.py`

Randomly selects K chunks without any reasoning.

- **Purpose:** Establishes minimum expected performance (lower bound)
- **Strategy:** Random sampling of chunks
- **Cost:** Same as RAG baseline (K=2)
- **Expected Performance:** Lowest F1 score (proves smart retrieval helps)

```bash
python baselines/run_random.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_file data/chunks_paragraph.json \
    --output results/baseline_random_k2.json \
    --k 2 \
    --seed 42
```

## Visualization

**File:** `plot_baselines.py`

Evaluates all baseline results and generates comparison visualizations.

```bash
python baselines/plot_baselines.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_map data/chunks_paragraph.json \
    --results_dir results/ \
    --output_dir plots/
```

**Outputs:**
- `baseline_f1_comparison.png` - Bar chart of F1 scores
- `baseline_cost_accuracy.png` - Scatter plot showing cost-accuracy tradeoff
- `baseline_dual_axis.png` - Combined F1 and token usage comparison
- `baseline_comparison.md` - Markdown table of metrics
- `baseline_metrics.json` - Detailed metrics in JSON format

## Model Utilities

**File:** `model_utils.py`

Shared utilities for model loading and inference:

- `LlamaInferenceEngine`: Wrapper for Llama-3-8B with 4-bit quantization
- Supports both `unsloth` (optimized) and `transformers` (standard)
- Proper Llama-3-Instruct prompt formatting
- Token counting utilities

## Requirements

```bash
# Core dependencies
pip install torch transformers accelerate bitsandbytes
pip install tqdm matplotlib numpy

# For BM25 retrieval
pip install rank-bm25

# Or use TF-IDF (included in scikit-learn)
pip install scikit-learn

# Optional: For faster inference
pip install unsloth
```

## Output Format

All baselines produce JSON files matching the validation schema:

```json
{
    "answer": {
        "qid1": "Paris",
        "qid2": "William Shakespeare"
    },
    "sp": {},
    "chunks": {
        "qid1": ["chunk_0_a1b2c3d4", "chunk_1_e5f6g7h8"],
        "qid2": ["chunk_0_i9j0k1l2"]
    },
    "tokens_used": {
        "qid1": 450,
        "qid2": 320
    }
}
```

## Testing with Small Dataset

For quick testing, limit the number of questions:

```bash
python baselines/run_full_context.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_file data/chunks_paragraph.json \
    --output results/test_full_context.json \
    --max_questions 10
```

## Expected Results

Typical performance ranges (on HotpotQA dev distractor):

| Baseline | F1 Score | Avg Tokens | Token Reduction |
|----------|----------|------------|-----------------|
| Random (K=2) | 0.25-0.35 | ~400 | 70-75% |
| RAG (K=2) | 0.40-0.50 | ~400 | 70-75% |
| Full Context | 0.55-0.65 | ~1500 | 0% |

Your budget-aware model should ideally:
- **F1 > Random baseline** (proves it's not guessing)
- **F1 > RAG baseline** (proves active reading helps)
- **Tokens < Full Context** (proves budget awareness)
- **Efficiency > all baselines** (optimal cost-accuracy tradeoff)

## Troubleshooting

### CUDA Out of Memory
- Reduce batch size (currently processes sequentially)
- Use CPU inference: Set `CUDA_VISIBLE_DEVICES=""`
- Use smaller model or increase quantization

### Model Loading Fails
- Check HuggingFace token is configured
- Try with `--model_name` pointing to local model path
- Fallback will use unquantized model on CPU

### BM25 Not Available
- Install: `pip install rank-bm25`
- Or use TF-IDF: Add `--use_tfidf` flag

## Integration with Evaluation Framework

All baselines integrate seamlessly with the evaluation framework:

```bash
# 1. Preprocess data
python preprocess_chunk_mapping.py \
    data/hotpotqa_dev_distractor.json \
    data/chunks_paragraph.json \
    --strategy paragraph

# 2. Run baselines
python baselines/run_full_context.py --gold_file ... --chunk_file ... --output ...
python baselines/run_standard_rag.py --gold_file ... --chunk_file ... --output ...
python baselines/run_random.py --gold_file ... --chunk_file ... --output ...

# 3. Validate format
python validate_predictions.py results/baseline_full_context.json data/hotpotqa_dev_distractor.json

# 4. Evaluate
python evaluate_results.py results/baseline_full_context.json data/hotpotqa_dev_distractor.json --chunk_map data/chunks_paragraph.json

# 5. Compare and visualize
python baselines/plot_baselines.py --gold_file ... --chunk_map ... --results_dir results/ --output_dir plots/
```

## Citation

If you use these baselines in your research, please cite:

```bibtex
@inproceedings{hotpotqa2018,
  title={HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering},
  author={Yang, Zhilin and Qi, Peng and Zhang, Saizheng and Bengio, Yoshua and Cohen, William W. and Salakhutdinov, Ruslan and Manning, Christopher D.},
  booktitle={EMNLP},
  year={2018}
}
```
