# Baseline Models - Quick Start Guide

This guide will help you run all three baseline models and generate comparison visualizations.

## Prerequisites

### 1. Install Dependencies

```bash
cd budget-aware-active-reading
pip install -r requirements.txt
pip install -r baselines/requirements.txt
```

### 2. Verify Setup

```bash
python baselines/test_setup.py
```

This checks:
- All required packages are installed
- CUDA is available (optional, will use CPU if not)
- Model utilities work correctly
- Output format is correct

## Data Preparation

### Option 1: Use Existing Preprocessed Data

If you already have `chunks_paragraph.json`:

```bash
# Just make sure it exists
ls data/chunks_paragraph.json
ls data/hotpotqa_dev_distractor.json
```

### Option 2: Preprocess from Scratch

```bash
python preprocess_chunk_mapping.py \
    data/hotpotqa_dev_distractor.json \
    data/chunks_paragraph.json \
    --strategy paragraph
```

**Chunking Strategies:**
- `paragraph` - Each document is a chunk (recommended)
- `sentence` - Each sentence is a chunk (fine-grained)
- `fixed` - Fixed token size with overlap
- `hybrid` - Adaptive sizing

## Running Baselines

### Quick Test (10 questions)

Test everything works before running on full dataset:

```bash
bash baselines/run_all_baselines.sh --test
```

This will:
1. Run all 3 baselines on 10 questions (~5 minutes)
2. Validate output format
3. Generate comparison plots

### Full Dataset

Run on complete HotpotQA dev set:

```bash
bash baselines/run_all_baselines.sh
```

**Time estimate:**
- Random baseline: ~30-60 minutes
- RAG baseline: ~30-60 minutes
- Full context: ~60-120 minutes
- Total: ~2-4 hours (with GPU)

**Progress tracking:**
- Each script shows a tqdm progress bar
- Results saved after each baseline completes
- Can resume if interrupted (just re-run the individual script)

### Run Individual Baselines

If you need to run just one baseline:

```bash
# Random baseline (lower bound)
python baselines/run_random.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_file data/chunks_paragraph.json \
    --output results/baseline_random_k2.json \
    --k 2

# RAG baseline (competitor)
python baselines/run_standard_rag.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_file data/chunks_paragraph.json \
    --output results/baseline_rag_top2.json \
    --k 2

# Full context (upper bound)
python baselines/run_full_context.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_file data/chunks_paragraph.json \
    --output results/baseline_full_context.json
```

## Understanding the Output

### Results Files

All baselines produce JSON files in `results/`:

```
results/
├── baseline_random_k2.json       # Random selection
├── baseline_rag_top2.json        # BM25 retrieval
└── baseline_full_context.json    # Read all chunks
```

**Format:**
```json
{
    "answer": {"qid": "answer_text", ...},
    "sp": {},
    "chunks": {"qid": ["chunk_id1", "chunk_id2"], ...},
    "tokens_used": {"qid": 450, ...}
}
```

### Validation

Check output format is correct:

```bash
python validate_predictions.py \
    results/baseline_random_k2.json \
    data/hotpotqa_dev_distractor.json
```

Should show: ✓ All validation checks passed!

### Evaluation

Get detailed metrics for a single baseline:

```bash
python evaluate_results.py \
    results/baseline_rag_top2.json \
    data/hotpotqa_dev_distractor.json \
    --chunk_map data/chunks_paragraph.json
```

**Metrics output:**
- Answer metrics: EM, F1, Precision, Recall
- Supporting facts: SP F1, SP EM
- Retrieval: Chunk recall, precision, F1, MRR
- Budget: Token usage, reduction rate, efficiency

## Visualization

The plotting script runs automatically in `run_all_baselines.sh`, or run manually:

```bash
python baselines/plot_baselines.py \
    --gold_file data/hotpotqa_dev_distractor.json \
    --chunk_map data/chunks_paragraph.json \
    --results_dir results/ \
    --output_dir plots/
```

**Generated files:**

1. **`plots/baseline_comparison.md`**
   - Markdown table with all metrics
   - Easy to copy into reports

2. **`plots/baseline_f1_comparison.png`**
   - Horizontal bar chart of F1 scores
   - Shows which baseline performs best

3. **`plots/baseline_cost_accuracy.png`**
   - Scatter plot: F1 vs Token usage
   - Shows cost-accuracy tradeoffs
   - Includes Pareto frontier

4. **`plots/baseline_dual_axis.png`**
   - Combined view: F1 bars + token usage line
   - Shows both metrics together

5. **`plots/baseline_metrics.json`**
   - All metrics in JSON format
   - For programmatic analysis

## Expected Performance

Typical results on HotpotQA dev (distractor setting):

| Baseline | F1 Score | EM Score | Avg Tokens | Reduction | Efficiency |
|----------|----------|----------|-----------|-----------|------------|
| Random (K=2) | 0.30-0.35 | 0.15-0.20 | ~400 | 70-75% | 0.75-0.88 |
| RAG (K=2) | 0.45-0.55 | 0.30-0.40 | ~400 | 70-75% | 1.12-1.38 |
| Full Context | 0.60-0.70 | 0.45-0.55 | ~1500 | 0% | 0.40-0.47 |

**Interpretation:**
- **Random < RAG**: Proves smart retrieval helps
- **RAG < Full**: Shows there's room for improvement
- **Full has lowest efficiency**: Reading everything is expensive

**Your goal:**
- Beat RAG on F1 score
- Use fewer tokens than Full Context
- Achieve highest efficiency (F1 per 1K tokens)

## Troubleshooting

### CUDA Out of Memory

```bash
# Option 1: Use CPU (slower but works)
export CUDA_VISIBLE_DEVICES=""
bash baselines/run_all_baselines.sh

# Option 2: Use smaller batch in model_utils.py
# Edit max_seq_length in LlamaInferenceEngine to 2048
```

### Model Download Fails

```bash
# Option 1: Use HuggingFace token
huggingface-cli login

# Option 2: Use local model
export MODEL_NAME="/path/to/local/llama-3-8b"
bash baselines/run_all_baselines.sh
```

### BM25 Not Installed

```bash
# Install BM25
pip install rank-bm25

# Or use TF-IDF fallback (automatic)
python baselines/run_standard_rag.py ... --use_tfidf
```

### Import Errors

```bash
# Reinstall all dependencies
pip install -r requirements.txt -r baselines/requirements.txt --force-reinstall

# Check Python version (needs 3.8+)
python --version
```

### Baseline Runs Too Slow

```bash
# Test with subset first
python baselines/run_random.py ... --max_questions 50

# Use faster model (optional)
export MODEL_NAME="meta-llama/Meta-Llama-3.2-1B-Instruct"
```

## Comparing Your Model

Once you've trained your budget-aware model:

1. **Generate predictions** in the same format:
   ```json
   {
       "answer": {...},
       "sp": {...},
       "chunks": {...},
       "tokens_used": {...}
   }
   ```

2. **Add to comparison:**
   ```bash
   # Save your results as results/my_model.json

   # Re-run plotting with all models
   python baselines/plot_baselines.py \
       --gold_file data/hotpotqa_dev_distractor.json \
       --chunk_map data/chunks_paragraph.json \
       --results_dir results/ \
       --output_dir plots/
   ```

3. **Multi-model comparison:**
   ```bash
   python compare_models.py \
       --results results/baseline_rag_top2.json \
                results/baseline_full_context.json \
                results/my_model.json \
       --names "RAG Baseline" "Full Context" "My Model" \
       --output comparison_report.txt \
       --latex
   ```

## Advanced Usage

### Custom Chunking Strategy

```bash
# Try different K values for RAG
python baselines/run_standard_rag.py ... --k 3
python baselines/run_standard_rag.py ... --k 5

# Use sentence-level chunks
python preprocess_chunk_mapping.py \
    data/hotpotqa_dev_distractor.json \
    data/chunks_sentence.json \
    --strategy sentence

python baselines/run_standard_rag.py \
    --chunk_file data/chunks_sentence.json \
    --output results/baseline_rag_sentence.json
```

### Bootstrap Confidence Intervals

```bash
python evaluate_results.py \
    results/baseline_rag_top2.json \
    data/hotpotqa_dev_distractor.json \
    --chunk_map data/chunks_paragraph.json \
    --bootstrap
```

### Stratified Analysis

```bash
python evaluate_results.py \
    results/baseline_rag_top2.json \
    data/hotpotqa_dev_distractor.json \
    --chunk_map data/chunks_paragraph.json \
    --stratify
```

Shows performance breakdown by:
- Question type (bridge, comparison)
- Difficulty level (easy, medium, hard)

## Next Steps

After running baselines:

1. **Analyze results:**
   - Review plots/baseline_comparison.md
   - Identify performance gaps
   - Understand cost-accuracy tradeoffs

2. **Design your model:**
   - Target: Beat RAG F1 with lower token usage
   - Consider: Active retrieval strategies
   - Focus: Token efficiency metric

3. **Implement and compare:**
   - Generate predictions in same format
   - Use evaluation framework
   - Compare against baselines

4. **Report findings:**
   - Include baseline comparison plots
   - Show your model on Pareto frontier
   - Discuss efficiency improvements

## Citation

If you use these baselines in your research:

```bibtex
@inproceedings{hotpotqa2018,
  title={HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering},
  author={Yang, Zhilin and Qi, Peng and Zhang, Saizheng and Bengio, Yoshua and
          Cohen, William W. and Salakhutdinov, Ruslan and Manning, Christopher D.},
  booktitle={EMNLP},
  year={2018}
}
```

## Support

For issues:
1. Run `python baselines/test_setup.py` to diagnose
2. Check `baselines/README.md` for detailed docs
3. Review error messages and traceback
4. Verify input files exist and are formatted correctly

For questions about the evaluation framework:
- See main README.md
- Check existing evaluation scripts (evaluate_results.py, validate_predictions.py)
- Review example_workflow.py for end-to-end example
