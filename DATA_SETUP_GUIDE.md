# Data Setup Guide

You need two files to run the baselines:
1. **HotpotQA gold file** (the questions and answers)
2. **Preprocessed chunks file** (chunks created from the gold file)

## Option 1: Download HotpotQA Data (Recommended)

### Automatic Download

```bash
bash setup_data.sh
```

This will:
- Download HotpotQA dev set (distractor) from official source
- Create `data/hotpotqa_dev_distractor.json` (~43 MB)

### Manual Download

If the script fails, download manually:

```bash
mkdir -p data
cd data
wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json
ln -s hotpot_dev_distractor_v1.json hotpotqa_dev_distractor.json
cd ..
```

Or download from browser:
- URL: http://curtis.ml.cmu.edu/datasets/hotpot/
- Download: `hotpot_dev_distractor_v1.json`
- Save to: `data/hotpotqa_dev_distractor.json`

## Option 2: Use Existing Data

If you already have HotpotQA data elsewhere:

```bash
# Copy or symlink your data
cp /path/to/your/hotpot_data.json data/hotpotqa_dev_distractor.json

# Or create symlink
ln -s /path/to/your/hotpot_data.json data/hotpotqa_dev_distractor.json
```

## Step 2: Preprocess Chunks

Once you have the gold file, create the chunk mapping:

```bash
python preprocess_chunk_mapping.py \
    data/hotpotqa_dev_distractor.json \
    data/chunks_paragraph.json \
    --strategy paragraph
```

**This takes ~2-3 minutes and creates:**
- `data/chunks_paragraph.json` - Chunk metadata and mappings

## Verify Setup

Check you have both files:

```bash
ls -lh data/
```

Should show:
```
hotpotqa_dev_distractor.json  (43 MB)  - Gold data
chunks_paragraph.json         (80 MB)  - Preprocessed chunks
```

## Now Run Baselines!

### Quick test (10 questions, ~5 minutes):

```bash
bash baselines/run_all_baselines.sh --test
```

### Full run (all questions, 2-4 hours):

```bash
bash baselines/run_all_baselines.sh
```

## Alternative: Use Environment Variables

If your data is in a different location:

```bash
export GOLD_FILE="/path/to/your/gold.json"
export CHUNK_FILE="/path/to/your/chunks.json"
bash baselines/run_all_baselines.sh --test
```

## HotpotQA Data Format

The gold file should be a JSON list with entries like:

```json
[
  {
    "_id": "5a8b57f25542995d1e6f1371",
    "question": "What is the capital of France?",
    "answer": "Paris",
    "type": "bridge",
    "level": "easy",
    "supporting_facts": [
      ["France", 0],
      ["Paris", 1]
    ],
    "context": [
      ["France", ["France is a country...", "Its capital is Paris."]],
      ["Paris", ["Paris is a major city...", "It is known for..."]]
    ]
  }
]
```

## Troubleshooting

### Download fails

```bash
# Try alternative mirror (if available)
# Or download manually from browser

# Check file integrity
file data/hotpotqa_dev_distractor.json
head -c 100 data/hotpotqa_dev_distractor.json
```

Should start with: `[{"_id":`

### Preprocessing fails

```bash
# Check gold file is valid JSON
python -c "import json; json.load(open('data/hotpotqa_dev_distractor.json'))"

# Try with smaller sample
head -n 100 data/hotpotqa_dev_distractor.json > data/sample.json
python preprocess_chunk_mapping.py data/sample.json data/chunks_test.json --strategy paragraph
```

### File not found during baseline run

```bash
# Verify paths are correct
ls -la data/hotpotqa_dev_distractor.json
ls -la data/chunks_paragraph.json

# Or use absolute paths
export GOLD_FILE="$(pwd)/data/hotpotqa_dev_distractor.json"
export CHUNK_FILE="$(pwd)/data/chunks_paragraph.json"
bash baselines/run_all_baselines.sh --test
```

## Data Statistics

**HotpotQA Dev (Distractor):**
- Total questions: ~7,405
- 10 paragraphs per question (2 gold + 8 distractors)
- Average tokens per question: ~1,500
- Multi-hop reasoning required

**After Preprocessing (paragraph strategy):**
- Chunks created: ~74,050 (10 per question)
- Average chunk size: ~200 tokens
- Chunk format: title + sentences
- Mapping: chunk_id → (title, sent_idx)

## Quick Start Summary

```bash
# 1. Download data
bash setup_data.sh

# 2. Preprocess chunks
python preprocess_chunk_mapping.py \
    data/hotpotqa_dev_distractor.json \
    data/chunks_paragraph.json \
    --strategy paragraph

# 3. Test baselines
bash baselines/run_all_baselines.sh --test

# 4. View results
cat plots/baseline_comparison.md
```

## For Custom Datasets

If you want to use a different dataset:

1. **Format must match HotpotQA schema** (see above)
2. **Required fields**: `_id`, `question`, `answer`, `context`, `supporting_facts`
3. **Context format**: `[[title, [sent1, sent2, ...]], ...]`
4. **Run preprocessing** with your custom file
5. **Baselines will work** as long as format matches

## Getting Help

If you encounter issues:
1. Run `python baselines/test_setup.py` (should pass)
2. Verify gold file is valid JSON
3. Check file paths are correct
4. Try with small sample first (`--max_questions 10`)
5. Check error messages for missing files or format issues
