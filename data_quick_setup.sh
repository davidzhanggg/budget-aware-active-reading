#!/bin/bash
# Quick one-command setup

echo "=========================================="
echo "Quick Data Setup"
echo "=========================================="
echo ""

# Step 1: Download
echo "Step 1/2: Downloading HotpotQA data..."
mkdir -p data
cd data

if [ ! -f "hotpot_dev_distractor_v1.json" ]; then
    wget -q --show-progress http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json
    [ ! -f "hotpotqa_dev_distractor.json" ] && ln -s hotpot_dev_distractor_v1.json hotpotqa_dev_distractor.json
    echo "✓ Downloaded"
else
    echo "✓ Already exists"
fi

cd ..

# Step 2: Preprocess
echo ""
echo "Step 2/2: Preprocessing chunks..."
if [ ! -f "data/chunks_paragraph.json" ]; then
    python preprocess_chunk_mapping.py \
        data/hotpotqa_dev_distractor.json \
        data/chunks_paragraph.json \
        --strategy paragraph
    echo "✓ Preprocessed"
else
    echo "✓ Already exists"
fi

# Verify
echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Files created:"
ls -lh data/*.json | awk '{print "  " $9, "(" $5 ")"}'
echo ""
echo "Ready to run baselines:"
echo "  bash baselines/run_all_baselines.sh --test"
