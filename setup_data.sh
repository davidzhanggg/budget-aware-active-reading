#!/bin/bash
# Script to download and prepare HotpotQA data

set -e

echo "=========================================="
echo "HotpotQA Data Setup"
echo "=========================================="
echo ""

# Create data directory
mkdir -p data
cd data

# Check if file already exists
if [ -f "hotpot_dev_distractor_v1.json" ]; then
    echo "✓ HotpotQA data already downloaded"
else
    echo "Downloading HotpotQA dev set (distractor setting)..."
    echo "Source: http://curtis.ml.cmu.edu/datasets/hotpot/"

    # Download the dev set
    wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json

    echo "✓ Download complete"
fi

# Create symbolic link with simpler name
if [ ! -f "hotpotqa_dev_distractor.json" ]; then
    ln -s hotpot_dev_distractor_v1.json hotpotqa_dev_distractor.json
    echo "✓ Created symlink: hotpotqa_dev_distractor.json"
fi

echo ""
echo "Data file ready: data/hotpotqa_dev_distractor.json"
echo ""
echo "Next step: Preprocess chunks"
echo "Run: python preprocess_chunk_mapping.py data/hotpotqa_dev_distractor.json data/chunks_paragraph.json --strategy paragraph"
