#!/usr/bin/env python3
"""
Random Selection Baseline (Lower Bound)

This baseline randomly selects K chunks for each question - proves that
smart retrieval is better than random guessing.

Usage:
    python baselines/run_random.py \
        --gold_file data/hotpotqa_dev_distractor.json \
        --chunk_file data/chunks_paragraph.json \
        --output results/baseline_random_k2.json \
        --k 2 \
        --model_name meta-llama/Meta-Llama-3-8B-Instruct
"""

import argparse
import json
import sys
import random
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model_utils import load_model_with_fallback, count_tokens_in_chunks


def run_random_baseline(
    gold_file: str,
    chunk_file: str,
    output_file: str,
    k: int = 2,
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    max_questions: int = None,
    seed: int = 42
):
    """
    Run random chunk selection baseline.

    Args:
        gold_file: Path to HotpotQA gold JSON
        chunk_file: Path to preprocessed chunks JSON
        output_file: Path to save predictions
        k: Number of chunks to select randomly
        model_name: Model identifier
        max_questions: Optional limit for testing
        seed: Random seed for reproducibility
    """
    print("=" * 80)
    print("RANDOM SELECTION BASELINE (LOWER BOUND)")
    print("=" * 80)
    print(f"Gold file: {gold_file}")
    print(f"Chunk file: {chunk_file}")
    print(f"Output: {output_file}")
    print(f"Model: {model_name}")
    print(f"K (chunks to select): {k}")
    print(f"Random seed: {seed}")
    print()

    # Set random seed
    random.seed(seed)

    # Load data
    print("Loading data...")
    with open(gold_file) as f:
        gold_data = json.load(f)

    with open(chunk_file) as f:
        chunk_data = json.load(f)

    if max_questions:
        gold_data = gold_data[:max_questions]
        print(f"Limited to {max_questions} questions for testing")

    print(f"Loaded {len(gold_data)} questions")
    print(f"Total chunks: {chunk_data['n_chunks']}")
    print()

    # Build question ID to chunks mapping
    print("Building qid -> chunks mapping...")
    qid_to_chunks = {}
    for chunk in chunk_data['chunks']:
        qid = chunk['qid']
        if qid not in qid_to_chunks:
            qid_to_chunks[qid] = []
        qid_to_chunks[qid].append(chunk)

    print(f"Mapped chunks for {len(qid_to_chunks)} questions")
    print()

    # Load model
    print("Loading Llama-3-8B model...")
    model = load_model_with_fallback(model_name=model_name, prefer_unsloth=True)
    print()

    # Initialize results
    predictions = {
        'answer': {},
        'sp': {},  # Empty - we don't predict supporting facts in baselines
        'chunks': {},
        'tokens_used': {}
    }

    # Process each question
    print("Processing questions...")
    for entry in tqdm(gold_data, desc="Generating answers"):
        qid = entry['_id']
        question = entry['question']

        # Get all chunks for this question
        if qid not in qid_to_chunks:
            print(f"Warning: No chunks found for {qid}")
            # Fallback: use first k paragraphs from context
            context_chunks = []
            for title, sentences in entry['context'][:k]:
                context_chunks.append(f"{title}\n" + "\n".join(sentences))
        else:
            # Randomly select K chunks
            all_chunks = qid_to_chunks[qid]

            # Ensure we don't try to select more chunks than available
            k_actual = min(k, len(all_chunks))

            if k_actual < k:
                print(f"Warning: Only {k_actual} chunks available for {qid}, requested {k}")

            selected_chunks = random.sample(all_chunks, k_actual)
            context_chunks = [chunk['content'] for chunk in selected_chunks]

            # Store chunk IDs
            predictions['chunks'][qid] = [chunk['chunk_id'] for chunk in selected_chunks]

        # Count tokens used
        tokens_used = count_tokens_in_chunks(context_chunks, model.tokenizer)
        predictions['tokens_used'][qid] = tokens_used

        # Generate answer
        try:
            answer = model.generate_answer(
                question=question,
                context_chunks=context_chunks,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True
            )

            predictions['answer'][qid] = answer

        except Exception as e:
            print(f"\nError processing {qid}: {e}")
            predictions['answer'][qid] = "Error generating answer"

    # Save results
    print(f"\nSaving results to {output_file}...")
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(predictions, f, indent=2)

    # Print statistics
    print("\n" + "=" * 80)
    print("STATISTICS")
    print("=" * 80)
    print(f"Questions processed: {len(predictions['answer'])}")
    print(f"Total tokens used: {sum(predictions['tokens_used'].values()):,}")
    print(f"Avg tokens per question: {sum(predictions['tokens_used'].values()) / len(predictions['tokens_used']):.1f}")
    print(f"Avg chunks selected: {sum(len(c) for c in predictions['chunks'].values()) / len(predictions['chunks']):.1f}")
    print()

    # Sample outputs
    print("Sample predictions:")
    for i, (qid, answer) in enumerate(list(predictions['answer'].items())[:3]):
        print(f"\n{i+1}. {qid}")
        print(f"   Answer: {answer[:100]}...")
        print(f"   Chunks selected: {len(predictions['chunks'][qid])}")
        print(f"   Tokens: {predictions['tokens_used'][qid]}")

    print("\n" + "=" * 80)
    print(f"✓ Random baseline complete!")
    print(f"Results saved to: {output_file}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Random Chunk Selection Baseline (lower bound)'
    )
    parser.add_argument('--gold_file', type=str, required=True,
                       help='Path to HotpotQA gold JSON file')
    parser.add_argument('--chunk_file', type=str, required=True,
                       help='Path to preprocessed chunks JSON')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to save prediction JSON')
    parser.add_argument('--k', type=int, default=2,
                       help='Number of chunks to select randomly (default: 2)')
    parser.add_argument('--model_name', type=str,
                       default='meta-llama/Meta-Llama-3-8B-Instruct',
                       help='Model name (default: Meta-Llama-3-8B-Instruct)')
    parser.add_argument('--max_questions', type=int, default=None,
                       help='Limit number of questions for testing')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')

    args = parser.parse_args()

    run_random_baseline(
        gold_file=args.gold_file,
        chunk_file=args.chunk_file,
        output_file=args.output,
        k=args.k,
        model_name=args.model_name,
        max_questions=args.max_questions,
        seed=args.seed
    )


if __name__ == '__main__':
    main()
