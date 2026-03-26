#!/usr/bin/env python3
"""
Full Context Baseline (Upper Bound)

This baseline reads ALL available chunks for each question - the "Passive Reader" approach.
It represents the upper bound of what's achievable with perfect retrieval (at maximum cost).

Usage:
    python baselines/run_full_context.py \
        --gold_file data/hotpotqa_dev_distractor.json \
        --chunk_file data/chunks_paragraph.json \
        --output results/baseline_full_context.json \
        --model_name meta-llama/Meta-Llama-3-8B-Instruct
"""

import argparse
import json
import sys
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model_utils import load_model_with_fallback, count_tokens_in_chunks


def run_full_context_baseline(
    gold_file: str,
    chunk_file: str,
    output_file: str,
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    max_questions: int = None
):
    """
    Run full context baseline: use ALL chunks for each question.

    Args:
        gold_file: Path to HotpotQA gold JSON
        chunk_file: Path to preprocessed chunks JSON
        output_file: Path to save predictions
        model_name: Model identifier
        max_questions: Optional limit for testing
    """
    print("=" * 80)
    print("FULL CONTEXT BASELINE (UPPER BOUND)")
    print("=" * 80)
    print(f"Gold file: {gold_file}")
    print(f"Chunk file: {chunk_file}")
    print(f"Output: {output_file}")
    print(f"Model: {model_name}")
    print()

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
            # Fallback: use context directly
            context_chunks = []
            for title, sentences in entry['context']:
                context_chunks.append(f"{title}\n" + "\n".join(sentences))
        else:
            # Use ALL chunks (full context)
            chunks = qid_to_chunks[qid]
            context_chunks = [chunk['content'] for chunk in chunks]

            # Store chunk IDs
            predictions['chunks'][qid] = [chunk['chunk_id'] for chunk in chunks]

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
    print()

    # Sample outputs
    print("Sample predictions:")
    for i, (qid, answer) in enumerate(list(predictions['answer'].items())[:3]):
        print(f"\n{i+1}. {qid}")
        print(f"   Answer: {answer[:100]}...")
        print(f"   Tokens: {predictions['tokens_used'][qid]}")

    print("\n" + "=" * 80)
    print(f"✓ Full context baseline complete!")
    print(f"Results saved to: {output_file}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Full Context Baseline - Read all chunks (upper bound)'
    )
    parser.add_argument('--gold_file', type=str, required=True,
                       help='Path to HotpotQA gold JSON file')
    parser.add_argument('--chunk_file', type=str, required=True,
                       help='Path to preprocessed chunks JSON')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to save prediction JSON')
    parser.add_argument('--model_name', type=str,
                       default='meta-llama/Meta-Llama-3-8B-Instruct',
                       help='Model name (default: Meta-Llama-3-8B-Instruct)')
    parser.add_argument('--max_questions', type=int, default=None,
                       help='Limit number of questions for testing')

    args = parser.parse_args()

    run_full_context_baseline(
        gold_file=args.gold_file,
        chunk_file=args.chunk_file,
        output_file=args.output,
        model_name=args.model_name,
        max_questions=args.max_questions
    )


if __name__ == '__main__':
    main()
