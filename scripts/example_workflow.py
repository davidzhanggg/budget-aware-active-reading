#!/usr/bin/env python3
"""
Example Workflow for Budget-Aware Active Reading Evaluation

This script demonstrates the complete workflow:
1. Preprocess data to create chunk mappings
2. Generate predictions (mock example)
3. Validate prediction format
4. Run comprehensive evaluation
5. Analyze results

Usage:
    python example_workflow.py --gold_file <path> --output_dir <path>
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# Import our modules
from preprocess_chunk_mapping import preprocess_dataset
from validate_predictions import PredictionValidator
from evaluate_results import evaluate_comprehensive
from tokenizer_utils import get_tokenizer, count_tokens


def create_mock_predictions(gold_file: str, output_file: str, chunk_map_file: str):
    """
    Create mock predictions for demonstration purposes.

    In your actual implementation, this would be replaced by your model's
    prediction generation code.
    """
    print("\n" + "=" * 80)
    print("STEP 2: Generating Mock Predictions")
    print("=" * 80)

    with open(gold_file) as f:
        gold = json.load(f)

    with open(chunk_map_file) as f:
        chunk_data = json.load(f)

    chunk_mapping = chunk_data['chunk_mapping']
    all_chunks = chunk_data['chunks']

    # Build lookup: qid -> list of available chunks
    qid_to_chunks = {}
    for chunk in all_chunks:
        qid = chunk['qid']
        if qid not in qid_to_chunks:
            qid_to_chunks[qid] = []
        qid_to_chunks[qid].append(chunk)

    predictions = {
        'answer': {},
        'sp': {},
        'chunks': {},
        'tokens_used': {},
    }

    print("Creating mock predictions for demonstration...")

    for entry in gold:
        qid = entry['_id']

        # Mock answer prediction (just use gold for demo)
        predictions['answer'][qid] = entry['answer']

        # Mock supporting facts prediction
        # In real scenario, model would predict these
        predictions['sp'][qid] = entry['supporting_facts']

        # Mock chunk selection
        # Strategy: randomly select 3 chunks (in real scenario, model would select strategically)
        if qid in qid_to_chunks:
            available_chunks = qid_to_chunks[qid]
            # For demo, select first 3 chunks
            selected_chunks = [c['chunk_id'] for c in available_chunks[:min(3, len(available_chunks))]]
            predictions['chunks'][qid] = selected_chunks

            # Calculate tokens used
            tokens = sum(c['token_count'] for c in available_chunks[:min(3, len(available_chunks))])
            predictions['tokens_used'][qid] = tokens

    # Save predictions
    with open(output_file, 'w') as f:
        json.dump(predictions, f, indent=2)

    print(f"✓ Mock predictions saved to: {output_file}")
    print(f"  Total questions: {len(predictions['answer'])}")

    return predictions


def run_complete_workflow(
    gold_file: str,
    output_dir: str,
    chunking_strategy: str = 'paragraph',
    run_bootstrap: bool = False
):
    """
    Run the complete evaluation workflow.

    Args:
        gold_file: Path to HotpotQA gold file
        output_dir: Directory to save all outputs
        chunking_strategy: Chunking strategy to use
        run_bootstrap: Whether to compute bootstrap CIs (slower)
    """
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("BUDGET-AWARE ACTIVE READING EVALUATION WORKFLOW")
    print("=" * 80)
    print(f"Gold file: {gold_file}")
    print(f"Output directory: {output_dir}")
    print(f"Chunking strategy: {chunking_strategy}")
    print()

    # ========================================================================
    # STEP 1: Preprocess - Create chunk mappings
    # ========================================================================
    print("=" * 80)
    print("STEP 1: Preprocessing - Creating Chunk Mappings")
    print("=" * 80)

    chunk_map_file = output_dir / "chunk_mapping.json"

    preprocess_dataset(
        gold_file=gold_file,
        output_file=str(chunk_map_file),
        strategy=chunking_strategy
    )

    # ========================================================================
    # STEP 2: Generate predictions (mock for demo)
    # ========================================================================
    prediction_file = output_dir / "predictions.json"

    predictions = create_mock_predictions(
        gold_file=gold_file,
        output_file=str(prediction_file),
        chunk_map_file=str(chunk_map_file)
    )

    # ========================================================================
    # STEP 3: Validate predictions
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Validating Prediction Format")
    print("=" * 80)

    validator = PredictionValidator(strict=False)
    valid = validator.validate(str(prediction_file), gold_file)

    if not valid:
        print("\n❌ Validation failed! Fix errors before evaluating.")
        return

    print("\n✓ Validation passed!")

    # ========================================================================
    # STEP 4: Run comprehensive evaluation
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Running Comprehensive Evaluation")
    print("=" * 80)

    results_file = output_dir / "evaluation_results.json"

    metrics = evaluate_comprehensive(
        prediction_file=str(prediction_file),
        gold_file=gold_file,
        chunk_map_file=str(chunk_map_file),
        do_bootstrap=run_bootstrap,
        stratify=True
    )

    # Save detailed results
    with open(results_file, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✓ Detailed results saved to: {results_file}")

    # ========================================================================
    # STEP 5: Print summary
    # ========================================================================
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)

    print("\nAnswer Quality:")
    print(f"  Exact Match (EM): {metrics['em']:.4f}")
    print(f"  F1 Score:         {metrics['f1']:.4f}")

    if metrics.get('sp_f1', 0) > 0:
        print("\nSupporting Facts:")
        print(f"  SP F1:            {metrics['sp_f1']:.4f}")
        print(f"  Joint F1:         {metrics['joint_f1']:.4f}")

    if metrics.get('chunk_f1', 0) > 0:
        print("\nRetrieval Quality:")
        print(f"  Chunk Recall:     {metrics['chunk_recall']:.4f}")
        print(f"  Chunk Precision:  {metrics['chunk_prec']:.4f}")
        print(f"  MRR:              {metrics['mrr']:.4f}")

    if metrics.get('token_reduction_rate', 0) > 0:
        print("\nBudget Efficiency:")
        print(f"  Tokens Used:      {metrics['total_tokens_used']:,}")
        print(f"  Reduction Rate:   {metrics['token_reduction_rate']:.2%}")
        if 'token_efficiency' in metrics:
            print(f"  Efficiency:       {metrics['token_efficiency']:.6f} (F1 per 1K tokens)")

    print("\n" + "=" * 80)
    print("WORKFLOW COMPLETE!")
    print("=" * 80)

    # ========================================================================
    # STEP 6: Generate analysis plots (optional, requires matplotlib)
    # ========================================================================
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        print("\nGenerating analysis plots...")

        # Plot 1: Accuracy vs Budget tradeoff
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(
            metrics['avg_tokens_per_question'],
            metrics['f1'],
            s=200,
            alpha=0.6,
            label='This model'
        )

        # Add reference points (oracle and baseline)
        if metrics.get('total_gold_tokens', 0) > 0:
            optimal_tokens = metrics['total_gold_tokens'] / metrics['n_questions_evaluated']
            ax.scatter(optimal_tokens, 1.0, s=200, marker='*', c='green',
                      label='Oracle (upper bound)', zorder=10)

        full_tokens = metrics['total_full_context_tokens'] / metrics['n_questions_evaluated']
        ax.scatter(full_tokens, metrics['f1'], s=200, marker='x', c='red',
                  label='Read all (no budget)', zorder=10)

        ax.set_xlabel('Avg Tokens per Question', fontsize=12)
        ax.set_ylabel('F1 Score', fontsize=12)
        ax.set_title('Accuracy vs Budget Tradeoff', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)

        plot_file = output_dir / "tradeoff_plot.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        print(f"✓ Tradeoff plot saved to: {plot_file}")

    except ImportError:
        print("\nNote: Install matplotlib to generate analysis plots")
        print("  pip install matplotlib")


def main():
    parser = argparse.ArgumentParser(
        description='Complete workflow for budget-aware active reading evaluation'
    )
    parser.add_argument('--gold_file', type=str, required=True,
                       help='Path to HotpotQA gold JSON file')
    parser.add_argument('--output_dir', type=str, default='./evaluation_output',
                       help='Directory to save outputs (default: ./evaluation_output)')
    parser.add_argument('--strategy', type=str, default='paragraph',
                       choices=['paragraph', 'sentence', 'fixed', 'hybrid'],
                       help='Chunking strategy (default: paragraph)')
    parser.add_argument('--bootstrap', action='store_true',
                       help='Compute bootstrap confidence intervals (slower)')

    args = parser.parse_args()

    run_complete_workflow(
        gold_file=args.gold_file,
        output_dir=args.output_dir,
        chunking_strategy=args.strategy,
        run_bootstrap=args.bootstrap
    )


if __name__ == '__main__':
    main()
