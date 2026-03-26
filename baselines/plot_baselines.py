#!/usr/bin/env python3
"""
Baseline Comparison and Visualization

This script:
1. Evaluates all baseline results using evaluate_results.py
2. Generates comparison visualizations (bar charts, scatter plots)
3. Computes cost-accuracy tradeoffs
4. Saves publication-ready figures

Usage:
    python baselines/plot_baselines.py \
        --gold_file data/hotpotqa_dev_distractor.json \
        --chunk_map data/chunks_paragraph.json \
        --results_dir results/ \
        --output_dir plots/
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluate_results import evaluate_comprehensive


class BaselineEvaluator:
    """Evaluate and compare baseline models."""

    def __init__(self, gold_file: str, chunk_map_file: str):
        """
        Initialize evaluator.

        Args:
            gold_file: Path to gold JSON
            chunk_map_file: Path to chunk mapping JSON
        """
        self.gold_file = gold_file
        self.chunk_map_file = chunk_map_file
        self.results = {}

    def evaluate_baseline(self, name: str, prediction_file: str) -> Dict:
        """
        Evaluate a single baseline.

        Args:
            name: Baseline name
            prediction_file: Path to prediction JSON

        Returns:
            Dictionary with evaluation metrics
        """
        print(f"\n{'='*80}")
        print(f"Evaluating: {name}")
        print(f"{'='*80}")

        metrics = evaluate_comprehensive(
            prediction_file=prediction_file,
            gold_file=self.gold_file,
            chunk_map_file=self.chunk_map_file,
            do_bootstrap=False,
            stratify=False
        )

        # Extract key metrics
        result = {
            'name': name,
            'f1': metrics['f1'],
            'em': metrics['em'],
            'precision': metrics['prec'],
            'recall': metrics['recall'],
            'total_tokens': metrics.get('total_tokens_used', 0),
            'avg_tokens': metrics.get('avg_tokens_per_question', 0),
            'reduction_rate': metrics.get('token_reduction_rate', 0),
            'efficiency': metrics.get('token_efficiency', 0),
        }

        # Add chunk metrics if available
        if metrics.get('chunk_recall', 0) > 0:
            result['chunk_recall'] = metrics['chunk_recall']
            result['chunk_precision'] = metrics['chunk_prec']
            result['chunk_f1'] = metrics['chunk_f1']

        self.results[name] = result

        print(f"\nKey Metrics:")
        print(f"  F1 Score: {result['f1']:.4f}")
        print(f"  EM Score: {result['em']:.4f}")
        print(f"  Avg Tokens: {result['avg_tokens']:.1f}")
        print(f"  Token Reduction: {result['reduction_rate']*100:.1f}%")

        return result

    def evaluate_all(self, baseline_files: Dict[str, str]):
        """
        Evaluate multiple baselines.

        Args:
            baseline_files: Dict mapping baseline name to prediction file path
        """
        for name, filepath in baseline_files.items():
            if Path(filepath).exists():
                self.evaluate_baseline(name, filepath)
            else:
                print(f"Warning: File not found: {filepath}")

    def generate_comparison_table(self) -> str:
        """Generate markdown comparison table."""
        if not self.results:
            return "No results to display"

        table = "| Baseline | F1 | EM | Avg Tokens | Reduction | Efficiency |\n"
        table += "|----------|----|----|-----------|-----------|------------|\n"

        # Sort by F1 score
        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1]['f1'],
            reverse=True
        )

        for name, result in sorted_results:
            table += (
                f"| {name} | "
                f"{result['f1']:.4f} | "
                f"{result['em']:.4f} | "
                f"{result['avg_tokens']:.1f} | "
                f"{result['reduction_rate']*100:.1f}% | "
                f"{result['efficiency']:.6f} |\n"
            )

        return table

    def plot_f1_comparison(self, output_file: str):
        """
        Plot F1 score comparison bar chart.

        Args:
            output_file: Path to save figure
        """
        if not self.results:
            print("No results to plot")
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        # Sort by F1
        sorted_items = sorted(
            self.results.items(),
            key=lambda x: x[1]['f1']
        )

        names = [item[0] for item in sorted_items]
        f1_scores = [item[1]['f1'] for item in sorted_items]

        # Color map
        colors = ['#e74c3c', '#f39c12', '#2ecc71']  # red, orange, green
        if len(names) > 3:
            colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(names)))

        bars = ax.barh(names, f1_scores, color=colors[:len(names)], alpha=0.8)

        # Add value labels
        for i, (bar, score) in enumerate(zip(bars, f1_scores)):
            ax.text(
                score + 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{score:.4f}',
                va='center',
                fontsize=10,
                fontweight='bold'
            )

        ax.set_xlabel('F1 Score', fontsize=12, fontweight='bold')
        ax.set_title('Baseline Model Comparison - F1 Score', fontsize=14, fontweight='bold')
        ax.set_xlim(0, max(f1_scores) * 1.15)
        ax.grid(axis='x', alpha=0.3, linestyle='--')

        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved F1 comparison to: {output_file}")
        plt.close()

    def plot_cost_accuracy_tradeoff(self, output_file: str):
        """
        Plot cost vs accuracy tradeoff scatter plot.

        Args:
            output_file: Path to save figure
        """
        if not self.results:
            print("No results to plot")
            return

        fig, ax = plt.subplots(figsize=(10, 7))

        # Extract data
        names = list(self.results.keys())
        f1_scores = [self.results[name]['f1'] for name in names]
        avg_tokens = [self.results[name]['avg_tokens'] for name in names]

        # Color map based on performance tier
        colors = []
        for name in names:
            if 'random' in name.lower():
                colors.append('#e74c3c')  # Red - lower bound
            elif 'full' in name.lower():
                colors.append('#2ecc71')  # Green - upper bound
            else:
                colors.append('#3498db')  # Blue - middle

        # Scatter plot
        scatter = ax.scatter(
            avg_tokens,
            f1_scores,
            s=300,
            c=colors,
            alpha=0.7,
            edgecolors='black',
            linewidths=2
        )

        # Add labels
        for i, name in enumerate(names):
            ax.annotate(
                name,
                (avg_tokens[i], f1_scores[i]),
                xytext=(10, 10),
                textcoords='offset points',
                fontsize=10,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8)
            )

        # Add Pareto frontier line
        if len(names) > 2:
            # Sort by tokens
            sorted_indices = sorted(range(len(avg_tokens)), key=lambda i: avg_tokens[i])
            pareto_tokens = []
            pareto_f1 = []
            max_f1 = -1

            for idx in sorted_indices:
                if f1_scores[idx] > max_f1:
                    max_f1 = f1_scores[idx]
                    pareto_tokens.append(avg_tokens[idx])
                    pareto_f1.append(f1_scores[idx])

            if len(pareto_tokens) > 1:
                ax.plot(
                    pareto_tokens,
                    pareto_f1,
                    'k--',
                    linewidth=2,
                    alpha=0.5,
                    label='Pareto Frontier'
                )

        ax.set_xlabel('Average Tokens per Question', fontsize=12, fontweight='bold')
        ax.set_ylabel('F1 Score', fontsize=12, fontweight='bold')
        ax.set_title('Cost-Accuracy Tradeoff', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3, linestyle='--')
        ax.legend(fontsize=10)

        # Add efficiency region shading
        ax.axhspan(
            max(f1_scores) * 0.9,
            max(f1_scores) * 1.1,
            alpha=0.1,
            color='green',
            label='High Performance'
        )

        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved cost-accuracy plot to: {output_file}")
        plt.close()

    def plot_dual_axis_comparison(self, output_file: str):
        """
        Plot F1 and tokens on dual Y-axes bar chart.

        Args:
            output_file: Path to save figure
        """
        if not self.results:
            print("No results to plot")
            return

        fig, ax1 = plt.subplots(figsize=(12, 6))

        # Sort by F1
        sorted_items = sorted(
            self.results.items(),
            key=lambda x: x[1]['f1']
        )

        names = [item[0] for item in sorted_items]
        f1_scores = [item[1]['f1'] for item in sorted_items]
        avg_tokens = [item[1]['avg_tokens'] for item in sorted_items]

        x = np.arange(len(names))
        width = 0.35

        # F1 bars (left axis)
        color1 = '#3498db'
        bars1 = ax1.bar(
            x - width/2,
            f1_scores,
            width,
            label='F1 Score',
            color=color1,
            alpha=0.8
        )

        ax1.set_xlabel('Baseline Model', fontsize=12, fontweight='bold')
        ax1.set_ylabel('F1 Score', color=color1, fontsize=12, fontweight='bold')
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, rotation=15, ha='right')

        # Tokens line (right axis)
        ax2 = ax1.twinx()
        color2 = '#e74c3c'
        line = ax2.plot(
            x,
            avg_tokens,
            color=color2,
            marker='o',
            linewidth=3,
            markersize=10,
            label='Avg Tokens',
            linestyle='--'
        )

        ax2.set_ylabel('Avg Tokens per Question', color=color2, fontsize=12, fontweight='bold')
        ax2.tick_params(axis='y', labelcolor=color2)

        # Title
        ax1.set_title(
            'Baseline Comparison: F1 Score vs Token Usage',
            fontsize=14,
            fontweight='bold',
            pad=20
        )

        # Combined legend
        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(handles1 + handles2, labels1 + labels2, loc='upper left', fontsize=10)

        # Grid
        ax1.grid(axis='y', alpha=0.3, linestyle='--')

        fig.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved dual-axis comparison to: {output_file}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate and visualize baseline model results'
    )
    parser.add_argument('--gold_file', type=str, required=True,
                       help='Path to HotpotQA gold JSON')
    parser.add_argument('--chunk_map', type=str, required=True,
                       help='Path to chunk mapping JSON')
    parser.add_argument('--results_dir', type=str, default='results/',
                       help='Directory containing baseline result JSONs')
    parser.add_argument('--output_dir', type=str, default='plots/',
                       help='Directory to save plots')
    parser.add_argument('--baselines', nargs='+', default=None,
                       help='List of baseline names to include (if not specified, auto-detect)')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize evaluator
    evaluator = BaselineEvaluator(args.gold_file, args.chunk_map)

    # Auto-detect baseline files
    results_dir = Path(args.results_dir)
    baseline_files = {}

    if args.baselines:
        # Use specified baselines
        for name in args.baselines:
            filepath = results_dir / f"{name}.json"
            if filepath.exists():
                baseline_files[name] = str(filepath)
    else:
        # Auto-detect all baseline_*.json files
        for filepath in results_dir.glob("baseline_*.json"):
            name = filepath.stem  # e.g., "baseline_full_context"
            baseline_files[name] = str(filepath)

    if not baseline_files:
        print("Error: No baseline result files found!")
        print(f"Searched in: {results_dir}")
        print("Expected files like: baseline_full_context.json, baseline_rag_top2.json, etc.")
        sys.exit(1)

    print("=" * 80)
    print("BASELINE EVALUATION AND VISUALIZATION")
    print("=" * 80)
    print(f"Gold file: {args.gold_file}")
    print(f"Chunk map: {args.chunk_map}")
    print(f"Results dir: {args.results_dir}")
    print(f"Output dir: {args.output_dir}")
    print(f"\nFound {len(baseline_files)} baselines:")
    for name in baseline_files:
        print(f"  - {name}")
    print()

    # Evaluate all baselines
    evaluator.evaluate_all(baseline_files)

    # Generate comparison table
    print("\n" + "=" * 80)
    print("COMPARISON TABLE")
    print("=" * 80)
    table = evaluator.generate_comparison_table()
    print(table)

    # Save table to file
    table_file = output_dir / "baseline_comparison.md"
    with open(table_file, 'w') as f:
        f.write("# Baseline Model Comparison\n\n")
        f.write(table)
    print(f"\n✓ Saved comparison table to: {table_file}")

    # Generate plots
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)

    evaluator.plot_f1_comparison(str(output_dir / "baseline_f1_comparison.png"))
    evaluator.plot_cost_accuracy_tradeoff(str(output_dir / "baseline_cost_accuracy.png"))
    evaluator.plot_dual_axis_comparison(str(output_dir / "baseline_dual_axis.png"))

    # Save results to JSON
    results_file = output_dir / "baseline_metrics.json"
    with open(results_file, 'w') as f:
        json.dump(evaluator.results, f, indent=2)
    print(f"\n✓ Saved detailed metrics to: {results_file}")

    print("\n" + "=" * 80)
    print("COMPLETE!")
    print("=" * 80)
    print(f"All outputs saved to: {output_dir}")


if __name__ == '__main__':
    main()
