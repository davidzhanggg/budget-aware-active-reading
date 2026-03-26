#!/usr/bin/env python3
"""
Model Comparison Utility

Compare evaluation results from multiple models/experiments side-by-side.
Generates comparison tables and visualizations.

Usage:
    python compare_models.py \
        --results result1.json result2.json result3.json \
        --names "Model A" "Model B" "Model C" \
        --output comparison.txt
"""

import argparse
import json
from typing import List, Dict
from pathlib import Path


class ModelComparison:
    """Compare evaluation results from multiple models."""

    def __init__(self, result_files: List[str], model_names: List[str]):
        """
        Args:
            result_files: Paths to evaluation result JSON files
            model_names: Human-readable names for each model
        """
        self.result_files = result_files
        self.model_names = model_names
        self.results = []

        # Load all results
        for i, (filepath, name) in enumerate(zip(result_files, model_names)):
            with open(filepath) as f:
                data = json.load(f)
                data['_name'] = name
                data['_index'] = i
                self.results.append(data)

    def format_value(self, value, metric_type='default'):
        """Format value for display."""
        if value is None or (isinstance(value, float) and value == 0.0):
            return "-"

        if metric_type == 'percentage':
            return f"{value*100:6.2f}%"
        elif metric_type == 'integer':
            return f"{int(value):>8,}"
        elif metric_type == 'float':
            return f"{value:>8.4f}"
        else:
            return f"{value:>8.4f}"

    def print_comparison_table(self, metrics_to_compare: List[tuple]):
        """
        Print a comparison table.

        Args:
            metrics_to_compare: List of (metric_name, display_name, format_type) tuples
        """
        # Header
        print("\n" + "=" * 100)
        print("MODEL COMPARISON")
        print("=" * 100)

        # Column widths
        metric_col_width = 35
        value_col_width = 12

        # Print table header
        header = f"{'Metric':<{metric_col_width}}"
        for name in self.model_names:
            header += f"{name:>{value_col_width}}"
        print(header)
        print("-" * 100)

        # Print each metric
        for metric_key, display_name, format_type in metrics_to_compare:
            row = f"{display_name:<{metric_col_width}}"

            values = []
            for result in self.results:
                value = result.get(metric_key, None)
                values.append(value)
                formatted = self.format_value(value, format_type)
                row += f"{formatted:>{value_col_width}}"

            print(row)

            # Add best indicator (if applicable)
            if format_type in ['float', 'percentage'] and any(v is not None and v > 0 for v in values):
                best_idx = max(range(len(values)),
                             key=lambda i: values[i] if values[i] is not None else -float('inf'))
                indicator_row = " " * metric_col_width
                for i in range(len(values)):
                    marker = "★ BEST" if i == best_idx else ""
                    indicator_row += f"{marker:>{value_col_width}}"
                print(indicator_row)

        print("=" * 100)

    def print_full_comparison(self):
        """Print comprehensive comparison across all major metrics."""

        # Define metric groups
        answer_metrics = [
            ('em', 'Exact Match (EM)', 'float'),
            ('f1', 'F1 Score', 'float'),
            ('prec', 'Precision', 'float'),
            ('recall', 'Recall', 'float'),
        ]

        print("\n" + "=" * 100)
        print("ANSWER QUALITY METRICS")
        print("=" * 100)
        self.print_metrics_group(answer_metrics)

        # Supporting facts metrics
        sp_metrics = [
            ('sp_em', 'SP Exact Match', 'float'),
            ('sp_f1', 'SP F1 Score', 'float'),
            ('sp_prec', 'SP Precision', 'float'),
            ('sp_recall', 'SP Recall', 'float'),
        ]

        if any(result.get('sp_f1', 0) > 0 for result in self.results):
            print("\n" + "=" * 100)
            print("SUPPORTING FACTS METRICS")
            print("=" * 100)
            self.print_metrics_group(sp_metrics)

            # Joint metrics
            joint_metrics = [
                ('joint_em', 'Joint EM', 'float'),
                ('joint_f1', 'Joint F1', 'float'),
                ('joint_prec', 'Joint Precision', 'float'),
                ('joint_recall', 'Joint Recall', 'float'),
            ]
            print("\n" + "=" * 100)
            print("JOINT METRICS (Answer + SP)")
            print("=" * 100)
            self.print_metrics_group(joint_metrics)

        # Retrieval metrics
        retrieval_metrics = [
            ('chunk_prec', 'Chunk Precision', 'float'),
            ('chunk_recall', 'Chunk Recall', 'float'),
            ('chunk_f1', 'Chunk F1', 'float'),
            ('mrr', 'Mean Reciprocal Rank', 'float'),
        ]

        if any(result.get('chunk_f1', 0) > 0 for result in self.results):
            print("\n" + "=" * 100)
            print("CHUNK-LEVEL RETRIEVAL METRICS")
            print("=" * 100)
            self.print_metrics_group(retrieval_metrics)

        # Budget metrics
        budget_metrics = [
            ('total_tokens_used', 'Total Tokens Used', 'integer'),
            ('avg_tokens_per_question', 'Avg Tokens/Question', 'float'),
            ('token_reduction_rate', 'Token Reduction Rate', 'percentage'),
            ('token_efficiency', 'Token Efficiency (F1/1K)', 'float'),
        ]

        if any(result.get('total_tokens_used', 0) > 0 for result in self.results):
            print("\n" + "=" * 100)
            print("BUDGET METRICS")
            print("=" * 100)
            self.print_metrics_group(budget_metrics)

        # Coverage
        coverage_metrics = [
            ('n_questions_gold', 'Questions in Gold', 'integer'),
            ('n_questions_evaluated', 'Questions Evaluated', 'integer'),
            ('coverage', 'Coverage', 'percentage'),
        ]

        print("\n" + "=" * 100)
        print("COVERAGE")
        print("=" * 100)
        self.print_metrics_group(coverage_metrics)

    def print_metrics_group(self, metrics: List[tuple]):
        """Print a group of metrics in table format."""
        metric_col_width = 35
        value_col_width = 12

        # Print table header
        header = f"{'Metric':<{metric_col_width}}"
        for name in self.model_names:
            header += f"{name:>{value_col_width}}"
        print(header)
        print("-" * 100)

        # Print each metric
        for metric_key, display_name, format_type in metrics:
            row = f"{display_name:<{metric_col_width}}"

            values = []
            for result in self.results:
                value = result.get(metric_key, None)
                values.append(value)
                formatted = self.format_value(value, format_type)
                row += f"{formatted:>{value_col_width}}"

            print(row)

            # Highlight best (for appropriate metrics)
            if format_type in ['float', 'percentage']:
                # Determine if higher is better
                higher_is_better = metric_key not in ['avg_tokens_per_question', 'total_tokens_used']

                valid_values = [(i, v) for i, v in enumerate(values)
                              if v is not None and v > 0]

                if valid_values:
                    if higher_is_better:
                        best_idx = max(valid_values, key=lambda x: x[1])[0]
                    else:
                        best_idx = min(valid_values, key=lambda x: x[1])[0]

                    indicator_row = " " * metric_col_width
                    for i in range(len(values)):
                        marker = "★" if i == best_idx else ""
                        indicator_row += f"{marker:>{value_col_width}}"
                    print(indicator_row)

    def compute_pareto_frontier(self) -> List[int]:
        """
        Compute Pareto frontier for F1 vs tokens tradeoff.

        A model is on the Pareto frontier if no other model has both:
        - Higher F1 score
        - Lower token usage

        Returns:
            List of indices of models on the Pareto frontier
        """
        pareto_indices = []

        for i, result_i in enumerate(self.results):
            f1_i = result_i.get('f1', 0)
            tokens_i = result_i.get('avg_tokens_per_question', float('inf'))

            is_pareto = True

            for j, result_j in enumerate(self.results):
                if i == j:
                    continue

                f1_j = result_j.get('f1', 0)
                tokens_j = result_j.get('avg_tokens_per_question', float('inf'))

                # Check if j dominates i
                if f1_j >= f1_i and tokens_j <= tokens_i and (f1_j > f1_i or tokens_j < tokens_i):
                    is_pareto = False
                    break

            if is_pareto:
                pareto_indices.append(i)

        return pareto_indices

    def print_pareto_analysis(self):
        """Print Pareto frontier analysis."""
        pareto_indices = self.compute_pareto_frontier()

        print("\n" + "=" * 100)
        print("PARETO FRONTIER ANALYSIS (F1 vs Tokens)")
        print("=" * 100)
        print("\nModels on the Pareto frontier (optimal F1/tokens tradeoff):")

        for idx in pareto_indices:
            result = self.results[idx]
            name = result['_name']
            f1 = result.get('f1', 0)
            tokens = result.get('avg_tokens_per_question', 0)
            efficiency = result.get('token_efficiency', 0)

            print(f"  ★ {name:20s}  F1={f1:.4f}  Tokens={tokens:.1f}  Efficiency={efficiency:.6f}")

        print("\nDominated models (suboptimal tradeoff):")
        for i, result in enumerate(self.results):
            if i not in pareto_indices:
                name = result['_name']
                f1 = result.get('f1', 0)
                tokens = result.get('avg_tokens_per_question', 0)
                efficiency = result.get('token_efficiency', 0)

                print(f"    {name:20s}  F1={f1:.4f}  Tokens={tokens:.1f}  Efficiency={efficiency:.6f}")

    def generate_latex_table(self) -> str:
        """Generate LaTeX table for papers."""
        latex = "\\begin{table}[t]\n"
        latex += "\\centering\n"
        latex += "\\caption{Model Comparison on HotpotQA}\n"
        latex += "\\label{tab:comparison}\n"
        latex += "\\begin{tabular}{l" + "r" * len(self.model_names) + "}\n"
        latex += "\\toprule\n"

        # Header
        latex += "Metric & " + " & ".join(self.model_names) + " \\\\\n"
        latex += "\\midrule\n"

        # Key metrics
        key_metrics = [
            ('f1', 'F1 Score', 'float'),
            ('em', 'Exact Match', 'float'),
            ('sp_f1', 'SP F1', 'float'),
            ('joint_f1', 'Joint F1', 'float'),
            ('chunk_recall', 'Chunk Recall', 'float'),
            ('avg_tokens_per_question', 'Avg Tokens', 'float'),
            ('token_reduction_rate', 'Reduction', 'percentage'),
        ]

        for metric_key, display_name, format_type in key_metrics:
            values = []
            for result in self.results:
                value = result.get(metric_key, None)
                if value is not None:
                    if format_type == 'percentage':
                        values.append(f"{value*100:.1f}\\%")
                    else:
                        values.append(f"{value:.3f}")
                else:
                    values.append("-")

            latex += f"{display_name} & " + " & ".join(values) + " \\\\\n"

        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"

        return latex

    def save_report(self, output_file: str):
        """Save comparison report to file."""
        with open(output_file, 'w') as f:
            # Redirect print to file
            import sys
            old_stdout = sys.stdout
            sys.stdout = f

            self.print_full_comparison()
            self.print_pareto_analysis()

            print("\n" + "=" * 100)
            print("LATEX TABLE")
            print("=" * 100)
            print(self.generate_latex_table())

            sys.stdout = old_stdout

        print(f"\n✓ Comparison report saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Compare evaluation results from multiple models'
    )
    parser.add_argument('--results', nargs='+', required=True,
                       help='Paths to evaluation result JSON files')
    parser.add_argument('--names', nargs='+', required=True,
                       help='Names for each model (must match number of result files)')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save comparison report (optional)')
    parser.add_argument('--latex', action='store_true',
                       help='Generate LaTeX table')

    args = parser.parse_args()

    # Validate
    if len(args.results) != len(args.names):
        print(f"Error: Number of result files ({len(args.results)}) must match number of names ({len(args.names)})")
        return

    # Create comparison
    comparison = ModelComparison(args.results, args.names)

    # Print to console
    comparison.print_full_comparison()
    comparison.print_pareto_analysis()

    if args.latex:
        print("\n" + "=" * 100)
        print("LATEX TABLE")
        print("=" * 100)
        print(comparison.generate_latex_table())

    # Save report if requested
    if args.output:
        comparison.save_report(args.output)


if __name__ == '__main__':
    main()
