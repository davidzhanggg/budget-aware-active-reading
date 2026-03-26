#!/usr/bin/env python3
"""
statistical_tests.py

Paired Wilcoxon signed-rank test comparing Token F1 between two prediction files.

Loads both files, aligns records by qid (intersection only), recomputes Token F1
using the official SQuAD/HotpotQA normalisation protocol (verbatim from
compute_sft_metrics.py), then runs scipy.stats.wilcoxon.

Usage:
    python evaluation/statistical_tests.py \\
        --file_a budget-aware-active-reading/evaluation_result_dev_250.json \\
        --file_b budget-aware-active-reading/results_rag.json \\
        --label_a "SFT Active Reader" \\
        --label_b "RAG Baseline (BM25)"
"""

import sys
import json
import re
import string
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.stats import wilcoxon


# ---------------------------------------------------------------------------
# Token F1 — verbatim port of compute_sft_metrics.py
# ---------------------------------------------------------------------------

def _remove_articles(text: str) -> str:
    return re.sub(r"\b(a|an|the)\b", " ", text)

def _whitespace(text: str) -> str:
    return " ".join(text.split())

def _remove_punc(text: str) -> str:
    return "".join(ch for ch in text if ch not in set(string.punctuation))

def normalise(text: str) -> str:
    """Lowercase → strip punctuation → remove articles → collapse whitespace."""
    return _whitespace(_remove_articles(_remove_punc(text.lower())))


def token_f1(prediction: str, ground_truth: str) -> float:
    """
    Token-level F1 (bag-of-words overlap after normalisation).

    Returns 0.0 for yes/no/noanswer mismatches to avoid spurious partial credit.
    Identical to the implementation in compute_sft_metrics.py.
    """
    pred_norm = normalise(prediction)
    gold_norm = normalise(ground_truth)

    # Hard categories: only exact match counts
    if pred_norm in {"yes", "no", "noanswer"} or gold_norm in {"yes", "no", "noanswer"}:
        return float(pred_norm == gold_norm)

    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()

    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    n_common = sum(common.values())

    if n_common == 0:
        return 0.0

    precision = n_common / len(pred_tokens)
    recall    = n_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# File loading
# ---------------------------------------------------------------------------

def load_results(path: Path) -> dict:
    """
    Load a prediction file and return {qid: {"predicted": str, "correct_answer": str}}.

    Handles both wrapped {"results": [...]} and bare [...] formats.
    """
    with open(path) as f:
        data = json.load(f)

    records = data.get("results", data) if isinstance(data, dict) else data

    out = {}
    for r in records:
        qid = r.get("qid") or r.get("id")
        if qid and "predicted" in r and "correct_answer" in r:
            out[qid] = {
                "predicted":      str(r["predicted"]),
                "correct_answer": str(r["correct_answer"]),
            }

    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired Wilcoxon signed-rank test on Token F1 between two prediction files"
    )
    parser.add_argument("--file_a",  required=True,           help="Prediction file for Model A")
    parser.add_argument("--file_b",  required=True,           help="Prediction file for Model B")
    parser.add_argument("--label_a", default="Model A",       help="Display label for Model A")
    parser.add_argument("--label_b", default="Model B",       help="Display label for Model B")
    parser.add_argument("--alpha",   type=float, default=0.05, help="Significance threshold (default: 0.05)")
    args = parser.parse_args()

    path_a = Path(args.file_a)
    path_b = Path(args.file_b)

    for p in (path_a, path_b):
        if not p.exists():
            sys.exit(f"ERROR: File not found: {p}")

    # ── Load ──────────────────────────────────────────────────────────────
    print(f"Loading {path_a.name} ...")
    map_a = load_results(path_a)
    print(f"  {len(map_a)} records loaded")

    print(f"Loading {path_b.name} ...")
    map_b = load_results(path_b)
    print(f"  {len(map_b)} records loaded")

    # ── Align by qid ──────────────────────────────────────────────────────
    common_qids = sorted(set(map_a) & set(map_b))
    n_pairs = len(common_qids)

    if n_pairs == 0:
        sys.exit("ERROR: No shared qids between the two files. Cannot perform paired test.")

    print(f"\nAligned pairs: {n_pairs} (intersection of {len(map_a)} and {len(map_b)})")

    # ── Compute Token F1 arrays ───────────────────────────────────────────
    f1_a = np.array([
        token_f1(map_a[qid]["predicted"], map_a[qid]["correct_answer"])
        for qid in common_qids
    ])
    f1_b = np.array([
        token_f1(map_b[qid]["predicted"], map_b[qid]["correct_answer"])
        for qid in common_qids
    ])

    mean_a  = f1_a.mean()
    mean_b  = f1_b.mean()
    delta   = mean_a - mean_b

    # ── Wilcoxon signed-rank test ─────────────────────────────────────────
    # H₀: median(A - B) = 0
    # H₁: median(A - B) > 0  (one-tailed — we claim A > B)
    warning_msg = None
    try:
        stat, p_value = wilcoxon(f1_a, f1_b, alternative="greater", zero_method="wilcox")
    except ValueError as e:
        # All differences are zero: models are indistinguishable on this sample
        stat, p_value = 0.0, 1.0
        warning_msg = str(e)

    significant = p_value < args.alpha

    # ── Report ────────────────────────────────────────────────────────────
    sep  = "=" * 62
    sep2 = "-" * 62
    W    = 42   # label column width

    print()
    print(sep)
    print("  Paired Wilcoxon Signed-Rank Test  —  Token F1")
    print(sep)
    print(f"  {'File A':<{W}}: {path_a.name}")
    print(f"  {'File B':<{W}}: {path_b.name}")
    print(f"  {'Aligned pairs':<{W}}: {n_pairs} questions")
    print(sep2)
    print(f"  {'Mean Token F1  [' + args.label_a + ']':<{W}}: {mean_a * 100:6.2f}%")
    print(f"  {'Mean Token F1  [' + args.label_b + ']':<{W}}: {mean_b * 100:6.2f}%")
    delta_sign = "+" if delta >= 0 else ""
    print(f"  {chr(916) + ' Mean F1 (A ' + chr(8722) + ' B)':<{W}}: {delta_sign}{delta * 100:.2f} pp")
    print(sep2)
    print(f"  {'Wilcoxon statistic':<{W}}: {stat:.2f}")
    print(f"  {'p-value (one-tailed, H\u2081: A > B)':<{W}}: {p_value:.4f}")
    print(sep2)
    sig_str = "Yes" if significant else "No"
    print(f"  Statistically Significant at \u03b1={args.alpha}: {sig_str}")
    if warning_msg:
        print(f"\n  Warning: {warning_msg}")
    print(sep)


if __name__ == "__main__":
    main()
