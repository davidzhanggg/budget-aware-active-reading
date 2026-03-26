#!/usr/bin/env python3
"""
Comprehensive Evaluation Script for Budget-Aware Active Reading on HotpotQA

This script extends the official HotpotQA evaluation with:
1. Proper handling of HotpotQA gold format (list of dicts)
2. Budget-aware metrics (token efficiency, reduction rate)
3. Retrieval quality metrics (Precision@k, Recall@k, MRR)
4. Chunk-to-supporting-facts mapping
5. Bootstrap confidence intervals
6. Stratification by question type and difficulty
7. Error categorization (retrieval vs reasoning failures)

Usage:
    python evaluate_results.py <prediction_file> <gold_file> [--bootstrap] [--stratify]
"""

import sys
import ujson as json
import re
import string
from collections import Counter, defaultdict
import argparse
import numpy as np
from typing import Dict, List, Tuple, Set, Optional

# Try to import tokenizer utilities for accurate token counting
try:
    from tokenizer_utils import get_tokenizer, count_tokens
    TOKENIZER_AVAILABLE = True
except ImportError:
    TOKENIZER_AVAILABLE = False


# ============================================================================
# PART 1: NORMALIZATION & BASIC METRICS (from official HotpotQA)
# ============================================================================

def normalize_answer(s: str) -> str:
    """Normalize answer string following SQuAD/HotpotQA conventions."""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        # Handle both ASCII and common Unicode punctuation
        exclude = set(string.punctuation)
        # Add common unicode punctuation
        exclude.update(['—', '–', '…', '«', '»', '"', '"', ''', '''])
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Compute exact match score (0 or 1)."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def f1_score(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    """
    Compute F1, precision, and recall at token level.

    Returns:
        (f1, precision, recall) tuple
    """
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0.0, 0.0, 0.0)

    # Handle yes/no/noanswer specially
    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()

    # Handle empty predictions
    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        return ZERO_METRIC

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return ZERO_METRIC

    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)

    return f1, precision, recall


def supporting_facts_score(prediction: List[List], gold: List[List]) -> Tuple[float, float, float, float]:
    """
    Compute EM, F1, precision, and recall for supporting facts.

    Args:
        prediction: List of [title, sent_id] pairs
        gold: List of [title, sent_id] pairs

    Returns:
        (em, f1, precision, recall) tuple
    """
    cur_sp_pred = set(map(tuple, prediction))
    gold_sp_pred = set(map(tuple, gold))

    tp = len(cur_sp_pred & gold_sp_pred)
    fp = len(cur_sp_pred - gold_sp_pred)
    fn = len(gold_sp_pred - cur_sp_pred)

    prec = 1.0 * tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = 1.0 * tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * recall / (prec + recall) if prec + recall > 0 else 0.0
    em = 1.0 if fp + fn == 0 else 0.0

    return em, f1, prec, recall


# ============================================================================
# PART 2: CHUNK-BASED RETRIEVAL METRICS
# ============================================================================

def compute_chunk_recall(
    predicted_chunks: List[str],
    gold_supporting_facts: List[List],
    chunk_to_sentences_map: Dict[str, Set[Tuple[str, int]]]
) -> Tuple[float, float, float]:
    """
    Compute precision, recall, and F1 for chunk-level retrieval.

    Args:
        predicted_chunks: List of chunk IDs selected by model
        gold_supporting_facts: List of [title, sent_id] pairs from gold
        chunk_to_sentences_map: Maps chunk_id -> set of (title, sent_id) tuples

    Returns:
        (precision, recall, f1) tuple
    """
    if not gold_supporting_facts or not predicted_chunks:
        return 0.0, 0.0, 0.0

    gold_sentences = set(tuple(sf) for sf in gold_supporting_facts)
    retrieved_sentences = set()

    for chunk_id in predicted_chunks:
        if chunk_id in chunk_to_sentences_map:
            retrieved_sentences.update(chunk_to_sentences_map[chunk_id])

    if not retrieved_sentences:
        return 0.0, 0.0, 0.0

    intersection = gold_sentences & retrieved_sentences

    precision = len(intersection) / len(retrieved_sentences)
    recall = len(intersection) / len(gold_sentences)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return precision, recall, f1


def compute_retrieval_metrics_at_k(
    predicted_chunks: List[str],
    gold_supporting_facts: List[List],
    chunk_to_sentences_map: Dict[str, Set[Tuple[str, int]]],
    k_values: List[int] = [1, 3, 5, 10]
) -> Dict[str, float]:
    """
    Compute Precision@k, Recall@k for various k values.

    Returns:
        Dictionary with keys like 'precision@3', 'recall@5', etc.
    """
    metrics = {}
    gold_sentences = set(tuple(sf) for sf in gold_supporting_facts)

    for k in k_values:
        if k > len(predicted_chunks):
            continue

        topk_chunks = predicted_chunks[:k]
        retrieved_sentences = set()

        for chunk_id in topk_chunks:
            if chunk_id in chunk_to_sentences_map:
                retrieved_sentences.update(chunk_to_sentences_map[chunk_id])

        if retrieved_sentences:
            intersection = gold_sentences & retrieved_sentences
            metrics[f'precision@{k}'] = len(intersection) / len(retrieved_sentences)
            metrics[f'recall@{k}'] = len(intersection) / len(gold_sentences)
        else:
            metrics[f'precision@{k}'] = 0.0
            metrics[f'recall@{k}'] = 0.0

    return metrics


def compute_mrr(
    predicted_chunks: List[str],
    gold_supporting_facts: List[List],
    chunk_to_sentences_map: Dict[str, Set[Tuple[str, int]]]
) -> float:
    """
    Compute Mean Reciprocal Rank: 1/rank of first relevant chunk.

    A chunk is relevant if it contains at least one gold supporting fact.
    """
    if not gold_supporting_facts or not predicted_chunks:
        return 0.0

    gold_sentences = set(tuple(sf) for sf in gold_supporting_facts)

    for rank, chunk_id in enumerate(predicted_chunks, start=1):
        if chunk_id in chunk_to_sentences_map:
            chunk_sentences = chunk_to_sentences_map[chunk_id]
            if chunk_sentences & gold_sentences:  # Contains at least one gold fact
                return 1.0 / rank

    return 0.0  # No relevant chunk found


# ============================================================================
# PART 3: TOKEN COUNTING & BUDGET METRICS
# ============================================================================

def count_tokens_simple(text: str, tokenizer=None) -> int:
    """
    Count tokens in text.

    Uses real tokenizer if available and provided, otherwise falls back to
    whitespace-based counting.

    Args:
        text: Input text
        tokenizer: Optional tokenizer from tokenizer_utils

    Returns:
        Token count
    """
    if tokenizer is not None and TOKENIZER_AVAILABLE:
        return count_tokens(text, tokenizer=tokenizer)
    return len(text.split())


def count_tokens_in_context(context: List[List]) -> int:
    """
    Count tokens in HotpotQA context.

    Args:
        context: List of [title, [sent1, sent2, ...]] pairs

    Returns:
        Total token count
    """
    total = 0
    for title, sentences in context:
        total += count_tokens_simple(title)
        for sent in sentences:
            total += count_tokens_simple(sent)
    return total


def compute_gold_tokens(gold_entry: Dict) -> int:
    """
    Count tokens in only the gold supporting facts (optimal retrieval).

    Args:
        gold_entry: Single entry from HotpotQA gold file

    Returns:
        Token count in supporting facts only
    """
    supporting_facts = gold_entry['supporting_facts']
    context = gold_entry['context']

    # Build lookup: title -> sentences
    context_lookup = {title: sentences for title, sentences in context}

    total = 0
    for title, sent_id in supporting_facts:
        if title in context_lookup and sent_id < len(context_lookup[title]):
            total += count_tokens_simple(context_lookup[title][sent_id])
            total += count_tokens_simple(title)  # Count title too

    return total


def compute_budget_metrics(
    predictions: Dict,
    gold: List[Dict],
    chunk_to_text_map: Optional[Dict[str, str]] = None
) -> Dict[str, float]:
    """
    Compute token-based budget metrics.

    Args:
        predictions: Prediction dict with 'chunks' and optional 'tokens_used'
        gold: List of gold entries
        chunk_to_text_map: Optional map from chunk_id to actual text for accurate counting

    Returns:
        Dictionary with 'token_reduction_rate', 'avg_tokens_used', etc.
    """
    metrics = {
        'total_tokens_used': 0,
        'total_full_context_tokens': 0,
        'total_gold_tokens': 0,
        'avg_tokens_per_question': 0.0,
        'token_reduction_rate': 0.0,
    }

    if 'chunks' not in predictions:
        return metrics

    gold_lookup = {entry['_id']: entry for entry in gold}

    for qid, pred_chunks in predictions['chunks'].items():
        if qid not in gold_lookup:
            continue

        gold_entry = gold_lookup[qid]

        # Full context tokens
        full_tokens = count_tokens_in_context(gold_entry['context'])
        metrics['total_full_context_tokens'] += full_tokens

        # Gold tokens (optimal)
        gold_tokens = compute_gold_tokens(gold_entry)
        metrics['total_gold_tokens'] += gold_tokens

        # Actual tokens used
        if 'tokens_used' in predictions and qid in predictions['tokens_used']:
            actual_tokens = predictions['tokens_used'][qid]
        elif chunk_to_text_map:
            actual_tokens = sum(count_tokens_simple(chunk_to_text_map.get(cid, ''))
                              for cid in pred_chunks)
        else:
            # Estimate based on number of chunks (rough approximation)
            actual_tokens = len(pred_chunks) * 200  # ~200 tokens per chunk average

        metrics['total_tokens_used'] += actual_tokens

    # Compute averages and rates
    n_questions = len(predictions['chunks'])
    if n_questions > 0:
        metrics['avg_tokens_per_question'] = metrics['total_tokens_used'] / n_questions

        if metrics['total_full_context_tokens'] > 0:
            metrics['token_reduction_rate'] = 1.0 - (
                metrics['total_tokens_used'] / metrics['total_full_context_tokens']
            )

    return metrics


# ============================================================================
# PART 4: ERROR CATEGORIZATION
# ============================================================================

def categorize_error(
    qid: str,
    pred_answer: str,
    gold_answer: str,
    pred_chunks: List[str],
    gold_supporting_facts: List[List],
    chunk_to_sentences_map: Dict[str, Set[Tuple[str, int]]]
) -> str:
    """
    Categorize failure type for error analysis.

    Returns:
        One of: 'correct', 'retrieval_failure', 'reasoning_failure', 'partial_retrieval'
    """
    # Check if answer is correct
    if exact_match_score(pred_answer, gold_answer) == 1.0:
        return 'correct'

    # Check retrieval quality
    gold_sentences = set(tuple(sf) for sf in gold_supporting_facts)
    retrieved_sentences = set()

    for chunk_id in pred_chunks:
        if chunk_id in chunk_to_sentences_map:
            retrieved_sentences.update(chunk_to_sentences_map[chunk_id])

    overlap = gold_sentences & retrieved_sentences
    recall = len(overlap) / len(gold_sentences) if gold_sentences else 0.0

    if recall == 0.0:
        return 'retrieval_failure'  # Didn't retrieve any relevant chunks
    elif recall < 1.0:
        return 'partial_retrieval'  # Retrieved some but not all supporting facts
    else:
        return 'reasoning_failure'  # Retrieved all facts but still got answer wrong


# ============================================================================
# PART 5: BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================================

def bootstrap_metric(
    predictions: Dict,
    gold: List[Dict],
    metric_fn,
    n_iterations: int = 1000,
    confidence: float = 0.95
) -> Tuple[float, float, float]:
    """
    Compute confidence interval for a metric using bootstrap resampling.

    Args:
        predictions: Prediction dictionary
        gold: List of gold entries
        metric_fn: Function that takes (predictions, gold) and returns a metric value
        n_iterations: Number of bootstrap samples
        confidence: Confidence level (e.g., 0.95 for 95% CI)

    Returns:
        (mean, lower_bound, upper_bound) tuple
    """
    np.random.seed(42)  # For reproducibility

    n_samples = len(gold)
    bootstrap_scores = []

    for _ in range(n_iterations):
        # Resample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        sampled_gold = [gold[i] for i in indices]

        # Compute metric on this sample
        score = metric_fn(predictions, sampled_gold)
        bootstrap_scores.append(score)

    bootstrap_scores = np.array(bootstrap_scores)
    mean = np.mean(bootstrap_scores)

    # Compute percentile-based confidence interval
    alpha = 1 - confidence
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100

    lower = np.percentile(bootstrap_scores, lower_percentile)
    upper = np.percentile(bootstrap_scores, upper_percentile)

    return mean, lower, upper


# ============================================================================
# PART 6: MAIN EVALUATION FUNCTION
# ============================================================================

def evaluate_comprehensive(
    prediction_file: str,
    gold_file: str,
    chunk_map_file: Optional[str] = None,
    do_bootstrap: bool = False,
    stratify: bool = False,
    model_name: Optional[str] = None
) -> Dict:
    """
    Comprehensive evaluation combining all metrics.

    Args:
        prediction_file: JSON file with predictions
        gold_file: JSON file with gold data (HotpotQA format)
        chunk_map_file: Optional JSON file mapping chunk_ids to (title, sent_id) tuples
        do_bootstrap: Whether to compute confidence intervals
        stratify: Whether to report metrics by question type
        model_name: Optional model name for accurate tokenization (e.g., 'gpt-3.5-turbo')

    Returns:
        Dictionary with all metrics
    """
    # Initialize tokenizer if model_name provided
    tokenizer = None
    if model_name and TOKENIZER_AVAILABLE:
        try:
            tokenizer = get_tokenizer(model_name)
            print(f"Using tokenizer for model: {model_name}")
        except Exception as e:
            print(f"Warning: Failed to initialize tokenizer for {model_name}: {e}")
            print("Falling back to whitespace-based counting")
    # Load files
    with open(prediction_file) as f:
        predictions = json.load(f)
    with open(gold_file) as f:
        gold = json.load(f)

    # Validate prediction format
    required_keys = ['answer']
    for key in required_keys:
        if key not in predictions:
            raise ValueError(f"Prediction file missing required key: '{key}'")

    # Load chunk mapping if provided
    chunk_to_sentences_map = {}
    if chunk_map_file:
        with open(chunk_map_file) as f:
            chunk_map = json.load(f)
            # Convert to set of tuples for faster lookup
            chunk_to_sentences_map = {
                cid: set(tuple(sf) for sf in sfs)
                for cid, sfs in chunk_map.items()
            }

    # Build lookup for gold data
    gold_lookup = {entry['_id']: entry for entry in gold}

    # Initialize metrics
    metrics = {
        'em': 0.0,
        'f1': 0.0,
        'prec': 0.0,
        'recall': 0.0,
        'sp_em': 0.0,
        'sp_f1': 0.0,
        'sp_prec': 0.0,
        'sp_recall': 0.0,
        'joint_em': 0.0,
        'joint_f1': 0.0,
        'joint_prec': 0.0,
        'joint_recall': 0.0,
    }

    # Chunk-based metrics
    chunk_metrics = {
        'chunk_prec': 0.0,
        'chunk_recall': 0.0,
        'chunk_f1': 0.0,
        'mrr': 0.0,
    }

    # Error categorization
    error_counts = defaultdict(int)

    # Stratified metrics
    stratified_metrics = defaultdict(lambda: defaultdict(float))
    stratified_counts = defaultdict(int)

    # Per-question metrics for detailed analysis
    per_question_results = []

    n_questions = len(gold)
    n_evaluated = 0

    # Evaluate each question
    for gold_entry in gold:
        qid = gold_entry['_id']
        gold_answer = gold_entry['answer']
        gold_sp = gold_entry['supporting_facts']
        question_type = gold_entry.get('type', 'unknown')
        question_level = gold_entry.get('level', 'unknown')

        # Check if prediction exists
        if qid not in predictions['answer']:
            print(f"Warning: Missing prediction for question {qid}")
            continue

        pred_answer = predictions['answer'][qid]
        n_evaluated += 1

        # Answer metrics
        em = exact_match_score(pred_answer, gold_answer)
        f1, prec, recall = f1_score(pred_answer, gold_answer)

        metrics['em'] += em
        metrics['f1'] += f1
        metrics['prec'] += prec
        metrics['recall'] += recall

        # Supporting facts metrics (if available)
        sp_em, sp_f1, sp_prec, sp_recall = 0.0, 0.0, 0.0, 0.0
        if 'sp' in predictions and qid in predictions['sp']:
            pred_sp = predictions['sp'][qid]
            sp_em, sp_f1, sp_prec, sp_recall = supporting_facts_score(pred_sp, gold_sp)

            metrics['sp_em'] += sp_em
            metrics['sp_f1'] += sp_f1
            metrics['sp_prec'] += sp_prec
            metrics['sp_recall'] += sp_recall

            # Joint metrics
            joint_prec = prec * sp_prec
            joint_recall = recall * sp_recall
            joint_f1 = 2 * joint_prec * joint_recall / (joint_prec + joint_recall) if joint_prec + joint_recall > 0 else 0.0
            joint_em = em * sp_em

            metrics['joint_em'] += joint_em
            metrics['joint_f1'] += joint_f1
            metrics['joint_prec'] += joint_prec
            metrics['joint_recall'] += joint_recall

        # Chunk-based retrieval metrics (if available)
        if 'chunks' in predictions and qid in predictions['chunks'] and chunk_to_sentences_map:
            pred_chunks = predictions['chunks'][qid]

            # Chunk recall/precision
            chunk_prec, chunk_rec, chunk_f1 = compute_chunk_recall(
                pred_chunks, gold_sp, chunk_to_sentences_map
            )
            chunk_metrics['chunk_prec'] += chunk_prec
            chunk_metrics['chunk_recall'] += chunk_rec
            chunk_metrics['chunk_f1'] += chunk_f1

            # MRR
            mrr = compute_mrr(pred_chunks, gold_sp, chunk_to_sentences_map)
            chunk_metrics['mrr'] += mrr

            # Error categorization
            error_type = categorize_error(
                qid, pred_answer, gold_answer, pred_chunks, gold_sp, chunk_to_sentences_map
            )
            error_counts[error_type] += 1

        # Stratified metrics
        if stratify:
            stratified_metrics[question_type]['em'] += em
            stratified_metrics[question_type]['f1'] += f1
            stratified_metrics[question_level]['em'] += em
            stratified_metrics[question_level]['f1'] += f1
            stratified_counts[question_type] += 1
            stratified_counts[question_level] += 1

        # Store per-question result
        per_question_results.append({
            'qid': qid,
            'em': em,
            'f1': f1,
            'sp_f1': sp_f1,
            'chunk_recall': chunk_rec if 'chunks' in predictions else None,
        })

    # Normalize metrics
    for key in metrics:
        metrics[key] /= n_evaluated

    for key in chunk_metrics:
        chunk_metrics[key] /= n_evaluated

    # Add chunk metrics to main metrics
    metrics.update(chunk_metrics)

    # Compute budget metrics
    if 'chunks' in predictions:
        budget_metrics = compute_budget_metrics(predictions, gold)
        metrics.update(budget_metrics)

        # Compute token efficiency: F1 per 1000 tokens
        if metrics['total_tokens_used'] > 0:
            metrics['token_efficiency'] = metrics['f1'] / (metrics['total_tokens_used'] / 1000.0)

    # Error analysis
    metrics['error_analysis'] = dict(error_counts)

    # Stratified metrics
    if stratify:
        for category, counts in stratified_counts.items():
            if counts > 0:
                for metric_name in ['em', 'f1']:
                    stratified_metrics[category][metric_name] /= counts
        metrics['stratified'] = dict(stratified_metrics)

    # Bootstrap confidence intervals (optional, computationally expensive)
    if do_bootstrap:
        print("Computing bootstrap confidence intervals (this may take a minute)...")

        def f1_metric_fn(preds, gold_sample):
            total_f1 = 0.0
            for entry in gold_sample:
                qid = entry['_id']
                if qid in preds['answer']:
                    f1, _, _ = f1_score(preds['answer'][qid], entry['answer'])
                    total_f1 += f1
            return total_f1 / len(gold_sample)

        f1_mean, f1_lower, f1_upper = bootstrap_metric(predictions, gold, f1_metric_fn)
        metrics['f1_ci'] = {'mean': f1_mean, 'lower': f1_lower, 'upper': f1_upper}

    # Add metadata
    metrics['n_questions_gold'] = n_questions
    metrics['n_questions_evaluated'] = n_evaluated
    metrics['coverage'] = n_evaluated / n_questions

    return metrics


# ============================================================================
# PART 7: COMMAND LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Comprehensive evaluation for Budget-Aware Active Reading on HotpotQA'
    )
    parser.add_argument('prediction_file', type=str, help='Path to prediction JSON file')
    parser.add_argument('gold_file', type=str, help='Path to gold JSON file')
    parser.add_argument('--chunk_map', type=str, default=None,
                       help='Path to chunk mapping JSON file (chunk_id -> supporting facts)')
    parser.add_argument('--bootstrap', action='store_true',
                       help='Compute bootstrap confidence intervals')
    parser.add_argument('--stratify', action='store_true',
                       help='Report metrics by question type and difficulty')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save detailed metrics JSON')
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed per-question results')
    parser.add_argument('--model_name', type=str, default=None,
                       help='Model name for accurate tokenization (e.g., gpt-3.5-turbo, meta-llama/Llama-2-7b)')

    args = parser.parse_args()

    # Run evaluation
    print(f"Evaluating predictions from: {args.prediction_file}")
    print(f"Against gold data: {args.gold_file}")
    print("-" * 80)

    metrics = evaluate_comprehensive(
        args.prediction_file,
        args.gold_file,
        chunk_map_file=args.chunk_map,
        do_bootstrap=args.bootstrap,
        stratify=args.stratify,
        model_name=args.model_name
    )

    # Print results
    print("\n" + "=" * 80)
    print("ANSWER METRICS")
    print("=" * 80)
    print(f"Exact Match (EM):        {metrics['em']:.4f}")
    print(f"F1 Score:                {metrics['f1']:.4f}")
    print(f"Precision:               {metrics['prec']:.4f}")
    print(f"Recall:                  {metrics['recall']:.4f}")

    if 'f1_ci' in metrics:
        print(f"F1 95% CI:               [{metrics['f1_ci']['lower']:.4f}, {metrics['f1_ci']['upper']:.4f}]")

    if metrics.get('sp_f1', 0) > 0:
        print("\n" + "=" * 80)
        print("SUPPORTING FACTS METRICS")
        print("=" * 80)
        print(f"SP Exact Match:          {metrics['sp_em']:.4f}")
        print(f"SP F1 Score:             {metrics['sp_f1']:.4f}")
        print(f"SP Precision:            {metrics['sp_prec']:.4f}")
        print(f"SP Recall:               {metrics['sp_recall']:.4f}")

        print("\n" + "=" * 80)
        print("JOINT METRICS (Answer + Supporting Facts)")
        print("=" * 80)
        print(f"Joint EM:                {metrics['joint_em']:.4f}")
        print(f"Joint F1:                {metrics['joint_f1']:.4f}")

    if metrics.get('chunk_f1', 0) > 0:
        print("\n" + "=" * 80)
        print("CHUNK-LEVEL RETRIEVAL METRICS")
        print("=" * 80)
        print(f"Chunk Precision:         {metrics['chunk_prec']:.4f}")
        print(f"Chunk Recall:            {metrics['chunk_recall']:.4f}")
        print(f"Chunk F1:                {metrics['chunk_f1']:.4f}")
        print(f"Mean Reciprocal Rank:    {metrics['mrr']:.4f}")

    if 'total_tokens_used' in metrics and metrics['total_tokens_used'] > 0:
        print("\n" + "=" * 80)
        print("BUDGET METRICS")
        print("=" * 80)
        print(f"Total Tokens Used:       {metrics['total_tokens_used']:,}")
        print(f"Total Full Context:      {metrics['total_full_context_tokens']:,}")
        print(f"Total Gold Tokens:       {metrics['total_gold_tokens']:,}")
        print(f"Avg Tokens/Question:     {metrics['avg_tokens_per_question']:.1f}")
        print(f"Token Reduction Rate:    {metrics['token_reduction_rate']:.4f} ({metrics['token_reduction_rate']*100:.1f}%)")
        if 'token_efficiency' in metrics:
            print(f"Token Efficiency:        {metrics['token_efficiency']:.6f} (F1 per 1K tokens)")

    if 'error_analysis' in metrics and metrics['error_analysis']:
        print("\n" + "=" * 80)
        print("ERROR ANALYSIS")
        print("=" * 80)
        for error_type, count in sorted(metrics['error_analysis'].items()):
            pct = 100.0 * count / metrics['n_questions_evaluated']
            print(f"{error_type:25s} {count:5d} ({pct:5.1f}%)")

    if 'stratified' in metrics:
        print("\n" + "=" * 80)
        print("STRATIFIED METRICS")
        print("=" * 80)
        for category, cat_metrics in sorted(metrics['stratified'].items()):
            print(f"\n{category}:")
            for metric_name, value in sorted(cat_metrics.items()):
                print(f"  {metric_name:20s} {value:.4f}")

    print("\n" + "=" * 80)
    print(f"Evaluated {metrics['n_questions_evaluated']} / {metrics['n_questions_gold']} questions")
    print("=" * 80)

    # Save detailed results if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nDetailed metrics saved to: {args.output}")


if __name__ == '__main__':
    main()
