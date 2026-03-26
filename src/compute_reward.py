"""
compute_reward.py - Reward Function for GRPO Training
=====================================================

Reward Components:
1. F1 Score (correctness) - main signal
2. Efficiency Penalty (reading too many chunks)
3. Verbosity Penalty (rambling answers)
"""

import re
import string
from collections import Counter
from typing import Dict, List


def normalize_answer(s: str) -> str:
    """
    Normalize answer for F1 calculation
    (Standard HotpotQA normalization)
    """
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    if not isinstance(s, str):
        s = str(s)
    
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_f1(gold_answer: str, predicted_answer: str) -> float:
    """
    Compute token-level F1 score between gold and predicted answers
    
    This is the OFFICIAL HotpotQA metric.
    
    Returns:
        F1 score between 0.0 and 1.0
    """
    gold_toks = normalize_answer(gold_answer).split()
    pred_toks = normalize_answer(predicted_answer).split()
    
    # Handle edge cases
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return float(gold_toks == pred_toks)
    
    # Count common tokens
    common = Counter(gold_toks) & Counter(pred_toks)
    num_same = sum(common.values())
    
    if num_same == 0:
        return 0.0
    
    # Calculate precision and recall
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    
    # F1 score
    f1 = (2 * precision * recall) / (precision + recall)
    
    return f1


def compute_efficiency_penalty(
    chunks_read: List[int],
    total_chunks: int,
    budget: int = 3
) -> float:
    """
    Penalize reading too many chunks
    
    Args:
        chunks_read: List of chunk IDs that were read
        total_chunks: Total chunks available
        budget: Target number of chunks (default: 3)
    
    Returns:
        Penalty between 0.0 (efficient) and 1.0 (inefficient)
    """
    num_read = len(chunks_read)
    
    if num_read <= budget:
        # Within budget - no penalty
        return 0.0
    
    # Over budget - linear penalty
    # Reading all chunks → penalty = 1.0
    excess = num_read - budget
    max_excess = total_chunks - budget
    
    if max_excess <= 0:
        return 0.0
    
    penalty = excess / max_excess
    
    return min(penalty, 1.0)


def compute_verbosity_penalty(
    predicted_answer: str,
    max_words: int = 15
) -> float:
    """
    Penalize rambling answers
    
    HotpotQA answers are typically short (1-5 words).
    Discourage the model from outputting paragraphs.
    
    Args:
        predicted_answer: The answer the model generated
        max_words: Maximum reasonable answer length (default: 15)
    
    Returns:
        Penalty between 0.0 (concise) and 1.0 (rambling)
    """
    # Count words
    words = predicted_answer.split()
    num_words = len(words)
    
    if num_words <= max_words:
        # Concise answer - no penalty
        return 0.0
    
    # Verbose answer - linear penalty
    # 100+ word answer → penalty = 1.0
    excess = num_words - max_words
    max_excess = 100 - max_words
    
    penalty = excess / max_excess
    
    return min(penalty, 1.0)


def compute_reward(
    gold_answer: str,
    predicted_answer: str,
    chunks_read: List[int],
    total_chunks: int,
    efficiency_weight: float = 0.3,
    verbosity_weight: float = 0.1
) -> Dict[str, float]:
    """
    Main reward function for GRPO training
    
    Args:
        gold_answer: The correct answer
        predicted_answer: What the model predicted
        chunks_read: List of chunk IDs the model read
        total_chunks: Total chunks available (usually 10)
        efficiency_weight: How much to penalize over-reading (default: 0.3)
        verbosity_weight: How much to penalize long answers (default: 0.1)
    
    Returns:
        Dictionary with:
        - 'reward': Final reward score
        - 'f1': F1 score component
        - 'efficiency_penalty': Efficiency penalty
        - 'verbosity_penalty': Verbosity penalty
        - 'is_correct': Whether F1 > 0.4 (threshold)
    """
    # 1. Compute F1 score (correctness)
    f1_score = compute_f1(gold_answer, predicted_answer)
    
    # 2. Compute efficiency penalty
    efficiency_penalty = compute_efficiency_penalty(chunks_read, total_chunks)
    
    # 3. Compute verbosity penalty
    verbosity_penalty = compute_verbosity_penalty(predicted_answer)
    
    # 4. Combine into final reward
    reward = (
        f1_score 
        - (efficiency_weight * efficiency_penalty)
        - (verbosity_weight * verbosity_penalty)
    )
    
    # 5. Threshold for "correct"
    is_correct = f1_score > 0.4
    
    return {
        'reward': reward,
        'f1': f1_score,
        'efficiency_penalty': efficiency_penalty,
        'verbosity_penalty': verbosity_penalty,
        'is_correct': is_correct,
        'num_chunks_read': len(chunks_read),
        'answer_length': len(predicted_answer.split())
    }


