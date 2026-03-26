#!/usr/bin/env python3
"""
Tokenizer Utilities for Accurate Token Counting

This module provides accurate token counting for various LLMs:
- GPT models (via tiktoken)
- LLaMA/Mistral models (via transformers)
- BERT-based models (via transformers)
- Fallback whitespace-based counting

Usage:
    from tokenizer_utils import get_tokenizer, count_tokens

    tokenizer = get_tokenizer('gpt-3.5-turbo')
    num_tokens = count_tokens("Hello world!", tokenizer)
"""

import re
from typing import Optional, Union, List


# ============================================================================
# TOKENIZER FACTORY
# ============================================================================

class TokenizerWrapper:
    """Base class for tokenizer wrappers."""

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        raise NotImplementedError

    def count(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encode(text))


class TiktokenWrapper(TokenizerWrapper):
    """Wrapper for tiktoken (OpenAI models)."""

    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        try:
            import tiktoken
        except ImportError:
            raise ImportError(
                "tiktoken is required for GPT tokenization. "
                "Install with: pip install tiktoken"
            )

        # Map model names to encodings
        model_encoding_map = {
            'gpt-4': 'cl100k_base',
            'gpt-4-turbo': 'cl100k_base',
            'gpt-3.5-turbo': 'cl100k_base',
            'gpt-35-turbo': 'cl100k_base',
            'text-davinci-003': 'p50k_base',
            'text-davinci-002': 'p50k_base',
            'code-davinci-002': 'p50k_base',
        }

        # Try to get encoding for model
        if model_name in model_encoding_map:
            encoding_name = model_encoding_map[model_name]
            self.encoding = tiktoken.get_encoding(encoding_name)
        else:
            try:
                self.encoding = tiktoken.encoding_for_model(model_name)
            except KeyError:
                # Default to cl100k_base for unknown models
                print(f"Warning: Unknown model {model_name}, using cl100k_base encoding")
                self.encoding = tiktoken.get_encoding("cl100k_base")

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        if not isinstance(text, str):
            text = str(text)
        return self.encoding.encode(text)


class HuggingFaceWrapper(TokenizerWrapper):
    """Wrapper for HuggingFace transformers tokenizers."""

    def __init__(self, model_name: str):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise ImportError(
                "transformers is required for HuggingFace tokenization. "
                "Install with: pip install transformers"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=False  # Security: don't execute arbitrary code
        )

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        if not isinstance(text, str):
            text = str(text)
        return self.tokenizer.encode(text, add_special_tokens=True)


class WhitespaceTokenizer(TokenizerWrapper):
    """Fallback whitespace-based tokenizer."""

    def __init__(self):
        print("Warning: Using whitespace tokenizer (approximate). "
              "Install tiktoken or transformers for accurate counts.")

    def encode(self, text: str) -> List[int]:
        """Encode text by splitting on whitespace (approximate)."""
        if not isinstance(text, str):
            text = str(text)
        # Split on whitespace and punctuation (rough approximation)
        tokens = re.findall(r'\w+|[^\w\s]', text)
        return list(range(len(tokens)))  # Return dummy IDs


def get_tokenizer(model_name: str = "gpt-3.5-turbo") -> TokenizerWrapper:
    """
    Get appropriate tokenizer for the model.

    Args:
        model_name: Name of the model (e.g., 'gpt-3.5-turbo', 'meta-llama/Llama-2-7b')

    Returns:
        TokenizerWrapper instance
    """
    model_lower = model_name.lower()

    # Check if it's a GPT model
    if any(gpt in model_lower for gpt in ['gpt', 'davinci', 'curie', 'babbage', 'ada']):
        try:
            return TiktokenWrapper(model_name)
        except ImportError:
            print("Warning: tiktoken not available, falling back to whitespace tokenizer")
            return WhitespaceTokenizer()

    # Check if it's a HuggingFace model
    elif any(hf in model_lower for hf in ['llama', 'mistral', 'falcon', 'bert', 'roberta', 't5']):
        try:
            return HuggingFaceWrapper(model_name)
        except ImportError:
            print("Warning: transformers not available, falling back to whitespace tokenizer")
            return WhitespaceTokenizer()

    # Default fallback
    else:
        print(f"Warning: Unknown model type '{model_name}', using whitespace tokenizer")
        return WhitespaceTokenizer()


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def count_tokens(text: str, tokenizer: Optional[TokenizerWrapper] = None, model_name: str = "gpt-3.5-turbo") -> int:
    """
    Count tokens in text.

    Args:
        text: Input text
        tokenizer: Optional pre-initialized tokenizer
        model_name: Model name (used if tokenizer not provided)

    Returns:
        Number of tokens
    """
    if tokenizer is None:
        tokenizer = get_tokenizer(model_name)

    return tokenizer.count(text)


def count_tokens_batch(texts: List[str], tokenizer: Optional[TokenizerWrapper] = None, model_name: str = "gpt-3.5-turbo") -> List[int]:
    """
    Count tokens for a batch of texts.

    Args:
        texts: List of input texts
        tokenizer: Optional pre-initialized tokenizer
        model_name: Model name (used if tokenizer not provided)

    Returns:
        List of token counts
    """
    if tokenizer is None:
        tokenizer = get_tokenizer(model_name)

    return [tokenizer.count(text) for text in texts]


def estimate_cost(
    text: str,
    model_name: str = "gpt-3.5-turbo",
    input_price_per_1k: float = 0.0015,
    output_price_per_1k: float = 0.002
) -> dict:
    """
    Estimate API cost for processing text.

    Args:
        text: Input text
        model_name: Model name for tokenization
        input_price_per_1k: Price per 1K input tokens
        output_price_per_1k: Price per 1K output tokens (for generation)

    Returns:
        Dictionary with token count and cost estimates
    """
    tokenizer = get_tokenizer(model_name)
    num_tokens = tokenizer.count(text)

    input_cost = (num_tokens / 1000) * input_price_per_1k

    return {
        'num_tokens': num_tokens,
        'input_cost_usd': input_cost,
        'model': model_name,
    }


# ============================================================================
# HOTPOTQA-SPECIFIC UTILITIES
# ============================================================================

def count_tokens_in_context(context: List[List], tokenizer: Optional[TokenizerWrapper] = None, model_name: str = "gpt-3.5-turbo") -> int:
    """
    Count tokens in HotpotQA context format.

    Args:
        context: HotpotQA context [[title, [sent1, sent2, ...]], ...]
        tokenizer: Optional tokenizer
        model_name: Model name if tokenizer not provided

    Returns:
        Total token count
    """
    if tokenizer is None:
        tokenizer = get_tokenizer(model_name)

    total = 0
    for title, sentences in context:
        total += tokenizer.count(title)
        for sent in sentences:
            total += tokenizer.count(sent)

    return total


def count_tokens_in_supporting_facts(
    supporting_facts: List[List],
    context: List[List],
    tokenizer: Optional[TokenizerWrapper] = None,
    model_name: str = "gpt-3.5-turbo"
) -> int:
    """
    Count tokens in supporting facts (gold standard).

    Args:
        supporting_facts: List of [title, sent_id] pairs
        context: HotpotQA context
        tokenizer: Optional tokenizer
        model_name: Model name if tokenizer not provided

    Returns:
        Token count in supporting facts
    """
    if tokenizer is None:
        tokenizer = get_tokenizer(model_name)

    # Build lookup
    context_lookup = {title: sentences for title, sentences in context}

    total = 0
    for title, sent_id in supporting_facts:
        if title in context_lookup and sent_id < len(context_lookup[title]):
            total += tokenizer.count(context_lookup[title][sent_id])
            total += tokenizer.count(title)

    return total


def analyze_token_distribution(gold_file: str, model_name: str = "gpt-3.5-turbo", n_samples: int = 100):
    """
    Analyze token distribution in HotpotQA dataset.

    This helps understand the token budget requirements.
    """
    import ujson as json
    import numpy as np

    with open(gold_file) as f:
        gold = json.load(f)

    if n_samples < len(gold):
        import random
        gold = random.sample(gold, n_samples)

    tokenizer = get_tokenizer(model_name)

    full_context_tokens = []
    gold_tokens = []
    question_tokens = []

    for entry in gold:
        # Full context
        full = count_tokens_in_context(entry['context'], tokenizer)
        full_context_tokens.append(full)

        # Gold supporting facts
        gold_tok = count_tokens_in_supporting_facts(
            entry['supporting_facts'],
            entry['context'],
            tokenizer
        )
        gold_tokens.append(gold_tok)

        # Question
        q_tok = tokenizer.count(entry['question'])
        question_tokens.append(q_tok)

    print("=" * 80)
    print(f"Token Analysis for {len(gold)} samples (model: {model_name})")
    print("=" * 80)

    print("\nFull Context Tokens:")
    print(f"  Mean:   {np.mean(full_context_tokens):.1f}")
    print(f"  Median: {np.median(full_context_tokens):.1f}")
    print(f"  Min:    {np.min(full_context_tokens)}")
    print(f"  Max:    {np.max(full_context_tokens)}")

    print("\nGold Supporting Facts Tokens:")
    print(f"  Mean:   {np.mean(gold_tokens):.1f}")
    print(f"  Median: {np.median(gold_tokens):.1f}")
    print(f"  Min:    {np.min(gold_tokens)}")
    print(f"  Max:    {np.max(gold_tokens)}")

    print("\nQuestion Tokens:")
    print(f"  Mean:   {np.mean(question_tokens):.1f}")
    print(f"  Median: {np.median(question_tokens):.1f}")

    print("\nToken Reduction Potential:")
    reduction = [1 - (g / f) for g, f in zip(gold_tokens, full_context_tokens)]
    print(f"  Mean reduction if reading only gold: {np.mean(reduction)*100:.1f}%")

    return {
        'full_context': full_context_tokens,
        'gold': gold_tokens,
        'question': question_tokens,
    }


# ============================================================================
# TESTING & VALIDATION
# ============================================================================

def test_tokenizers():
    """Test different tokenizers on sample text."""
    test_text = "The quick brown fox jumps over the lazy dog. This is a test!"

    print("Testing tokenizers on sample text:")
    print(f"Text: '{test_text}'")
    print("-" * 80)

    # Test tiktoken
    try:
        tk_wrapper = TiktokenWrapper("gpt-3.5-turbo")
        count = tk_wrapper.count(test_text)
        print(f"tiktoken (GPT-3.5):      {count} tokens")
    except ImportError:
        print("tiktoken:                NOT AVAILABLE")

    # Test HuggingFace
    try:
        hf_wrapper = HuggingFaceWrapper("meta-llama/Llama-2-7b-hf")
        count = hf_wrapper.count(test_text)
        print(f"HuggingFace (LLaMA-2):   {count} tokens")
    except Exception as e:
        print(f"HuggingFace:             ERROR ({e})")

    # Test whitespace
    ws_wrapper = WhitespaceTokenizer()
    count = ws_wrapper.count(test_text)
    print(f"Whitespace (fallback):   {count} tokens")


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        test_tokenizers()
    elif len(sys.argv) > 1 and sys.argv[1] == 'analyze':
        if len(sys.argv) < 3:
            print("Usage: python tokenizer_utils.py analyze <gold_file> [model_name] [n_samples]")
            sys.exit(1)
        gold_file = sys.argv[2]
        model_name = sys.argv[3] if len(sys.argv) > 3 else "gpt-3.5-turbo"
        n_samples = int(sys.argv[4]) if len(sys.argv) > 4 else 100
        analyze_token_distribution(gold_file, model_name, n_samples)
    else:
        print("Usage:")
        print("  python tokenizer_utils.py test")
        print("  python tokenizer_utils.py analyze <gold_file> [model_name] [n_samples]")
