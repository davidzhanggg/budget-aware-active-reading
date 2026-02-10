#!/usr/bin/env python3
"""
Preprocessing Utility for Chunk-to-Sentence Mapping

This script creates a mapping from chunk IDs to the sentences they contain.
This is essential for evaluating chunk-based retrieval in the budget-aware model.

The script supports multiple chunking strategies:
1. Paragraph-level: Each paragraph from HotpotQA context is a chunk
2. Sentence-level: Each sentence is a separate chunk
3. Fixed-size: Chunks of fixed token/character length with optional overlap
4. Semantic: Use embeddings to create semantically coherent chunks

Usage:
    python preprocess_chunk_mapping.py <gold_file> <output_file> --strategy paragraph
"""

import sys
import ujson as json
import argparse
from typing import Dict, List, Tuple, Set
import re
import hashlib


def generate_chunk_id(content: str, index: int = 0) -> str:
    """Generate a unique, reproducible chunk ID from content."""
    # Use hash of content for uniqueness
    content_hash = hashlib.md5(content.encode('utf-8')).hexdigest()[:8]
    return f"chunk_{index}_{content_hash}"


def count_tokens_simple(text: str) -> int:
    """Simple token counting (whitespace-based)."""
    return len(text.split())


# ============================================================================
# CHUNKING STRATEGIES
# ============================================================================

def chunk_by_paragraph(
    context: List[List],
    qid: str
) -> Tuple[List[Dict], Dict[str, Set[Tuple[str, int]]]]:
    """
    Strategy 1: Each paragraph (document) is a chunk.

    Args:
        context: HotpotQA context format: [[title, [sent1, sent2, ...]], ...]
        qid: Question ID

    Returns:
        (chunks, chunk_to_sentences_map)
        - chunks: List of dicts with chunk metadata
        - chunk_to_sentences_map: Maps chunk_id -> set of (title, sent_idx) tuples
    """
    chunks = []
    chunk_to_sentences = {}
    chunk_idx = 0

    for doc_idx, (title, sentences) in enumerate(context):
        # Combine all sentences in this document
        content = f"{title}\n" + "\n".join(sentences)

        chunk_id = generate_chunk_id(content, chunk_idx)
        chunk_idx += 1

        # Record which sentences this chunk contains
        sentence_refs = set()
        for sent_idx in range(len(sentences)):
            sentence_refs.add((title, sent_idx))

        chunks.append({
            'chunk_id': chunk_id,
            'qid': qid,
            'title': title,
            'content': content,
            'token_count': count_tokens_simple(content),
            'sentence_count': len(sentences),
            'doc_idx': doc_idx,
        })

        chunk_to_sentences[chunk_id] = sentence_refs

    return chunks, chunk_to_sentences


def chunk_by_sentence(
    context: List[List],
    qid: str
) -> Tuple[List[Dict], Dict[str, Set[Tuple[str, int]]]]:
    """
    Strategy 2: Each sentence is a separate chunk.

    This provides finest-grained retrieval but increases number of chunks.
    """
    chunks = []
    chunk_to_sentences = {}
    chunk_idx = 0

    for doc_idx, (title, sentences) in enumerate(context):
        for sent_idx, sentence in enumerate(sentences):
            content = f"{title}\n{sentence}"

            chunk_id = generate_chunk_id(content, chunk_idx)
            chunk_idx += 1

            # This chunk contains exactly one sentence
            sentence_refs = {(title, sent_idx)}

            chunks.append({
                'chunk_id': chunk_id,
                'qid': qid,
                'title': title,
                'content': content,
                'token_count': count_tokens_simple(content),
                'sentence_count': 1,
                'doc_idx': doc_idx,
                'sent_idx': sent_idx,
            })

            chunk_to_sentences[chunk_id] = sentence_refs

    return chunks, chunk_to_sentences


def chunk_by_fixed_size(
    context: List[List],
    qid: str,
    chunk_size: int = 200,
    overlap: int = 50
) -> Tuple[List[Dict], Dict[str, Set[Tuple[str, int]]]]:
    """
    Strategy 3: Fixed-size chunks with optional overlap.

    Args:
        context: HotpotQA context
        qid: Question ID
        chunk_size: Target number of tokens per chunk
        overlap: Number of tokens to overlap between consecutive chunks

    Returns:
        (chunks, chunk_to_sentences_map)
    """
    chunks = []
    chunk_to_sentences = {}
    chunk_idx = 0

    for doc_idx, (title, sentences) in enumerate(context):
        # Flatten all sentences with tracking
        tokens_with_refs = []  # List of (token, title, sent_idx)

        for sent_idx, sentence in enumerate(sentences):
            sent_tokens = sentence.split()
            for token in sent_tokens:
                tokens_with_refs.append((token, title, sent_idx))

        # Slide window over tokens
        start = 0
        while start < len(tokens_with_refs):
            end = min(start + chunk_size, len(tokens_with_refs))

            # Extract chunk tokens and sentence references
            chunk_tokens = []
            sentence_refs = set()

            for token, title_ref, sent_idx in tokens_with_refs[start:end]:
                chunk_tokens.append(token)
                sentence_refs.add((title_ref, sent_idx))

            content = f"{title}\n" + " ".join(chunk_tokens)
            chunk_id = generate_chunk_id(content, chunk_idx)
            chunk_idx += 1

            chunks.append({
                'chunk_id': chunk_id,
                'qid': qid,
                'title': title,
                'content': content,
                'token_count': len(chunk_tokens),
                'sentence_count': len(sentence_refs),
                'doc_idx': doc_idx,
                'start_offset': start,
                'end_offset': end,
            })

            chunk_to_sentences[chunk_id] = sentence_refs

            # Move window
            if end >= len(tokens_with_refs):
                break
            start += (chunk_size - overlap)

    return chunks, chunk_to_sentences


def chunk_hybrid(
    context: List[List],
    qid: str,
    max_tokens: int = 300
) -> Tuple[List[Dict], Dict[str, Set[Tuple[str, int]]]]:
    """
    Strategy 4: Hybrid approach - keep paragraphs together if small, split if large.

    This balances semantic coherence with budget constraints.
    """
    chunks = []
    chunk_to_sentences = {}
    chunk_idx = 0

    for doc_idx, (title, sentences) in enumerate(context):
        # Check if entire document fits in one chunk
        full_content = f"{title}\n" + "\n".join(sentences)
        full_tokens = count_tokens_simple(full_content)

        if full_tokens <= max_tokens:
            # Keep as single chunk
            chunk_id = generate_chunk_id(full_content, chunk_idx)
            chunk_idx += 1

            sentence_refs = {(title, i) for i in range(len(sentences))}

            chunks.append({
                'chunk_id': chunk_id,
                'qid': qid,
                'title': title,
                'content': full_content,
                'token_count': full_tokens,
                'sentence_count': len(sentences),
                'doc_idx': doc_idx,
            })

            chunk_to_sentences[chunk_id] = sentence_refs

        else:
            # Split into multiple chunks
            current_content = []
            current_refs = set()
            current_tokens = count_tokens_simple(title)

            for sent_idx, sentence in enumerate(sentences):
                sent_tokens = count_tokens_simple(sentence)

                if current_tokens + sent_tokens > max_tokens and current_content:
                    # Flush current chunk
                    content = f"{title}\n" + "\n".join(current_content)
                    chunk_id = generate_chunk_id(content, chunk_idx)
                    chunk_idx += 1

                    chunks.append({
                        'chunk_id': chunk_id,
                        'qid': qid,
                        'title': title,
                        'content': content,
                        'token_count': current_tokens,
                        'sentence_count': len(current_refs),
                        'doc_idx': doc_idx,
                    })

                    chunk_to_sentences[chunk_id] = current_refs.copy()

                    # Reset
                    current_content = []
                    current_refs = set()
                    current_tokens = count_tokens_simple(title)

                current_content.append(sentence)
                current_refs.add((title, sent_idx))
                current_tokens += sent_tokens

            # Flush remaining
            if current_content:
                content = f"{title}\n" + "\n".join(current_content)
                chunk_id = generate_chunk_id(content, chunk_idx)
                chunk_idx += 1

                chunks.append({
                    'chunk_id': chunk_id,
                    'qid': qid,
                    'title': title,
                    'content': content,
                    'token_count': current_tokens,
                    'sentence_count': len(current_refs),
                    'doc_idx': doc_idx,
                })

                chunk_to_sentences[chunk_id] = current_refs

    return chunks, chunk_to_sentences


# ============================================================================
# MAIN PREPROCESSING FUNCTION
# ============================================================================

def preprocess_dataset(
    gold_file: str,
    output_file: str,
    strategy: str = 'paragraph',
    chunk_size: int = 200,
    overlap: int = 50,
    max_tokens: int = 300
) -> None:
    """
    Preprocess HotpotQA dataset to create chunk mappings.

    Args:
        gold_file: Path to HotpotQA gold JSON file
        output_file: Path to save chunk mapping JSON
        strategy: Chunking strategy ('paragraph', 'sentence', 'fixed', 'hybrid')
        chunk_size: For fixed-size strategy
        overlap: For fixed-size strategy
        max_tokens: For hybrid strategy
    """
    with open(gold_file) as f:
        gold_data = json.load(f)

    print(f"Processing {len(gold_data)} questions with strategy: {strategy}")

    all_chunks = []
    chunk_mapping = {}  # chunk_id -> sentence references

    strategy_fn = {
        'paragraph': lambda ctx, qid: chunk_by_paragraph(ctx, qid),
        'sentence': lambda ctx, qid: chunk_by_sentence(ctx, qid),
        'fixed': lambda ctx, qid: chunk_by_fixed_size(ctx, qid, chunk_size, overlap),
        'hybrid': lambda ctx, qid: chunk_hybrid(ctx, qid, max_tokens),
    }

    if strategy not in strategy_fn:
        raise ValueError(f"Unknown strategy: {strategy}. Choose from {list(strategy_fn.keys())}")

    for entry in gold_data:
        qid = entry['_id']
        context = entry['context']

        chunks, chunk_to_sents = strategy_fn[strategy](context, qid)

        all_chunks.extend(chunks)

        # Convert sets to lists for JSON serialization
        for chunk_id, sent_refs in chunk_to_sents.items():
            chunk_mapping[chunk_id] = [list(ref) for ref in sent_refs]

    # Save outputs
    output_data = {
        'strategy': strategy,
        'n_questions': len(gold_data),
        'n_chunks': len(all_chunks),
        'avg_chunks_per_question': len(all_chunks) / len(gold_data),
        'chunk_mapping': chunk_mapping,
        'chunks': all_chunks,
    }

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nPreprocessing complete!")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Average chunks per question: {len(all_chunks) / len(gold_data):.2f}")
    print(f"Output saved to: {output_file}")

    # Compute statistics
    token_counts = [chunk['token_count'] for chunk in all_chunks]
    print(f"\nChunk statistics:")
    print(f"  Mean tokens per chunk: {sum(token_counts) / len(token_counts):.1f}")
    print(f"  Min tokens: {min(token_counts)}")
    print(f"  Max tokens: {max(token_counts)}")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Preprocess HotpotQA data to create chunk mappings'
    )
    parser.add_argument('gold_file', type=str, help='Path to HotpotQA gold JSON file')
    parser.add_argument('output_file', type=str, help='Path to save chunk mapping JSON')
    parser.add_argument('--strategy', type=str, default='paragraph',
                       choices=['paragraph', 'sentence', 'fixed', 'hybrid'],
                       help='Chunking strategy (default: paragraph)')
    parser.add_argument('--chunk_size', type=int, default=200,
                       help='Chunk size for fixed strategy (default: 200 tokens)')
    parser.add_argument('--overlap', type=int, default=50,
                       help='Overlap for fixed strategy (default: 50 tokens)')
    parser.add_argument('--max_tokens', type=int, default=300,
                       help='Max tokens for hybrid strategy (default: 300)')

    args = parser.parse_args()

    preprocess_dataset(
        args.gold_file,
        args.output_file,
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        max_tokens=args.max_tokens
    )


if __name__ == '__main__':
    main()
