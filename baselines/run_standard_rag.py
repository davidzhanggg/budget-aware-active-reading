#!/usr/bin/env python3
"""
Standard RAG Baseline (BM25 Retrieval)

This baseline implements a traditional RAG approach using BM25 for retrieval.
It selects Top-K most relevant chunks based on lexical similarity to the question.

Usage:
    python baselines/run_standard_rag.py \
        --gold_file data/hotpotqa_dev_distractor.json \
        --chunk_file data/chunks_paragraph.json \
        --output results/baseline_rag_top2.json \
        --k 2 \
        --model_name meta-llama/Meta-Llama-3-8B-Instruct
"""

import argparse
import json
import sys
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple
import warnings

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model_utils import load_model_with_fallback, count_tokens_in_chunks


class BM25Retriever:
    """
    BM25-based retriever for chunk selection.

    Uses rank_bm25 if available, otherwise falls back to TF-IDF.
    """

    def __init__(self, use_bm25: bool = True):
        """
        Initialize retriever.

        Args:
            use_bm25: Whether to use BM25 (if False, uses TF-IDF)
        """
        self.use_bm25 = use_bm25

        if use_bm25:
            try:
                from rank_bm25 import BM25Okapi
                self.bm25_class = BM25Okapi
                self.using_bm25 = True
            except ImportError:
                warnings.warn("rank_bm25 not available, falling back to TF-IDF")
                self.using_bm25 = False
        else:
            self.using_bm25 = False

        if not self.using_bm25:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            self.vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words='english',
                max_features=10000
            )

    def index_chunks(self, chunks: List[Dict]):
        """
        Index chunks for retrieval.

        Args:
            chunks: List of chunk dictionaries with 'content' field
        """
        self.chunks = chunks
        self.chunk_contents = [chunk['content'] for chunk in chunks]

        if self.using_bm25:
            # Tokenize for BM25
            tokenized_corpus = [doc.lower().split() for doc in self.chunk_contents]
            self.bm25 = self.bm25_class(tokenized_corpus)
        else:
            # Fit TF-IDF
            self.tfidf_matrix = self.vectorizer.fit_transform(self.chunk_contents)

    def retrieve(self, query: str, k: int = 2) -> List[Dict]:
        """
        Retrieve top-K chunks for a query.

        Args:
            query: Query string (question)
            k: Number of chunks to retrieve

        Returns:
            List of top-K chunk dictionaries
        """
        if self.using_bm25:
            # BM25 retrieval
            tokenized_query = query.lower().split()
            scores = self.bm25.get_scores(tokenized_query)

            # Get top-K indices
            top_k_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:k]

        else:
            # TF-IDF retrieval
            query_vec = self.vectorizer.transform([query])
            similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]

            # Get top-K indices
            top_k_indices = sorted(
                range(len(similarities)),
                key=lambda i: similarities[i],
                reverse=True
            )[:k]

        return [self.chunks[i] for i in top_k_indices]


def run_rag_baseline(
    gold_file: str,
    chunk_file: str,
    output_file: str,
    k: int = 2,
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    max_questions: int = None,
    use_bm25: bool = True
):
    """
    Run standard RAG baseline with BM25/TF-IDF retrieval.

    Args:
        gold_file: Path to HotpotQA gold JSON
        chunk_file: Path to preprocessed chunks JSON
        output_file: Path to save predictions
        k: Number of chunks to retrieve
        model_name: Model identifier
        max_questions: Optional limit for testing
        use_bm25: Whether to use BM25 (if False, uses TF-IDF)
    """
    print("=" * 80)
    print("STANDARD RAG BASELINE (BM25 RETRIEVAL)")
    print("=" * 80)
    print(f"Gold file: {gold_file}")
    print(f"Chunk file: {chunk_file}")
    print(f"Output: {output_file}")
    print(f"Model: {model_name}")
    print(f"K (chunks to retrieve): {k}")
    print(f"Retrieval method: {'BM25' if use_bm25 else 'TF-IDF'}")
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

    # Initialize retriever
    print("Initializing retriever...")
    retriever = BM25Retriever(use_bm25=use_bm25)
    print(f"Using {'BM25' if retriever.using_bm25 else 'TF-IDF'} for retrieval")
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
            predictions['chunks'][qid] = []
        else:
            # Index chunks for this question
            all_chunks = qid_to_chunks[qid]
            retriever.index_chunks(all_chunks)

            # Retrieve top-K chunks using BM25/TF-IDF
            k_actual = min(k, len(all_chunks))
            selected_chunks = retriever.retrieve(question, k=k_actual)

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
    print(f"Avg chunks retrieved: {sum(len(c) for c in predictions['chunks'].values()) / len(predictions['chunks']):.1f}")
    print()

    # Sample outputs
    print("Sample predictions:")
    for i, (qid, answer) in enumerate(list(predictions['answer'].items())[:3]):
        print(f"\n{i+1}. {qid}")
        print(f"   Answer: {answer[:100]}...")
        print(f"   Chunks retrieved: {len(predictions['chunks'][qid])}")
        print(f"   Tokens: {predictions['tokens_used'][qid]}")

    print("\n" + "=" * 80)
    print(f"✓ RAG baseline complete!")
    print(f"Results saved to: {output_file}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Standard RAG Baseline with BM25/TF-IDF retrieval'
    )
    parser.add_argument('--gold_file', type=str, required=True,
                       help='Path to HotpotQA gold JSON file')
    parser.add_argument('--chunk_file', type=str, required=True,
                       help='Path to preprocessed chunks JSON')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to save prediction JSON')
    parser.add_argument('--k', type=int, default=2,
                       help='Number of chunks to retrieve (default: 2)')
    parser.add_argument('--model_name', type=str,
                       default='meta-llama/Meta-Llama-3-8B-Instruct',
                       help='Model name (default: Meta-Llama-3-8B-Instruct)')
    parser.add_argument('--max_questions', type=int, default=None,
                       help='Limit number of questions for testing')
    parser.add_argument('--use_tfidf', action='store_true',
                       help='Use TF-IDF instead of BM25')

    args = parser.parse_args()

    run_rag_baseline(
        gold_file=args.gold_file,
        chunk_file=args.chunk_file,
        output_file=args.output,
        k=args.k,
        model_name=args.model_name,
        max_questions=args.max_questions,
        use_bm25=not args.use_tfidf
    )


if __name__ == '__main__':
    main()
