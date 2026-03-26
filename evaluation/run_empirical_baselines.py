#!/usr/bin/env python3
"""
run_empirical_baselines.py

Empirical baselines for Budget-Aware Active Reading evaluation.

Implements two baselines:
  - rag:          BM25-based retrieval of top-K chunks (default K=2)
  - full_context: Feed all 10 chunks to the model

Model: meta-llama/Meta-Llama-3-8B-Instruct with 4-bit BitsAndBytes quantization.

Data: oracle_traces_dev_0803.json
Output schema matches evaluation_result_dev_250.json so results_rag.json and
results_full_context.json can be fed directly into compute_sft_metrics.py.

Usage:
    python evaluation/run_empirical_baselines.py --baseline rag --limit 2
    python evaluation/run_empirical_baselines.py --baseline full_context --limit 10
"""

import os
import sys
import json
import re
import string
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from huggingface_hub import login

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent / "budget-aware-active-reading"
ORACLE_PATH = PROJECT_DIR / "oracle_traces_dev_0803.json"

MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"

# Max tokens reserved for generation; rest used for input
MAX_NEW_TOKENS = 100
MAX_INPUT_LENGTH = 4096 - MAX_NEW_TOKENS  # 3996

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful question-answering assistant. "
    "Answer the question based solely on the provided context. "
    "Be concise: for yes/no questions answer 'yes' or 'no'; "
    "for factual questions give a short phrase or name. "
    "Do not repeat the question or explain your reasoning."
)

# ---------------------------------------------------------------------------
# HuggingFace login
# ---------------------------------------------------------------------------

def hf_login() -> None:
    token = os.environ.get("HF_TOKEN")
    if token:
        login(token=token)
        print("[auth] Logged in to HuggingFace Hub via HF_TOKEN")
    else:
        print("[auth] Warning: HF_TOKEN not set — attempting anonymous access")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_name: str) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load Llama-3-8B-Instruct with 4-bit BitsAndBytes quantization."""
    print(f"[model] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[model] Loading model with 4-bit quantization (device_map=auto)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.float16,
        trust_remote_code=False,
    )
    model.eval()
    print("[model] Model loaded successfully")
    return model, tokenizer


# ---------------------------------------------------------------------------
# BM25 retrieval
# ---------------------------------------------------------------------------

def bm25_retrieve(question: str, menu: List[Dict], top_k: int = 2) -> List[int]:
    """
    Retrieve top-K menu indices by BM25 score.

    Corpus: full_text of each menu item.
    Returns indices sorted in ascending order (natural reading order).
    """
    corpus = [item["full_text"] for item in menu]
    tokenized_corpus = [doc.lower().split() for doc in corpus]
    tokenized_query = question.lower().split()

    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(tokenized_query)

    # Pick top_k by score, then sort ascending for natural order
    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]
    return sorted(top_indices)


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------

def build_context(menu: List[Dict], chunk_indices: List[int]) -> str:
    """Build context string from selected menu chunks."""
    parts = []
    for pos, idx in enumerate(chunk_indices):
        chunk = menu[idx]
        parts.append(f"[Context {pos + 1}] {chunk['title']}:\n{chunk['full_text']}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------

def generate_answer(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    question: str,
    context: str,
    device: str,
) -> str:
    """
    Generate an answer using Llama-3-Instruct chat template.

    Uses greedy decoding (do_sample=False) for deterministic, reproducible results.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,          # greedy — deterministic
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    raw_answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return _clean_answer(raw_answer)


def _clean_answer(answer: str) -> str:
    """Strip common generation artifacts for short QA answers."""
    # Remove "Answer:" prefix if the model echoed it
    if answer.lower().startswith("answer:"):
        answer = answer[7:].strip()
    # Take only the first line (models sometimes ramble)
    answer = answer.split("\n")[0].strip()
    # Hard cap at 500 chars (HotpotQA answers are always short)
    if len(answer) > 500:
        answer = answer[:500]
    return answer


# ---------------------------------------------------------------------------
# Normalisation (ported from compute_sft_metrics.py for is_correct)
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run empirical baselines (RAG or Full-Context) on oracle_traces_dev_0803.json"
    )
    parser.add_argument(
        "--baseline",
        choices=["rag", "full_context"],
        required=True,
        help="Which baseline to run",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N traces (useful for smoke tests)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=2,
        help="Number of chunks to retrieve for the RAG baseline (default: 2)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(SCRIPT_DIR),
        help="Directory to write results JSON (default: same dir as this script)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── HuggingFace login ──────────────────────────────────────────────────
    hf_login()

    # ── Load oracle traces ─────────────────────────────────────────────────
    if not ORACLE_PATH.exists():
        sys.exit(f"ERROR: Oracle file not found at {ORACLE_PATH}")

    print(f"[data] Loading oracle traces from {ORACLE_PATH}")
    with open(ORACLE_PATH) as f:
        data = json.load(f)
    traces = data["traces"]
    print(f"[data] Total traces available: {len(traces)}")

    if args.limit:
        traces = traces[: args.limit]
        print(f"[data] Limiting to first {len(traces)} trace(s) via --limit")

    # ── Load model ─────────────────────────────────────────────────────────
    model, tokenizer = load_model(MODEL_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[model] Inference device: {device}")

    # ── Run baseline ───────────────────────────────────────────────────────
    results = []

    for trace in tqdm(traces, desc=f"[{args.baseline}]"):
        qid = trace["qid"]
        question = trace["question"]
        menu = trace["menu"]
        correct_answer = str(trace["answer"])
        total_chunks = len(menu)

        # — Retrieval —
        if args.baseline == "rag":
            chunks_read = bm25_retrieve(question, menu, top_k=args.top_k)
            retrieved_titles = [menu[i]["title"] for i in chunks_read]
            tqdm.write(
                f"  qid={qid[:8]}…  BM25 top-{args.top_k}: "
                f"{chunks_read} → {retrieved_titles}"
            )
        else:  # full_context
            chunks_read = list(range(total_chunks))
            tqdm.write(f"  qid={qid[:8]}…  Full-context: all {total_chunks} chunks")

        # — Build context & generate —
        context = build_context(menu, chunks_read)
        predicted = generate_answer(model, tokenizer, question, context, device)

        tqdm.write(
            f"    gold='{correct_answer}'  predicted='{predicted}'"
        )

        # — Metrics —
        is_correct = normalise(predicted) == normalise(correct_answer)
        efficiency = 1.0 - len(chunks_read) / total_chunks

        results.append(
            {
                "qid": qid,
                "question": question,
                "predicted": predicted,
                "correct_answer": correct_answer,
                "is_correct": is_correct,
                "chunks_read": chunks_read,
                "num_chunks_read": len(chunks_read),
                "total_chunks": total_chunks,
                "efficiency": efficiency,
            }
        )

    # ── Aggregate metrics ──────────────────────────────────────────────────
    n = len(results)
    num_correct = sum(r["is_correct"] for r in results)
    avg_chunks = sum(r["num_chunks_read"] for r in results) / n
    token_savings = 1.0 - avg_chunks / 10.0  # assumes 10 chunks per question

    output_payload = {
        "metrics": {
            "accuracy": num_correct / n,
            "num_correct": num_correct,
            "num_total": n,
            "avg_chunks_read": avg_chunks,
            "avg_chunks_available": 10.0,
            "token_savings": token_savings,
            "baseline": args.baseline,
        },
        "results": results,
    }

    # ── Write output ───────────────────────────────────────────────────────
    out_file = output_dir / f"results_{args.baseline}.json"
    with open(out_file, "w") as f:
        json.dump(output_payload, f, indent=2)

    print()
    print("=" * 52)
    print(f"  Baseline : {args.baseline}")
    print(f"  Questions: {n}")
    print(f"  Correct  : {num_correct}  ({num_correct / n:.1%})")
    print(f"  Avg chunks read: {avg_chunks:.1f} / 10")
    print(f"  Token savings  : {token_savings:.1%}")
    print(f"  Output   : {out_file}")
    print("=" * 52)


if __name__ == "__main__":
    main()
