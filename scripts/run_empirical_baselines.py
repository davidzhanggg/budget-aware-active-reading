#!/usr/bin/env python3
"""
run_empirical_baselines.py

Runs two empirical baselines on oracle_traces_dev_0803.json using the base
meta-llama/Meta-Llama-3-8B-Instruct model (no adapters, 4-bit quantization).

Baseline 1  BM25 RAG (K=2)
  For each question, BM25-rank the 10 menu chunks by full_text against the
  question, retrieve the top-2, and generate an answer.

Baseline 2  Full Context
  Feed all 10 menu chunks to the model and generate an answer.

Output files  (schema matches compute_sft_metrics.py exactly)
  results/results_empirical_rag.json
  results/results_empirical_full_context.json

Usage
-----
  # Smoke-test on 10 questions, BM25 RAG only
  python run_empirical_baselines.py --limit 10 --baseline rag

  # Full run, both baselines
  python run_empirical_baselines.py

  # Full run, full-context only
  python run_empirical_baselines.py --baseline full_context

Dependencies
------------
  pip install rank-bm25 bitsandbytes accelerate tqdm transformers
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import huggingface_hub
import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


# ── paths ─────────────────────────────────────────────────────────────────────

BASE        = Path(__file__).parent
ORACLE_PATH = BASE.parent / "oracle_traces_dev_0803.json"
RESULTS_DIR = BASE / "results"
RAG_OUT     = RESULTS_DIR / "results_rag.json"
FC_OUT      = RESULTS_DIR / "results_full_context.json"

MODEL_NAME  = "meta-llama/Meta-Llama-3-8B-Instruct"

# ── prompt template ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. "
    "Answer the question using only the provided context passages. "
    "Give a short, direct answer — typically 1 to 5 words. "
    "Do not explain your reasoning. Do not repeat the question."
)


# ── model loading ─────────────────────────────────────────────────────────────

def load_model_and_tokenizer(model_name: str):
    """
    Load model and tokenizer with explicit HF authentication.

    Pre-quantized models (name contains 'bnb-4bit') have 4-bit weights baked
    in — loading them with an additional BitsAndBytesConfig causes a conflict.
    For those, load with torch_dtype=bfloat16 only.  For all other models,
    apply the standard 4-bit nf4 quantization config.
    """
    import os
    from huggingface_hub import login, HfFolder

    token = os.environ.get("HF_TOKEN")
    if not token:
        token = HfFolder.get_token()  # fall back to cached token from `huggingface-cli login`
    if token:
        try:
            login(token=token)
        except Exception as e:
            print(f"[WARN] HuggingFace login failed ({e}); proceeding without explicit auth.")
            token = None

    print(f"Loading tokenizer  : {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    is_prequantized = "bnb-4bit" in model_name.lower()

    if is_prequantized:
        print("Detected pre-quantized model — loading without BitsAndBytesConfig ...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            token=token,
        )
    else:
        print("Loading model (4-bit nf4, bfloat16 compute) ...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            token=token,
        )

    model.eval()
    print(f"Model loaded  |  device map: {model.hf_device_map}\n")
    return model, tokenizer


# ── prompt helpers ────────────────────────────────────────────────────────────

def _build_user_message(question: str, chunks: List[dict]) -> str:
    """Format retrieved/selected menu chunks + question into a user-turn string."""
    passages = "\n\n".join(
        f"[Passage {i + 1}] {c['title']}\n{c['full_text']}"
        for i, c in enumerate(chunks)
    )
    return f"Context:\n{passages}\n\nQuestion: {question}\n\nAnswer:"


def _tokenize_prompt(
    question: str,
    chunks: List[dict],
    tokenizer,
    device: str,
) -> dict:
    """Apply Llama-3 chat template and return tokenized inputs on `device`."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": _build_user_message(question, chunks)},
    ]
    prompt_str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(prompt_str, return_tensors="pt").to(device)


# ── answer extraction ─────────────────────────────────────────────────────────

def extract_answer(output_ids: torch.Tensor, input_len: int, tokenizer) -> str:
    """
    Decode only the newly generated tokens (slice after the prompt) and clean up.

    Steps
    -----
    1. Slice output_ids to new tokens only  → avoids prompt echo.
    2. Decode with skip_special_tokens=True → strips EOS / PAD / special tags.
    3. Remove any leading "Answer:" prefix the model might echo.
    4. Return only the first line (guards against verbose multi-sentence outputs).
    """
    new_tokens = output_ids[input_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # Remove echoed "Answer:" prefix if present
    lower = text.lower()
    if lower.startswith("answer:"):
        text = text[len("answer:"):].strip()

    # Return only the first non-empty line
    for line in text.split("\n"):
        line = line.strip()
        if line:
            return line

    return text  # fallback: return full (trimmed) output


# ── BM25 retrieval ────────────────────────────────────────────────────────────

def _ensure_rank_bm25() -> None:
    """Hard-fail early with a helpful message if rank_bm25 is missing."""
    try:
        import rank_bm25  # noqa: F401
    except ImportError:
        sys.exit(
            "ERROR: rank_bm25 is not installed.\n"
            "Install it with:  pip install rank-bm25"
        )


def bm25_retrieve(question: str, menu: List[dict], k: int = 2) -> List[dict]:
    """
    BM25-rank all menu chunks against the question; return the top-k chunks.

    The returned list preserves the original menu dict (including the 'idx'
    field) so that chunks_read indices are in the same 0-9 space as
    oracle_traces_dev_0803.json gold_chunks.
    """
    from rank_bm25 import BM25Okapi

    corpus = [item["full_text"].lower().split() for item in menu]
    bm25   = BM25Okapi(corpus)
    scores = bm25.get_scores(question.lower().split())

    top_k = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [menu[i] for i in top_k]


# ── generation ────────────────────────────────────────────────────────────────

@torch.inference_mode()
def generate_answer(
    question: str,
    chunks: List[dict],
    model,
    tokenizer,
    device: str,
    max_new_tokens: int = 50,
) -> str:
    """Generate a clean answer string for one question."""
    inputs    = _tokenize_prompt(question, chunks, tokenizer, device)
    input_len = inputs["input_ids"].shape[1]

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,              # greedy — deterministic & reproducible
        pad_token_id=tokenizer.eos_token_id,
    )[0]

    return extract_answer(output_ids, input_len, tokenizer)


# ── oracle loading ────────────────────────────────────────────────────────────

def load_oracle(path: Path, limit: Optional[int]) -> List[dict]:
    with open(path) as f:
        data = json.load(f)
    traces = data.get("traces", data)
    if limit is not None:
        traces = traces[:limit]
    return traces


# ── chunk selector types ──────────────────────────────────────────────────────
# A ChunkSelector is callable(question: str, menu: List[dict])
#   -> (selected_chunks: List[dict], chunks_read: List[int])

def rag_selector(question: str, menu: List[dict], k: int = 2) -> Tuple[List[dict], List[int]]:
    selected    = bm25_retrieve(question, menu, k=k)
    chunks_read = [c["idx"] for c in selected]
    return selected, chunks_read


def full_context_selector(question: str, menu: List[dict]) -> Tuple[List[dict], List[int]]:
    chunks_read = [c["idx"] for c in menu]
    return menu, chunks_read


# ── per-baseline runner ────────────────────────────────────────────────────────

def run_baseline(
    name: str,
    traces: List[dict],
    model,
    tokenizer,
    device: str,
    chunk_selector: Callable,
    out_path: Path,
    max_new_tokens: int = 50,
) -> None:
    """
    Generic runner for one baseline.

    For each trace, calls chunk_selector to decide which chunks to feed, then
    generates and records the answer.  Writes results to out_path in the schema
    expected by compute_sft_metrics.py:

        {
          "metrics": { "num_total": int, "avg_chunks_read": float },
          "results": [
            { "qid", "question", "predicted", "correct_answer", "chunks_read" },
            ...
          ]
        }
    """
    print(f"\n{'=' * 66}")
    print(f"  Baseline : {name}")
    print(f"  Questions: {len(traces)}")
    print(f"  Output   : {out_path}")
    print(f"{'=' * 66}")

    results = []
    errors  = 0

    for trace in tqdm(traces, desc=name, unit="q", dynamic_ncols=True):
        qid      = trace["qid"]
        question = trace["question"]
        menu     = trace["menu"]
        answer   = str(trace["answer"])

        try:
            selected_chunks, chunks_read = chunk_selector(question, menu)
            predicted = generate_answer(
                question, selected_chunks, model, tokenizer, device, max_new_tokens
            )
        except Exception as exc:
            tqdm.write(f"  [WARN] {qid}: {exc}")
            predicted   = ""
            chunks_read = []
            errors     += 1

        results.append({
            "qid":            qid,
            "question":       question,
            "predicted":      predicted,
            "correct_answer": answer,
            "chunks_read":    chunks_read,
        })

    avg_chunks = sum(len(r["chunks_read"]) for r in results) / max(len(results), 1)

    payload = {
        "metrics": {
            "num_total":       len(results),
            "avg_chunks_read": round(avg_chunks, 4),
            "errors":          errors,
        },
        "results": results,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n  Finished  |  avg chunks: {avg_chunks:.2f}  |  errors: {errors}")
    print(f"  Saved -> {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Empirical baselines (BM25 RAG K=2 + Full Context) on "
            "oracle_traces_dev_0803.json using base Llama-3-8B-Instruct (4-bit)."
        )
    )
    parser.add_argument(
        "--limit", type=int, default=None, metavar="N",
        help="Process only the first N questions (default: all 7 405)",
    )
    parser.add_argument(
        "--baseline", choices=["rag", "full_context", "both"], default="both",
        help="Which baseline to run (default: both)",
    )
    parser.add_argument(
        "--model_name", default=MODEL_NAME,
        help=f"HuggingFace model ID (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--oracle", default=str(ORACLE_PATH),
        help="Path to oracle_traces_dev_0803.json",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=50,
        help="Max tokens to generate per answer (default: 50)",
    )
    parser.add_argument(
        "--hf_token", default=None, metavar="TOKEN",
        help="HuggingFace access token for gated repos (e.g. meta-llama). "
             "Never hardcode — pass at runtime only.",
    )
    args = parser.parse_args()

    if args.hf_token:
        huggingface_hub.login(token=args.hf_token)
        print("HuggingFace authentication successful.\n")

    oracle_path = Path(args.oracle)
    if not oracle_path.exists():
        sys.exit(f"ERROR: Oracle file not found: {oracle_path}")

    run_rag = args.baseline in ("rag", "both")
    run_fc  = args.baseline in ("full_context", "both")

    if run_rag:
        _ensure_rank_bm25()

    print(f"Oracle  : {oracle_path}")
    print(f"Model   : {args.model_name}")
    print(f"Limit   : {args.limit if args.limit else 'all'}")
    print(f"Baselines to run: {args.baseline}")

    traces = load_oracle(oracle_path, args.limit)
    print(f"Loaded {len(traces)} traces.\n")

    model, tokenizer = load_model_and_tokenizer(args.model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if run_rag:
        run_baseline(
            name           = "BM25 RAG (K=2)",
            traces         = traces,
            model          = model,
            tokenizer      = tokenizer,
            device         = device,
            chunk_selector = lambda q, m: rag_selector(q, m, k=2),
            out_path       = RAG_OUT,
            max_new_tokens = args.max_new_tokens,
        )

    if run_fc:
        run_baseline(
            name           = "Full Context",
            traces         = traces,
            model          = model,
            tokenizer      = tokenizer,
            device         = device,
            chunk_selector = full_context_selector,
            out_path       = FC_OUT,
            max_new_tokens = args.max_new_tokens,
        )

    print("\nAll baselines complete.")


if __name__ == "__main__":
    main()
