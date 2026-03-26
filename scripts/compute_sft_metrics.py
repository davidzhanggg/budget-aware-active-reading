#!/usr/bin/env python3
"""
compute_sft_metrics.py

Official evaluation of the SFT Active Reader model.

Loads:
  evaluation_results_dev.json  — model predictions (qid, predicted, correct_answer,
                                  chunks_read)
  oracle_traces_dev.json        — ground-truth oracle (qid → gold_chunks).
                                  If this file is absent the script falls back to
                                  oracle_traces_sft.json (READ-tag extraction) and then
                                  chunked_data.json (is_supporting flag).

Metrics computed
────────────────
Answer quality  (per the official SQuAD / HotpotQA protocol)
  • Exact Match (EM)   — 1 if normalised prediction == normalised answer, else 0
  • Token F1           — harmonic mean of token-level precision and recall after
                         normalisation.  NOT substring matching.

Retrieval quality  (chunk-level)
  • Chunk Precision    — |chunks_read ∩ gold_chunks| / |chunks_read|
  • Chunk Recall       — |chunks_read ∩ gold_chunks| / |gold_chunks|

NOTE  The evaluation environment used passage-level menu indices (0-9) for
      chunks_read, whereas oracle_traces_sft.json records full-segment indices
      (0-35+).  If the fallback oracle is used the chunk metrics will reflect
      this known index-space mismatch.  Supply a proper oracle_traces_dev.json
      (with gold_chunks in the same index space as chunks_read) for accurate
      retrieval metrics.
"""

import json
import re
import string
import sys
from collections import Counter
from pathlib import Path

# ── file paths ────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent

EVAL_PATH = ROOT / "logs" / "evaluation_result_dev_250.json"

ORACLE_CANDIDATES = [
    ROOT / "data" / "oracle_traces_dev_0803.json",  # fixed oracle (correct index space)
    ROOT / "data" / "oracle_traces_dev.json",        # legacy (may not exist)
    ROOT / "data" / "oracle_traces_sft.json",        # fallback 1 (wrong index space)
    ROOT / "data" / "chunked_data.json",             # fallback 2
]


# ── answer normalisation (SQuAD / HotpotQA official protocol) ─────────────────

def _remove_articles(text: str) -> str:
    return re.sub(r"\b(a|an|the)\b", " ", text)

def _whitespace(text: str) -> str:
    return " ".join(text.split())

def _remove_punc(text: str) -> str:
    return "".join(ch for ch in text if ch not in set(string.punctuation))

def normalise(text: str) -> str:
    """Lowercase → strip punctuation → remove articles → collapse whitespace."""
    return _whitespace(_remove_articles(_remove_punc(text.lower())))


# ── answer metrics ────────────────────────────────────────────────────────────

def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalise(prediction) == normalise(ground_truth))


def token_f1(prediction: str, ground_truth: str) -> float:
    """
    Token-level F1 (bag-of-words overlap after normalisation).

    Returns 0.0 for yes/no/noanswer mismatches to avoid spurious partial credit.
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


# ── oracle loading ────────────────────────────────────────────────────────────

def _load_oracle_traces_dev(path: Path) -> dict[str, list[int]]:
    """Load oracle_traces_dev.json — expects list of {qid, gold_chunks}."""
    with open(path) as f:
        data = json.load(f)
    traces = data.get("traces", data)   # handle both wrapped and bare list
    result = {}
    for t in traces:
        qid = t.get("qid") or t.get("id")
        if qid and "gold_chunks" in t:
            result[qid] = t["gold_chunks"]
    return result


def _load_oracle_traces_sft(path: Path) -> dict[str, list[int]]:
    """Load oracle_traces_sft.json — extract gold chunks from <READ_N> tags."""
    with open(path) as f:
        items = json.load(f)
    result = {}
    for item in items:
        qid  = item["metadata"]["id"]
        resp = item["conversations"][1]["value"]
        result[qid] = [int(n) for n in re.findall(r"<READ_(\d+)>", resp)]
    return result


def _load_chunked_data(path: Path) -> dict[str, list[int]]:
    """Load chunked_data.json — gold chunks are those with is_supporting=True."""
    with open(path) as f:
        items = json.load(f)
    return {
        item["id"]: [c["chunk_id"] for c in item["chunks"] if c["is_supporting"]]
        for item in items
    }


def load_oracle() -> tuple[dict[str, list[int]], str]:
    """
    Try oracle candidates in order; return (qid→gold_chunks map, source_name).
    Raises FileNotFoundError if none can be loaded.
    """
    loaders = {
        "oracle_traces_dev_0803.json": _load_oracle_traces_dev,
        "oracle_traces_dev.json":      _load_oracle_traces_dev,
        "oracle_traces_sft.json":      _load_oracle_traces_sft,
        "chunked_data.json":           _load_chunked_data,
    }

    for path in ORACLE_CANDIDATES:
        if not path.exists():
            continue
        name   = path.name
        loader = loaders[name]
        try:
            mapping = loader(path)
            if mapping:
                return mapping, name
        except Exception as exc:
            print(f"  Warning: could not load {name}: {exc}", file=sys.stderr)

    raise FileNotFoundError(
        "No oracle file found. Tried: "
        + ", ".join(str(p) for p in ORACLE_CANDIDATES)
    )


# ── chunk metrics ─────────────────────────────────────────────────────────────

def chunk_precision(chunks_read: list[int], gold_chunks: list[int]) -> float:
    if not chunks_read:
        return 0.0
    return len(set(chunks_read) & set(gold_chunks)) / len(set(chunks_read))


def chunk_recall(chunks_read: list[int], gold_chunks: list[int]) -> float:
    if not gold_chunks:
        return 0.0
    return len(set(chunks_read) & set(gold_chunks)) / len(set(gold_chunks))


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── load evaluation results ───────────────────────────────────────────────
    if not EVAL_PATH.exists():
        sys.exit(f"ERROR: {EVAL_PATH} not found.")

    with open(EVAL_PATH) as f:
        eval_data = json.load(f)
    results = eval_data.get("results", eval_data)
    print(f"Loaded {len(results)} predictions from {EVAL_PATH.name}")

    # ── load oracle ───────────────────────────────────────────────────────────
    gold_map, oracle_source = load_oracle()
    print(f"Loaded gold chunks from  {oracle_source}  ({len(gold_map)} entries)")

    if oracle_source not in {"oracle_traces_dev_0803.json", "oracle_traces_dev.json"}:
        print(
            f"\n  ⚠  oracle_traces_dev.json not found; using {oracle_source} as fallback.\n"
            "     Gold chunk IDs from this source are in full-segment index space\n"
            "     (0…N_segments-1), while chunks_read uses passage-level indices\n"
            "     (0…9).  Chunk precision / recall will reflect this mismatch.\n"
        )

    # ── per-question evaluation ───────────────────────────────────────────────
    em_scores   = []
    f1_scores   = []
    prec_scores = []
    rec_scores  = []

    skipped = 0

    for r in results:
        qid            = r["qid"]
        predicted      = str(r.get("predicted", ""))
        correct_answer = str(r.get("correct_answer", ""))
        chunks_read    = r.get("chunks_read", [])
        gold_chunks    = gold_map.get(qid, [])

        if not gold_chunks:
            skipped += 1

        # Answer quality (always computable — correct_answer is in eval file)
        em_scores.append(exact_match(predicted, correct_answer))
        f1_scores.append(token_f1(predicted, correct_answer))

        # Retrieval quality (requires oracle gold_chunks)
        prec_scores.append(chunk_precision(chunks_read, gold_chunks))
        rec_scores.append(chunk_recall(chunks_read, gold_chunks))

    n = len(results)
    if n == 0:
        sys.exit("ERROR: no results to evaluate.")

    avg_em   = sum(em_scores)   / n
    avg_f1   = sum(f1_scores)   / n
    avg_prec = sum(prec_scores) / n
    avg_rec  = sum(rec_scores)  / n

    # ── print report ──────────────────────────────────────────────────────────
    print()
    print("=" * 52)
    print("  SFT Active Reader — Evaluation Report")
    print("=" * 52)
    print(f"  Questions evaluated : {n}")
    if skipped:
        print(f"  Missing oracle entry: {skipped} (chunk metrics zeroed)")
    print()
    print("  ANSWER QUALITY  (official SQuAD / HotpotQA protocol)")
    print(f"    Exact Match (EM) : {avg_em * 100:6.2f}%")
    print(f"    Token F1         : {avg_f1 * 100:6.2f}%")
    print()
    print("  RETRIEVAL QUALITY  (chunk-level)")
    print(f"    Chunk Precision  : {avg_prec * 100:6.2f}%")
    print(f"    Chunk Recall     : {avg_rec  * 100:6.2f}%")
    print("=" * 52)


if __name__ == "__main__":
    main()
