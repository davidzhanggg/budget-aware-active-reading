#!/usr/bin/env python3
"""
error_analysis.py

Isolates and categorises every question the SFT model answered wrongly.

Gold chunk source
─────────────────
  data/hotpot_dev_distractor_v1.json  (HotpotQA distractor dev set)
  Gold passage indices = positions of supporting-fact titles in the 10-item
  context list.  This matches the passage-level menu indices in chunks_read.
  (Verified correct in audit_sft_behavior.py.)

  Questions whose total_chunks ≠ 10 cannot be reliably mapped to this index
  space and are labelled "Index Uncertain".

Failure taxonomy (for wrong answers only)
──────────────────────────────────────────
  Reasoning Failure  — Chunk Recall = 100 %  AND  Token F1 = 0
                       Model read the right passages but failed to extract the
                       answer.  Pure comprehension / reasoning gap.

  Near Miss          — Chunk Recall = 100 %  AND  0 < Token F1 < 1
                       Model found the right passages and produced a partial
                       answer — often a substring / synonym issue.

  Retrieval Failure  — Chunk Recall < 100 %
                       Model stopped reading before seeing the evidence it
                       needed.  No chance of a correct answer.

  Index Uncertain    — Non-standard menu size (total_chunks ≠ 10); gold
                       passage indices from HotpotQA cannot be mapped.

Output CSV columns
──────────────────
  failure_type, qid, question, correct_answer, predicted,
  token_f1, chunk_recall, chunks_read, gold_chunks
"""

import csv
import json
import re
import string
from collections import Counter
from pathlib import Path

# ── paths ─────────────────────────────────────────────────────────────────────

ROOT         = Path(__file__).resolve().parent.parent
EVAL_PATH    = ROOT / "logs" / "evaluation_results_dev.json"
HOTPOT_PATH  = ROOT / "data" / "hotpot_dev_distractor_v1.json"
CSV_OUT      = ROOT / "logs" / "error_analysis.csv"

STANDARD_MENU_SIZE = 10

# ── answer normalisation (SQuAD / HotpotQA official protocol) ─────────────────

def _remove_articles(text: str) -> str:
    return re.sub(r"\b(a|an|the)\b", " ", text)

def _whitespace(text: str) -> str:
    return " ".join(text.split())

def _remove_punc(text: str) -> str:
    return "".join(ch for ch in text if ch not in set(string.punctuation))

def normalise(text: str) -> str:
    return _whitespace(_remove_articles(_remove_punc(text.lower())))


def token_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 after SQuAD normalisation."""
    pred_norm = normalise(prediction)
    gold_norm = normalise(ground_truth)

    if pred_norm in {"yes", "no", "noanswer"} or gold_norm in {"yes", "no", "noanswer"}:
        return float(pred_norm == gold_norm)

    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()

    if not pred_tokens or not gold_tokens:
        return 0.0

    common   = Counter(pred_tokens) & Counter(gold_tokens)
    n_common = sum(common.values())

    if n_common == 0:
        return 0.0

    precision = n_common / len(pred_tokens)
    recall    = n_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


# ── gold chunk loading (HotpotQA passage-level indices) ──────────────────────

def load_hotpot(path: Path) -> dict[str, set[int]]:
    """
    Return {qid: set_of_gold_passage_indices}.
    Gold passages = those whose title appears in the supporting_facts list.
    """
    with open(path) as f:
        items = json.load(f)

    gold_map: dict[str, set[int]] = {}
    for item in items:
        sp_titles = {sf[0] for sf in item["supporting_facts"]}
        gold_set  = {
            i
            for i, (title, _) in enumerate(item["context"])
            if title in sp_titles
        }
        gold_map[item["_id"]] = gold_set
    return gold_map


# ── failure categorisation ────────────────────────────────────────────────────

def categorise(
    f1_score:     float,
    chunk_recall: float | None,
) -> str:
    """
    Assign a failure type to a wrong answer.

    Parameters
    ----------
    f1_score     : Token F1 of the predicted answer (0.0 – 1.0)
    chunk_recall : Fraction of gold chunks actually read (None = uncertain)
    """
    if chunk_recall is None:
        return "Index Uncertain"
    if chunk_recall >= 1.0:
        return "Reasoning Failure" if f1_score == 0.0 else "Near Miss"
    return "Retrieval Failure"


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── load data ─────────────────────────────────────────────────────────────
    with open(EVAL_PATH) as f:
        eval_data = json.load(f)
    results = eval_data.get("results", eval_data)
    print(f"Loaded {len(results)} predictions from {EVAL_PATH.name}")

    gold_map = load_hotpot(HOTPOT_PATH)
    print(f"Loaded gold chunks for {len(gold_map)} questions from {HOTPOT_PATH.name}")

    # ── per-question analysis ─────────────────────────────────────────────────
    rows = []

    for r in results:
        qid            = r["qid"]
        question       = r["question"]
        predicted      = str(r.get("predicted", ""))
        correct_answer = str(r.get("correct_answer", ""))
        chunks_read    = r.get("chunks_read", [])
        total_chunks   = r.get("total_chunks", None)

        f1 = token_f1(predicted, correct_answer)

        # Only process wrong answers
        if f1 >= 1.0:
            continue

        # Compute chunk recall if index space is reliable
        if total_chunks == STANDARD_MENU_SIZE and qid in gold_map:
            gold_set     = gold_map[qid]
            read_set     = set(chunks_read)
            overlap      = len(read_set & gold_set)
            recall       = overlap / len(gold_set) if gold_set else None
            gold_chunks  = sorted(gold_set)
        else:
            recall      = None
            gold_chunks = []

        failure_type = categorise(f1, recall)

        rows.append({
            "failure_type":   failure_type,
            "qid":            qid,
            "question":       question,
            "correct_answer": correct_answer,
            "predicted":      predicted,
            "token_f1":       round(f1, 4),
            "chunk_recall":   round(recall, 4) if recall is not None else "",
            "chunks_read":    json.dumps(chunks_read),
            "gold_chunks":    json.dumps(gold_chunks),
        })

    # ── sort: failure_type then token_f1 ascending ────────────────────────────
    TYPE_ORDER = {
        "Reasoning Failure": 0,
        "Near Miss":         1,
        "Retrieval Failure": 2,
        "Index Uncertain":   3,
    }
    rows.sort(key=lambda r: (TYPE_ORDER.get(r["failure_type"], 9), r["token_f1"]))

    # ── write CSV ─────────────────────────────────────────────────────────────
    fieldnames = [
        "failure_type", "qid", "question", "correct_answer", "predicted",
        "token_f1", "chunk_recall", "chunks_read", "gold_chunks",
    ]
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} wrong-answer rows → {CSV_OUT.name}")

    # ── summary report ────────────────────────────────────────────────────────
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["failure_type"]] = counts.get(row["failure_type"], 0) + 1

    total_wrong = len(rows)

    print()
    print("=" * 58)
    print("  SFT Error Analysis — Wrong Answers Only")
    print("=" * 58)
    print(f"  Total wrong answers   : {total_wrong} / {len(results)}")
    print()

    for ftype in ["Reasoning Failure", "Near Miss", "Retrieval Failure", "Index Uncertain"]:
        n = counts.get(ftype, 0)
        pct = n / total_wrong * 100 if total_wrong else 0
        print(f"  {ftype:<22} : {n:>3}  ({pct:5.1f}% of wrong)")

    print("=" * 58)

    # ── per-type examples ─────────────────────────────────────────────────────
    for ftype in ["Reasoning Failure", "Near Miss", "Retrieval Failure"]:
        subset = [r for r in rows if r["failure_type"] == ftype]
        if not subset:
            continue
        ex = subset[0]
        print(f"\n  Example — {ftype}:")
        print(f"    Q:         {ex['question'][:90]}")
        print(f"    Gold:      {ex['correct_answer']}")
        print(f"    Predicted: {ex['predicted']}")
        print(f"    Token F1:  {ex['token_f1']}   Chunk Recall: {ex['chunk_recall']}")
        if ex["gold_chunks"]:
            print(f"    Gold idx:  {ex['gold_chunks']}  Read: {ex['chunks_read']}")


if __name__ == "__main__":
    main()
