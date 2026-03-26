#!/usr/bin/env python3
"""
audit_sft_behavior.py

Deep behavioral analysis of SFT model evaluation results against HotpotQA oracle.

Merges evaluation_results_dev.json with hotpot_dev_distractor_v1.json on qid,
then computes:

  Chunk Precision       : of all chunks the model read, what % were gold passages?
  Chunk Recall          : what % of required gold passages did the model find?
  Premature Stop Rate   : % questions where model stopped before 100% recall
  Reasoning Failure Rate: % questions with 100% recall but wrong answer

Outputs:
  - Aggregate metrics printed to stdout
  - sft_audit_details.csv  with per-question breakdown

NOTES ON GOLD SOURCE
--------------------
Gold chunks are derived from HotpotQA supporting_facts: for each question, the
context is a list of 10 paragraphs; gold passage indices are the positions of
paragraphs whose titles appear in supporting_facts.

The evaluation was run with oracle_traces_dev.json (not in this repo). That file
wrapped the HotpotQA paragraphs as a numbered menu. For the 66/100 questions whose
menu had exactly 10 items (standard HotpotQA format), the passage indices align
perfectly with chunks_read. For the remaining 34 questions with non-standard menu
sizes (11-17 items), extra passages were added to the menu and the gold indices
may be shifted — those questions are flagged in the CSV as 'Index Uncertain'.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

# ── paths ─────────────────────────────────────────────────────────────────────

ROOT        = Path(__file__).resolve().parent.parent
EVAL_PATH   = ROOT / "logs" / "evaluation_result_dev_250.json"
HOTPOT_PATH = ROOT / "data" / "hotpot_dev_distractor_v1.json"
CSV_OUT     = ROOT / "logs" / "sft_audit_details.csv"

STANDARD_MENU_SIZE = 10   # HotpotQA distractor setting always has 10 paragraphs


# ── load data ─────────────────────────────────────────────────────────────────

def load_eval(path: Path) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    return data["results"]


def load_hotpot(path: Path) -> dict[str, dict]:
    """Return {qid: hotpot_entry} lookup."""
    with open(path) as f:
        items = json.load(f)
    return {item["_id"]: item for item in items}


def gold_passage_indices(hotpot_entry: dict) -> set[int]:
    """Indices of supporting passages in the HotpotQA context list."""
    sp_titles = {sf[0] for sf in hotpot_entry["supporting_facts"]}
    return {i for i, (title, _) in enumerate(hotpot_entry["context"])
            if title in sp_titles}


# ── per-question metrics ───────────────────────────────────────────────────────

def compute_precision_recall(chunks_read: list[int], gold_set: set[int]):
    """Return (precision, recall) as floats in [0, 1]."""
    if not gold_set:
        return 0.0, 0.0
    read_set = set(chunks_read)
    overlap   = len(read_set & gold_set)
    precision = overlap / len(read_set) if read_set else 0.0
    recall    = overlap / len(gold_set)
    return precision, recall


def categorize(recall: float, precision: float, is_correct: bool) -> str:
    """
    Assign one of four mutually exclusive error categories.

      Perfect        – 100% recall, 100% precision, correct answer
      Over-Read      – 100% recall, read extra chunks, correct answer
      Reasoning Fail – 100% recall, wrong answer
      Premature Stop – recall < 100%
    """
    if recall < 1.0:
        return "Premature Stop"
    if not is_correct:
        return "Reasoning Fail"
    if precision < 1.0:
        return "Over-Read"
    return "Perfect"


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("SFT Behavioral Audit")
    print("=" * 70)
    print()
    print("Gold source  : hotpot_dev_distractor_v1.json (supporting passage indices)")
    print("Eval source  : evaluation_results_dev.json")
    print()
    print("NOTE: 66/100 questions have standard 10-item menus → exact gold mapping.")
    print("      34/100 have non-standard menu sizes (11-17 items) → gold indices")
    print("      may be offset; those rows are flagged 'Index Uncertain' in CSV.")
    print()

    eval_results = load_eval(EVAL_PATH)
    hotpot       = load_hotpot(HOTPOT_PATH)

    n_total       = len(eval_results)
    n_missing     = 0
    n_uncertain   = 0

    rows       = []
    precisions = []
    recalls    = []
    premature_stop_count   = 0
    reasoning_fail_count   = 0

    for r in eval_results:
        qid         = r["qid"]
        question    = r["question"]
        is_correct  = r["is_correct"]
        chunks_read = r["chunks_read"]
        total_chunks = r["total_chunks"]

        entry = hotpot.get(qid)
        if entry is None:
            n_missing += 1
            continue

        gold_set = gold_passage_indices(entry)
        uncertain = (total_chunks != STANDARD_MENU_SIZE)
        if uncertain:
            n_uncertain += 1

        precision, recall = compute_precision_recall(chunks_read, gold_set)
        category = categorize(recall, precision, is_correct)
        if uncertain:
            category = "Index Uncertain"

        # Only include standard-menu questions in aggregate metrics
        if not uncertain:
            precisions.append(precision)
            recalls.append(recall)
            if recall < 1.0:
                premature_stop_count += 1
            elif not is_correct:
                reasoning_fail_count += 1

        rows.append({
            "qid":            qid,
            "question":       question,
            "is_correct":     is_correct,
            "precision":      round(precision, 4),
            "recall":         round(recall, 4),
            "error_category": category,
        })

    n_standard = len(precisions)   # questions contributing to aggregate
    if n_standard == 0:
        print("ERROR: no standard-menu questions found.")
        sys.exit(1)

    avg_precision  = sum(precisions) / n_standard
    avg_recall     = sum(recalls)    / n_standard
    premature_rate = premature_stop_count / n_standard * 100
    reasoning_rate = reasoning_fail_count / n_standard * 100

    # Category distribution (standard-menu only)
    standard_rows = [r for r in rows if r["error_category"] != "Index Uncertain"]
    cat_counts    = Counter(r["error_category"] for r in standard_rows)

    # ── print results ─────────────────────────────────────────────────────────
    print("─" * 70)
    print(f"AGGREGATE METRICS  (standard 10-item menus: {n_standard}/{n_total})")
    print("─" * 70)
    if n_missing:
        print(f"  Skipped (not in HotpotQA)    : {n_missing}")
    if n_uncertain:
        print(f"  Excluded from agg. (non-standard menu) : {n_uncertain}")
    print()
    print(f"  Chunk Precision              : {avg_precision:.4f}  ({avg_precision*100:.1f}%)")
    print(f"    Of all chunks the model read, what % were gold passages?")
    print()
    print(f"  Chunk Recall                 : {avg_recall:.4f}  ({avg_recall*100:.1f}%)")
    print(f"    What % of required gold passages did the model find?")
    print()
    print(f"  Premature Stop Rate          : {premature_rate:.1f}%  ({premature_stop_count}/{n_standard})")
    print(f"    Model answered without achieving 100% recall")
    print()
    print(f"  Reasoning Failure Rate       : {reasoning_rate:.1f}%  ({reasoning_fail_count}/{n_standard})")
    print(f"    100% recall but answer still wrong")
    print()
    print("─" * 70)
    print(f"ERROR CATEGORY BREAKDOWN  (standard-menu questions only)")
    print("─" * 70)
    for cat in ("Perfect", "Over-Read", "Reasoning Fail", "Premature Stop"):
        count = cat_counts.get(cat, 0)
        pct   = count / n_standard * 100
        print(f"  {cat:<20s} : {count:4d}  ({pct:5.1f}%)")
    print()

    # ── save CSV ──────────────────────────────────────────────────────────────
    fieldnames = ["qid", "question", "is_correct", "precision", "recall", "error_category"]
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Detailed CSV saved to: {CSV_OUT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
