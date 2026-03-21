#!/usr/bin/env python3
"""
prep_musique_ood.py

Prepares a 200-question OOD generalization test from the MuSiQue validation
split, formatted as the oracle_traces_dev.json schema so that budget_env.py
can run on it without any code changes.

Source : bdsaglam/musique  (HuggingFace, validation split)
Output : musique_ood_test.json

Schema produced per trace
─────────────────────────
{
  "qid":        str,          # MuSiQue question id
  "question":   str,
  "answer":     str,
  "menu": [
    {
      "idx":       int,        # 0-indexed position in this question's menu
      "title":     str,        # paragraph title
      "gist":      str,        # first sentence (shown in menu preview)
      "full_text": str         # full paragraph (revealed on READ_<i>)
    },
    ...
  ],
  "gold_chunks": [int, ...]   # idx values of supporting paragraphs
}

Note on idx
───────────
Menu items are re-indexed 0…N-1 (enumerate position), NOT using MuSiQue's
internal paragraph idx field.  This matches the sequential labelling the SFT
model was trained on (HotpotQA menus were always [Chunk 0], [Chunk 1], …).
"""

import json
import random
from pathlib import Path

from datasets import load_dataset

# ── config ────────────────────────────────────────────────────────────────────

DATASET_ID   = "bdsaglam/musique"
SPLIT        = "validation"
N_SAMPLE     = 200
SEED         = 42
OUTPUT_PATH  = Path(__file__).parent / "musique_ood_test.json"


# ── helpers ───────────────────────────────────────────────────────────────────

def first_sentence(text: str) -> str:
    """
    Extract the first sentence from a paragraph as the chunk gist.

    Falls back to the first 150 characters when no sentence boundary is found.
    """
    for sep in (". ", "! ", "? "):
        pos = text.find(sep)
        if pos != -1:
            return text[: pos + 1].strip()
    return text[:150].strip()


def transform(example: dict) -> dict:
    """
    Convert a single MuSiQue example into an oracle-trace dict.

    Paragraphs are re-indexed 0…N-1 so the menu always starts at [Chunk 0],
    matching the HotpotQA training distribution.
    """
    menu        = []
    gold_chunks = []

    for new_idx, para in enumerate(example["paragraphs"]):
        menu.append({
            "idx":       new_idx,
            "title":     para["title"],
            "gist":      first_sentence(para["paragraph_text"]),
            "full_text": para["paragraph_text"],
        })
        if para["is_supporting"]:
            gold_chunks.append(new_idx)

    return {
        "qid":         example["id"],
        "question":    example["question"],
        "answer":      example["answer"],
        "menu":        menu,
        "gold_chunks": gold_chunks,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("MuSiQue OOD Test Preprocessor")
    print("=" * 60)

    # ── load ──────────────────────────────────────────────────────────────────
    print(f"\nLoading {DATASET_ID} / {SPLIT} …")
    ds = load_dataset(DATASET_ID, split=SPLIT)
    print(f"Total validation examples : {len(ds)}")

    # ── filter answerable ──────────────────────────────────────────────────────
    answerable = [ex for ex in ds if ex["answerable"]]
    print(f"Answerable                : {len(answerable)}")

    if len(answerable) < N_SAMPLE:
        raise ValueError(
            f"Only {len(answerable)} answerable examples available; "
            f"cannot sample {N_SAMPLE}."
        )

    # ── sample ─────────────────────────────────────────────────────────────────
    rng = random.Random(SEED)
    sample = rng.sample(answerable, N_SAMPLE)
    print(f"Sampled                   : {N_SAMPLE}  (seed={SEED})")

    # ── transform ──────────────────────────────────────────────────────────────
    traces = [transform(ex) for ex in sample]

    # ── stats ──────────────────────────────────────────────────────────────────
    avg_menu  = sum(len(t["menu"])        for t in traces) / N_SAMPLE
    avg_gold  = sum(len(t["gold_chunks"]) for t in traces) / N_SAMPLE
    min_gold  = min(len(t["gold_chunks"]) for t in traces)
    max_gold  = max(len(t["gold_chunks"]) for t in traces)

    print(f"\nDataset statistics")
    print(f"  Avg menu size     : {avg_menu:.1f} paragraphs per question")
    print(f"  Avg gold chunks   : {avg_gold:.1f}  (min={min_gold}, max={max_gold})")

    # ── save ───────────────────────────────────────────────────────────────────
    output = {"traces": traces}
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {N_SAMPLE} traces → {OUTPUT_PATH}")

    # ── quick schema smoke-test ────────────────────────────────────────────────
    print("\nSmoke-test: verifying first trace against budget_env.py contract …")
    t0 = traces[0]
    assert "qid"         in t0,              "missing qid"
    assert "question"    in t0,              "missing question"
    assert "answer"      in t0,              "missing answer"
    assert "menu"        in t0,              "missing menu"
    assert "gold_chunks" in t0,              "missing gold_chunks"
    assert len(t0["menu"]) > 0,              "menu is empty"
    m0 = t0["menu"][0]
    assert "idx"       in m0,               "menu item missing idx"
    assert "title"     in m0,               "menu item missing title"
    assert "gist"      in m0,               "menu item missing gist"
    assert "full_text" in m0,               "menu item missing full_text"
    assert m0["idx"] == 0,                   "first menu item idx should be 0"
    assert all(t0["menu"][i]["idx"] == i
               for i in range(len(t0["menu"]))), "idx values not sequential"
    assert all(gc in range(len(t0["menu"]))
               for gc in t0["gold_chunks"]),      "gold_chunks out of menu range"
    print("  All checks passed.")

    print("\nSample question preview:")
    print(f"  qid      : {t0['qid']}")
    print(f"  question : {t0['question']}")
    print(f"  answer   : {t0['answer']}")
    print(f"  menu[0]  : [{m0['idx']}] {m0['title']}: {m0['gist'][:80]}…")
    print(f"  gold     : {t0['gold_chunks']}")
    print("\nDone.")


if __name__ == "__main__":
    main()
