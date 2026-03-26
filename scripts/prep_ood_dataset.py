#!/usr/bin/env python3
"""
prep_ood_dataset.py

Unified OOD generalisation test generator for Budget-Aware Active Reading.

Transforms two completely different multi-hop QA datasets into the exact
oracle_traces_dev.json schema consumed by budget_env.py without any code
changes — enabling instant OOD evaluation the moment an RL model is ready.

Supported datasets
──────────────────
  2wiki   — 2WikiMultihopQA (12 576 val examples), a Wikipedia-grounded
             multi-hop dataset with bridge, comparison, compositional and
             inference question types.  Completely disjoint from HotpotQA.

  musique — MuSiQue (4 834 val examples, answerable subset ~2 400).
            2-to-4-hop questions over Wikipedia.  Replicates the logic of
            the existing prep_musique_ood.py for completeness.

Output schema per trace (budget_env.py contract)
─────────────────────────────────────────────────
{
  "qid":        str,
  "question":   str,
  "answer":     str,
  "menu": [
    {"idx": int, "title": str, "gist": str, "full_text": str},
    ...
  ],
  "gold_chunks": [int, ...]   # menu idx values of supporting paragraphs
}

Usage
─────
  python prep_ood_dataset.py                        # 2wiki, 200 q, validation
  python prep_ood_dataset.py --dataset musique      # MuSiQue, 200 q
  python prep_ood_dataset.py --dataset 2wiki --n 500 --split test
  python prep_ood_dataset.py --dataset 2wiki --output my_test.json
"""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from datasets import load_dataset

# ── constants ─────────────────────────────────────────────────────────────────

BASE = Path(__file__).parent

# HuggingFace dataset IDs tried in order; first success is used.
HF_CANDIDATES: dict[str, list[str]] = {
    "2wiki":   [
        "framolfese/2WikiMultihopQA",   # HotpotQA-style repack; 12 576 val examples
        "xanhho/2WikiMultihopQA",       # fallback mirror
    ],
    "musique": [
        "bdsaglam/musique",             # confirmed working; 4 834 val examples
    ],
}

DEFAULT_OUTPUT: dict[str, str] = {
    "2wiki":   "2wiki_ood_test.json",
    "musique": "musique_ood_test.json",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def first_sentence(text: str) -> str:
    """
    Extract the first sentence from a paragraph as the chunk gist.
    Falls back to the first 150 characters when no boundary is found.
    """
    for sep in (". ", "! ", "? "):
        pos = text.find(sep)
        if pos != -1:
            return text[: pos + 1].strip()
    return text[:150].strip()


# ── dataset transforms ────────────────────────────────────────────────────────

def transform_2wiki(example: dict) -> dict:
    """
    Transform a single framolfese/2WikiMultihopQA example.

    The dataset stores context and supporting_facts as HuggingFace
    dict-of-lists (sequences) format:
        context          = {"title": [...], "sentences": [[...], ...]}
        supporting_facts = {"title": [...], "sent_id":  [...]}

    Menu items are re-indexed 0…N-1 using enumerate() position so the
    model always sees [Chunk 0], [Chunk 1], … as in HotpotQA training.
    """
    ctx    = example["context"]
    titles = ctx["title"]        # list[str]
    sents  = ctx["sentences"]    # list[list[str]]

    sp_titles = set(example["supporting_facts"]["title"])

    menu        = []
    gold_chunks = []

    for i, (title, sentence_list) in enumerate(zip(titles, sents)):
        full_text = " ".join(sentence_list)
        menu.append({
            "idx":       i,
            "title":     title,
            "gist":      first_sentence(full_text),
            "full_text": full_text,
        })
        if title in sp_titles:
            gold_chunks.append(i)

    return {
        "qid":         example["id"],          # "id", not "_id"
        "question":    example["question"],
        "answer":      example["answer"],
        "menu":        menu,
        "gold_chunks": gold_chunks,
    }


def transform_musique(example: dict) -> dict:
    """
    Transform a single bdsaglam/musique example.

    Paragraphs are re-indexed 0…N-1 (enumerate position), NOT using
    MuSiQue's internal idx field.
    """
    menu        = []
    gold_chunks = []

    for i, para in enumerate(example["paragraphs"]):
        menu.append({
            "idx":       i,
            "title":     para["title"],
            "gist":      first_sentence(para["paragraph_text"]),
            "full_text": para["paragraph_text"],
        })
        if para["is_supporting"]:
            gold_chunks.append(i)

    return {
        "qid":         example["id"],
        "question":    example["question"],
        "answer":      example["answer"],
        "menu":        menu,
        "gold_chunks": gold_chunks,
    }


TRANSFORMS: dict[str, Callable[[dict], dict]] = {
    "2wiki":   transform_2wiki,
    "musique": transform_musique,
}

FILTERS: dict[str, Callable[[dict], bool]] = {
    "2wiki":   lambda ex: True,              # fully answerable by construction
    "musique": lambda ex: ex["answerable"],  # keep only answerable questions
}


# ── loading ───────────────────────────────────────────────────────────────────

def load_with_fallback(dataset_key: str, split: str):
    """Try each HF candidate in order; return the first that loads."""
    candidates = HF_CANDIDATES[dataset_key]
    last_exc   = None
    for hf_id in candidates:
        print(f"  Trying {hf_id} …")
        try:
            ds = load_dataset(hf_id, split=split)
            print(f"  Loaded {hf_id}  ({len(ds)} examples)")
            return ds, hf_id
        except Exception as exc:
            print(f"  Failed: {exc}")
            last_exc = exc
    raise RuntimeError(
        f"Could not load '{dataset_key}' from any candidate: {candidates}"
    ) from last_exc


# ── pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(
    dataset_key: str,
    split: str,
    n_sample: int,
    seed: int,
    output_path: Path,
) -> None:
    print("=" * 62)
    print(f"  OOD Dataset Preprocessor — {dataset_key.upper()}")
    print("=" * 62)
    print(f"  split   : {split}")
    print(f"  n       : {n_sample}")
    print(f"  seed    : {seed}")
    print(f"  output  : {output_path}")
    print()

    # ── load ──────────────────────────────────────────────────────────────────
    ds, hf_id = load_with_fallback(dataset_key, split)
    print(f"Total examples in split : {len(ds)}")

    # ── filter ────────────────────────────────────────────────────────────────
    filter_fn = FILTERS[dataset_key]
    eligible  = [ex for ex in ds if filter_fn(ex)]
    print(f"Eligible after filter   : {len(eligible)}")

    if len(eligible) < n_sample:
        raise ValueError(
            f"Only {len(eligible)} eligible examples — cannot sample {n_sample}."
        )

    # ── sample ────────────────────────────────────────────────────────────────
    rng    = random.Random(seed)
    sample = rng.sample(eligible, n_sample)
    print(f"Sampled                 : {n_sample}  (seed={seed})")

    # ── transform ─────────────────────────────────────────────────────────────
    transform_fn = TRANSFORMS[dataset_key]
    traces = [transform_fn(ex) for ex in sample]

    # ── stats ──────────────────────────────────────────────────────────────────
    avg_menu = sum(len(t["menu"])        for t in traces) / n_sample
    avg_gold = sum(len(t["gold_chunks"]) for t in traces) / n_sample
    min_gold = min(len(t["gold_chunks"]) for t in traces)
    max_gold = max(len(t["gold_chunks"]) for t in traces)

    print(f"\nDataset statistics")
    print(f"  Source                : {hf_id}")
    print(f"  Avg menu size         : {avg_menu:.1f} paragraphs / question")
    print(f"  Avg gold chunks       : {avg_gold:.1f}  (min={min_gold}, max={max_gold})")

    # ── save ──────────────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"traces": traces}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {n_sample} traces → {output_path}")

    # ── smoke-test ────────────────────────────────────────────────────────────
    print("\nSmoke-test: verifying schema against budget_env.py contract …")
    t0 = traces[0]
    assert "qid"         in t0,                  "missing qid"
    assert "question"    in t0,                  "missing question"
    assert "answer"      in t0,                  "missing answer"
    assert "menu"        in t0,                  "missing menu"
    assert "gold_chunks" in t0,                  "missing gold_chunks"
    assert len(t0["menu"]) > 0,                  "menu is empty"

    m0 = t0["menu"][0]
    assert "idx"       in m0,                    "menu item missing idx"
    assert "title"     in m0,                    "menu item missing title"
    assert "gist"      in m0,                    "menu item missing gist"
    assert "full_text" in m0,                    "menu item missing full_text"
    assert m0["idx"] == 0,                        "first menu item idx should be 0"
    assert all(
        t0["menu"][i]["idx"] == i
        for i in range(len(t0["menu"]))
    ),                                            "idx values not sequential"
    assert all(
        gc in range(len(t0["menu"]))
        for gc in t0["gold_chunks"]
    ),                                            "gold_chunks out of menu range"
    assert len(t0["gold_chunks"]) > 0,            "no gold chunks found (check is_supporting / supporting_facts)"

    print("  All checks passed.")

    # ── preview ───────────────────────────────────────────────────────────────
    print("\nSample question preview:")
    print(f"  qid      : {t0['qid']}")
    print(f"  question : {t0['question']}")
    print(f"  answer   : {t0['answer']}")
    print(f"  menu[0]  : [{m0['idx']}] {m0['title']}: {m0['gist'][:80]}…")
    print(f"  gold     : {t0['gold_chunks']}")
    print("\nDone.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate OOD evaluation traces for budget_env.py.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset",
        choices=list(HF_CANDIDATES.keys()),
        default="2wiki",
        help="OOD dataset to process.",
    )
    p.add_argument(
        "--n",
        type=int,
        default=200,
        metavar="N",
        help="Number of questions to sample.",
    )
    p.add_argument(
        "--split",
        default="validation",
        help="HuggingFace dataset split.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    p.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "Output JSON path.  Defaults to "
            "{dataset}_ood_test.json in the script directory."
        ),
    )
    return p.parse_args()


def main() -> None:
    args        = parse_args()
    output_path = (
        Path(args.output) if args.output
        else BASE / DEFAULT_OUTPUT[args.dataset]
    )
    run_pipeline(
        dataset_key = args.dataset,
        split       = args.split,
        n_sample    = args.n,
        seed        = args.seed,
        output_path = output_path,
    )


if __name__ == "__main__":
    main()
