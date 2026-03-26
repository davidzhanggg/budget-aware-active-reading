#!/usr/bin/env python3
"""
audit_sft_model.py
------------------
Diagnostic wrapper for evaluating a fine-tuned SFT model on HotpotQA.

Usage:
    python audit_sft_model.py [path/to/sft_predictions.json]

Defaults:
    predictions : ./sft_predictions.json
    gold        : budget-aware-active-reading/data/hotpot_dev_distractor_v1.json
    chunk map   : budget-aware-active-reading/data/chunks_paragraph.json
    plot output : budget-aware-active-reading/results/sft_audit_pareto.png
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")          # headless — no display required
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Path setup — make evaluate_results importable
# ---------------------------------------------------------------------------

_REPO_ROOT  = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from evaluate_results import (  # noqa: E402
    evaluate_comprehensive,
    compute_chunk_recall,
    f1_score as compute_answer_f1,
)


# ---------------------------------------------------------------------------
# Default file paths
# ---------------------------------------------------------------------------

_GOLD_FILE         = _REPO_ROOT / "data" / "hotpot_dev_distractor_v1.json"
_CHUNK_MAP_FILE    = _REPO_ROOT / "data" / "chunks_paragraph.json"
_SFT_PRED_FILE     = _REPO_ROOT / "sft_predictions.json"
_RESULTS_DIR       = _REPO_ROOT / "results"
_PLOTS_DIR         = _REPO_ROOT / "figures"
_OUTPUT_PLOT       = _REPO_ROOT / "figures" / "sft_audit_pareto.png"

# Candidate paths for pre-computed baseline metrics
_BASELINE_METRICS_JSON = _PLOTS_DIR / "baseline_metrics.json"
_BASELINE_INDIVIDUAL   = {
    "Random":       _REPO_ROOT / "logs" / "baseline_random.json",
    "RAG":          _REPO_ROOT / "logs" / "baseline_rag_top2.json",
    "Full Context": _REPO_ROOT / "logs" / "baseline_full_context.json",
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> object:
    with open(path) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# 1. Core Evaluation
# ---------------------------------------------------------------------------

def run_core_evaluation(
    pred_file: Path,
    gold_file: Path,
    chunk_map_file: Path,
) -> Dict:
    """
    Delegate to evaluate_comprehensive and return the full metrics dict.
    Keys used downstream: 'em', 'f1', 'token_reduction_rate',
    'avg_tokens_per_question'.
    """
    print("[INFO] Running core evaluation via evaluate_comprehensive …")
    metrics = evaluate_comprehensive(
        prediction_file=str(pred_file),
        gold_file=str(gold_file),
        chunk_map_file=str(chunk_map_file),
    )
    return metrics


# ---------------------------------------------------------------------------
# 2. Behavioral Diagnosis
# ---------------------------------------------------------------------------

def _build_chunk_sentence_map(raw_chunk_map: Dict) -> Dict:
    """Convert raw JSON chunk map to the set-of-tuples format needed by
    compute_chunk_recall."""
    return {
        cid: set(tuple(sf) for sf in sfs)
        for cid, sfs in raw_chunk_map.items()
    }


def diagnose_behavior(
    predictions: Dict,
    gold_data: List[Dict],
    chunk_sentence_map: Dict,
) -> Dict:
    """
    Compute per-question chunk retrieval metrics and aggregate.

    Metrics returned
    ----------------
    chunk_precision_pct   – mean % of read chunks that were actual gold facts
                            (low value → over-reading / budget waste)
    chunk_recall_pct      – mean % of gold facts the model retrieved
                            (low value → under-reading / missing evidence)
    premature_stop_rate   – % of questions where chunk recall < 1.0 at answer
                            time (model stopped before reading all evidence)
    reasoning_failure_rate– % of questions where chunk recall == 1.0 *and*
                            token-level F1 == 0.0 (retrieval succeeded but
                            the LLM failed to synthesise the correct answer)
    n_full_recall         – absolute count of questions with 100% chunk recall
    reasoning_failures    – absolute count of reasoning failures
    n_evaluated           – questions present in both predictions and gold
    n_skipped             – qids in predictions with no matching gold entry
    """
    chunks_dict  = predictions.get("chunks", {})
    answers_dict = predictions.get("answer", {})
    gold_lookup  = {q["_id"]: q for q in gold_data}

    total_prec       = 0.0
    total_recall     = 0.0
    premature        = 0
    reasoning_fail   = 0
    n_full_recall    = 0
    n_evaluated      = 0
    n_skipped        = 0

    for qid, pred_chunks in chunks_dict.items():
        if qid not in gold_lookup:
            n_skipped += 1
            continue

        gold_entry = gold_lookup[qid]
        gold_sp    = gold_entry.get("supporting_facts", [])
        if not gold_sp:
            n_skipped += 1
            continue

        # ── Chunk-level retrieval metrics ──────────────────────────────────
        prec, recall, _chunk_f1 = compute_chunk_recall(
            pred_chunks, gold_sp, chunk_sentence_map
        )
        total_prec   += prec
        total_recall += recall

        # ── Premature stopping ─────────────────────────────────────────────
        if recall < 1.0:
            premature += 1

        # ── Reasoning failure ──────────────────────────────────────────────
        # Condition: model retrieved ALL gold evidence (recall == 1.0)
        # yet produced an answer with zero token-level F1 overlap.
        # This isolates pure LLM comprehension/generation failures.
        if recall >= 1.0:
            n_full_recall += 1
            pred_answer  = str(answers_dict.get(qid, ""))
            gold_answer  = str(gold_entry.get("answer", ""))
            answer_f1, _, _ = compute_answer_f1(pred_answer, gold_answer)
            if answer_f1 == 0.0:
                reasoning_fail += 1

        n_evaluated += 1

    if n_evaluated == 0:
        return {
            "chunk_precision_pct":    0.0,
            "chunk_recall_pct":       0.0,
            "premature_stop_rate":    0.0,
            "premature_count":        0,
            "reasoning_failure_rate": 0.0,
            "reasoning_failures":     0,
            "n_full_recall":          0,
            "n_evaluated":            0,
            "n_skipped":              n_skipped,
        }

    return {
        "chunk_precision_pct":    (total_prec     / n_evaluated) * 100,
        "chunk_recall_pct":       (total_recall   / n_evaluated) * 100,
        "premature_stop_rate":    (premature      / n_evaluated) * 100,
        "premature_count":        premature,
        # Reasoning failure rate is expressed over ALL evaluated questions
        # so it is directly comparable to premature_stop_rate on the same
        # denominator.  The companion n_full_recall field lets the reader
        # re-derive the conditional rate (failures | full recall) if needed.
        "reasoning_failure_rate": (reasoning_fail / n_evaluated) * 100,
        "reasoning_failures":     reasoning_fail,
        "n_full_recall":          n_full_recall,
        "n_evaluated":            n_evaluated,
        "n_skipped":              n_skipped,
    }


# ---------------------------------------------------------------------------
# 3. Pareto Plot
# ---------------------------------------------------------------------------

def _load_baselines() -> List[Dict]:
    """
    Try to load baseline results from known locations.
    Strategy:
      1. plots/baseline_metrics.json (list of dicts written by BaselineEvaluator)
      2. Individual JSON files in results/ for each named baseline
    Returns a (possibly empty) list of dicts with keys: name, f1, avg_tokens.
    """
    # Strategy 1 — aggregated JSON
    if _BASELINE_METRICS_JSON.exists():
        raw = _load_json(_BASELINE_METRICS_JSON)
        if isinstance(raw, list) and raw:
            baselines = []
            for entry in raw:
                if "f1" in entry and "avg_tokens" in entry:
                    baselines.append({
                        "name":       entry.get("name", "Baseline"),
                        "f1":         float(entry["f1"]),
                        "avg_tokens": float(entry["avg_tokens"]),
                    })
            if baselines:
                print(f"[INFO] Loaded {len(baselines)} baseline(s) from "
                      f"{_BASELINE_METRICS_JSON.relative_to(_REPO_ROOT)}")
                return baselines

    # Strategy 2 — individual files
    baselines = []
    for name, path in _BASELINE_INDIVIDUAL.items():
        if path.exists():
            entry = _load_json(path)
            if "f1" in entry and "avg_tokens" in entry:
                baselines.append({
                    "name":       name,
                    "f1":         float(entry["f1"]),
                    "avg_tokens": float(entry["avg_tokens"]),
                })
                print(f"[INFO] Loaded baseline '{name}' from "
                      f"{path.relative_to(_REPO_ROOT)}")

    if not baselines:
        print("[WARNING] No baseline result files found. "
              "Run baselines/plot_baselines.py first to populate them. "
              "Plotting SFT model alone.")

    return baselines


def _pareto_frontier(points: List[Dict]) -> List[Dict]:
    """
    Return the Pareto-optimal subset (minimise tokens, maximise F1).
    Points sorted by ascending avg_tokens; keep a point if its F1 is strictly
    higher than all previously accepted points.
    """
    sorted_pts = sorted(points, key=lambda p: p["avg_tokens"])
    frontier   = []
    best_f1    = -1.0
    for pt in sorted_pts:
        if pt["f1"] > best_f1:
            frontier.append(pt)
            best_f1 = pt["f1"]
    return frontier


def plot_sft_pareto(
    f1_score:   float,
    avg_tokens: float,
    output_path: Path,
) -> None:
    """
    Load existing baseline results, add SFT as a star, draw the Pareto
    frontier, and save the figure to output_path.
    """
    os.makedirs(output_path.parent, exist_ok=True)

    baselines = _load_baselines()

    # ---- Build the figure ------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 7))

    _COLOURS  = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    _MARKERS  = ["o", "s", "^", "D"]
    _SFT_COL  = "#E91E63"

    # Plot each baseline
    for i, b in enumerate(baselines):
        col = _COLOURS[i % len(_COLOURS)]
        mrk = _MARKERS[i % len(_MARKERS)]
        ax.scatter(
            b["avg_tokens"], b["f1"] * 100,
            color=col, marker=mrk, s=160, zorder=3,
            label=b["name"],
        )
        ax.annotate(
            b["name"],
            (b["avg_tokens"], b["f1"] * 100),
            textcoords="offset points", xytext=(8, 4),
            fontsize=10, color=col,
        )

    # Plot SFT as a star
    sft_f1_pct = f1_score * 100
    ax.scatter(
        avg_tokens, sft_f1_pct,
        color=_SFT_COL, marker="*", s=600, zorder=5,
        label=f"SFT Model  (F1 = {sft_f1_pct:.1f}%)",
    )
    ax.annotate(
        "SFT Model",
        (avg_tokens, sft_f1_pct),
        textcoords="offset points", xytext=(8, 4),
        fontsize=10, color=_SFT_COL, fontweight="bold",
    )

    # Pareto frontier over all points
    all_points = baselines + [{"name": "SFT", "f1": f1_score, "avg_tokens": avg_tokens}]
    frontier   = _pareto_frontier(all_points)
    if len(frontier) > 1:
        px = [p["avg_tokens"] for p in frontier]
        py = [p["f1"] * 100   for p in frontier]
        ax.plot(px, py, "k--", alpha=0.45, linewidth=1.5, label="Pareto Frontier")

    # Formatting
    title = (
        "Budget–Accuracy Tradeoff: SFT Model vs Baselines"
        if baselines
        else "Budget–Accuracy Tradeoff: SFT Model (no baselines found)"
    )
    ax.set_xlabel("Average Tokens Used per Question", fontsize=12)
    ax.set_ylabel("F1 Score (%)", fontsize=12)
    ax.set_title(title, fontsize=13, pad=12)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved → {output_path.relative_to(_REPO_ROOT)}")


# ---------------------------------------------------------------------------
# 4. Formatted Report
# ---------------------------------------------------------------------------

def print_report(core: Dict, behavior: Dict, plot_path: Path) -> None:
    """Print a clean, copy-pasteable diagnostic report to stdout."""
    bar = "=" * 62

    em_pct  = core.get("em",  0.0) * 100
    f1_pct  = core.get("f1",  0.0) * 100
    trr_pct = core.get("token_reduction_rate", 0.0) * 100
    avg_tok = core.get("avg_tokens_per_question", 0.0)

    cp  = behavior.get("chunk_precision_pct",    0.0)
    cr  = behavior.get("chunk_recall_pct",        0.0)
    psr = behavior.get("premature_stop_rate",     0.0)
    pc  = behavior.get("premature_count",         0)
    rfr = behavior.get("reasoning_failure_rate",  0.0)
    rf  = behavior.get("reasoning_failures",      0)
    nfr = behavior.get("n_full_recall",           0)
    n   = behavior.get("n_evaluated",             0)
    sk  = behavior.get("n_skipped",               0)

    waste_pct   = 100.0 - cp
    missing_pct = 100.0 - cr
    # Conditional reasoning failure rate: failures / questions with full recall
    cond_rfr = (rf / nfr * 100) if nfr > 0 else 0.0

    print()
    print(bar)
    print("  SFT MODEL AUDIT REPORT")
    print(bar)
    print()
    print("[ CORE EVALUATION ]")
    print(f"  Exact Match (EM)          : {em_pct:>6.2f}%")
    print(f"  F1 Score                  : {f1_pct:>6.2f}%")
    print(f"  Token Reduction Rate (TRR): {trr_pct:>6.2f}%")
    print(f"  Avg Tokens / Question     : {avg_tok:>6.1f}")
    print()
    print("[ BEHAVIORAL DIAGNOSIS ]")
    print(f"  Questions evaluated       : {n}")
    if sk:
        print(f"  Questions skipped (no gold): {sk}")
    print()
    print(f"  Chunk Precision           : {cp:>6.2f}%")
    print(f"    \u2192 Of chunks the model READ, {cp:.1f}% were gold supporting facts.")
    print(f"    \u2192 {waste_pct:.1f}% were wasted budget on non-essential passages.")
    print()
    print(f"  Chunk Recall              : {cr:>6.2f}%")
    print(f"    \u2192 The model retrieved {cr:.1f}% of the required gold facts.")
    print(f"    \u2192 {missing_pct:.1f}% of necessary evidence was NEVER read.")
    print()
    print(f"  Premature Stopping Rate   : {psr:>6.2f}%  ({pc} / {n} questions)")
    print(f"    \u2192 In {psr:.1f}% of questions, the model called ANSWER: before")
    print(f"      achieving 100% chunk recall (answered with incomplete evidence).")
    print()
    print(f"  Reasoning Failure Rate    : {rfr:>6.2f}%  ({rf} / {n} questions)")
    print(f"    \u2192 {nfr} questions achieved 100% chunk recall.")
    print(f"    \u2192 Of those, {rf} ({cond_rfr:.1f}%) still produced F1 = 0.")
    print(f"    \u2192 Retrieval succeeded but the LLM failed to synthesise the answer.")
    print()
    print("[ VISUAL OUTPUT ]")
    print(f"  Pareto plot saved to: {plot_path.relative_to(_REPO_ROOT)}")
    print()
    print(bar)
    print()


# ---------------------------------------------------------------------------
# 5. main
# ---------------------------------------------------------------------------

def _extract_flat_chunk_map(path: Path) -> Dict:
    """
    chunks_paragraph.json has a nested layout:
        { "strategy": ..., "chunk_mapping": {chunk_id: [[title, sent_id], ...]}, ... }

    evaluate_comprehensive expects a flat {chunk_id: [[title, sent_id], ...]} dict.
    Return the flat mapping whether or not the nesting exists.
    """
    raw = _load_json(path)
    if isinstance(raw, dict) and "chunk_mapping" in raw:
        return raw["chunk_mapping"]
    return raw   # already flat


def main(pred_file: Optional[Path] = None) -> None:
    pred_file = pred_file or _SFT_PRED_FILE

    # --- Validate inputs ---------------------------------------------------
    for label, path in [
        ("predictions",  pred_file),
        ("gold data",    _GOLD_FILE),
        ("chunk map",    _CHUNK_MAP_FILE),
    ]:
        if not path.exists():
            print(f"[ERROR] {label} file not found: {path}", file=sys.stderr)
            sys.exit(1)

    # --- Load and flatten chunk map (done once; reused for eval + diagnosis) -
    print("[INFO] Loading chunk map (this may take a moment for 80 MB file) …")
    flat_chunk_map = _extract_flat_chunk_map(_CHUNK_MAP_FILE)

    # evaluate_comprehensive needs a file path, so write a temp file
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as tmp:
        json.dump(flat_chunk_map, tmp)
        tmp_chunk_map_path = tmp.name

    try:
        # --- Core evaluation -----------------------------------------------
        core_metrics = run_core_evaluation(
            pred_file, _GOLD_FILE, Path(tmp_chunk_map_path)
        )

        # --- Load gold data and predictions for diagnosis ------------------
        print("[INFO] Loading gold data for behavioral diagnosis …")
        gold_data      = _load_json(_GOLD_FILE)
        chunk_sent_map = _build_chunk_sentence_map(flat_chunk_map)
        predictions    = _load_json(pred_file)

        # --- Behavioral diagnosis ------------------------------------------
        print("[INFO] Running behavioral diagnosis …")
        behavior_metrics = diagnose_behavior(predictions, gold_data, chunk_sent_map)

        # --- Report --------------------------------------------------------
        print_report(core_metrics, behavior_metrics, _OUTPUT_PLOT)

        # --- Pareto plot ---------------------------------------------------
        plot_sft_pareto(
            f1_score=core_metrics.get("f1", 0.0),
            avg_tokens=core_metrics.get("avg_tokens_per_question", 0.0),
            output_path=_OUTPUT_PLOT,
        )

    finally:
        os.unlink(tmp_chunk_map_path)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
    else:
        main()
