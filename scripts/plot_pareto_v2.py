#!/usr/bin/env python3
"""
plot_pareto_v2.py

Publication-quality Pareto frontier plot using the official Token F1 metric.

Models
------
  Random (K=2)       — expected, from BASELINE_IMPLEMENTATION_COMPLETE.txt
  BM25 RAG (K=2)     — expected, from BASELINE_IMPLEMENTATION_COMPLETE.txt
  Full Context       — expected, from BASELINE_IMPLEMENTATION_COMPLETE.txt
  SFT Active Reader  — empirically computed from evaluation_results_dev.json

Key story
---------
  SFT Active Reader matches Full Context F1 (~65 %) at 5× lower token cost
  (2 vs 10.45 avg chunks), placing it on the Pareto frontier.

Output
------
  results/pareto_official_f1.png
"""

import json
import re
import string
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────

BASE      = Path(__file__).parent
EVAL_PATH = BASE / "evaluation_results_dev.json"
OUT_PATH  = BASE / "results" / "pareto_official_f1.png"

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
    """Token-level F1 (bag-of-words after normalisation)."""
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


# ── load SFT metrics from real evaluation data ─────────────────────────────────

def load_sft_metrics(eval_path: Path) -> tuple[float, float]:
    """
    Return (avg_token_f1, avg_chunks_read) computed live from
    evaluation_results_dev.json using the official SQuAD/HotpotQA pipeline.
    """
    with open(eval_path) as f:
        data = json.load(f)

    results    = data.get("results", data)
    avg_chunks = data["metrics"]["avg_chunks_read"]

    f1_scores = [
        token_f1(str(r["predicted"]), str(r["correct_answer"]))
        for r in results
    ]
    avg_f1 = sum(f1_scores) / len(f1_scores)
    return avg_f1, avg_chunks


# ── baseline data (documented expected values) ─────────────────────────────────
#
# No inference result JSON files exist — the baseline scripts (run_random.py,
# run_standard_rag.py, run_full_context.py) require full Llama-3-8B inference
# runs that have not yet been executed.
#
# Values taken from BASELINE_IMPLEMENTATION_COMPLETE.txt (lines 118-123),
# cross-checked with BASELINE_QUICKSTART.md and baselines/README.md.
# All three sources agree on the midpoints used here.
#
# (label, f1, avg_chunks, color, marker, size, zorder)
BASELINES = [
    ("Random (K=2)",   0.32,  2.0,   "#e74c3c", "o", 120, 3),
    ("BM25 RAG (K=2)", 0.48,  2.0,   "#3498db", "s", 130, 3),
    ("Full Context",   0.65,  10.45, "#2ecc71", "^", 160, 3),
]


# ── Pareto frontier ────────────────────────────────────────────────────────────

def pareto_frontier(models):
    """
    Return (chunks, f1) points on the upper-left Pareto frontier,
    sorted ascending by chunks.
    """
    pts = sorted([(f1, chunks) for _, f1, chunks, *_ in models], key=lambda p: p[1])
    frontier, best_f1 = [], -1.0
    for f1, chunks in pts:
        if f1 > best_f1:
            best_f1 = f1
            frontier.append((chunks, f1))
    return frontier


# ── plot ───────────────────────────────────────────────────────────────────────

def make_plot(models, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    # ── Pareto frontier line ──────────────────────────────────────────────────
    frontier = pareto_frontier(models)
    if len(frontier) >= 2:
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(
            fx, fy,
            color="#555555",
            linewidth=2.2,
            linestyle="--",
            zorder=2,
            label="Pareto Frontier",
            alpha=0.75,
        )

    # ── scatter points ────────────────────────────────────────────────────────
    label_offsets = {
        "Random (K=2)":      (-0.15, -0.055),
        "BM25 RAG (K=2)":    (-0.15,  0.025),
        "Full Context":      ( 0.25, -0.015),
        "SFT Active Reader": (-0.15,  0.035),
    }

    for label, f1, chunks, color, marker, size, zorder in models:
        is_sft = label == "SFT Active Reader"

        # Amber glow halo for SFT star
        if is_sft:
            ax.scatter(
                chunks, f1,
                s=size * 1.6,
                color="#FFA500",
                marker=marker,
                alpha=0.25,
                zorder=zorder - 1,
            )

        ax.scatter(
            chunks, f1,
            s=size,
            color=color,
            marker=marker,
            edgecolors="black" if not is_sft else "#8B6914",
            linewidths=1.5 if not is_sft else 2.0,
            zorder=zorder,
            label=label,
        )

        # Annotation
        dx, dy    = label_offsets.get(label, (0.15, 0.015))
        suffix    = " (Empirical)" if is_sft else " (Expected)"
        ann_label = f"{label}{suffix}\n({f1 * 100:.1f}%, {chunks:.0f} chunks)"

        ax.annotate(
            ann_label,
            xy=(chunks, f1),
            xytext=(chunks + dx * 10, f1 + dy),
            fontsize=8.5,
            fontweight="bold" if is_sft else "normal",
            color="#222222",
            ha="left",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="#CCCCCC",
                alpha=0.85,
                linewidth=0.8,
            ),
            arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.8),
        )

    # ── axes & labels ─────────────────────────────────────────────────────────
    ax.set_xlabel("Avg Chunks Read (Token Budget)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_ylabel("Token F1 (official SQuAD/HotpotQA)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_title(
        "Budget–Accuracy Pareto Frontier\nToken F1 vs Chunks Read",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(-0.05, 0.85)
    ax.set_xticks(range(0, 13, 2))
    ax.set_yticks(np.arange(0.0, 0.9, 0.1))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y * 100:.0f}%"))

    ax.grid(color="#DDDDDD", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    # ── footnote ──────────────────────────────────────────────────────────────
    ax.text(
        0.01, 0.02,
        "* Baseline F1 values are expected estimates from BASELINE_IMPLEMENTATION_COMPLETE.txt\n"
        "  (no LLM inference results available). SFT F1 is empirically computed.",
        transform=ax.transAxes,
        fontsize=7,
        color="#666666",
        va="bottom",
        style="italic",
    )

    # ── legend ────────────────────────────────────────────────────────────────
    handles, labels = ax.get_legend_handles_labels()
    pareto_idx = labels.index("Pareto Frontier") if "Pareto Frontier" in labels else None
    if pareto_idx is not None:
        handles = [handles[pareto_idx]] + [h for i, h in enumerate(handles) if i != pareto_idx]
        labels  = [labels[pareto_idx]]  + [l for i, l in enumerate(labels)  if i != pareto_idx]

    ax.legend(
        handles, labels,
        loc="lower right",
        fontsize=9,
        framealpha=0.9,
        edgecolor="#CCCCCC",
        handletextpad=0.5,
    )

    # ── save ──────────────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved: {output_path}")
    plt.close()


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Evaluation file not found: {EVAL_PATH}")

    sft_f1, sft_chunks = load_sft_metrics(EVAL_PATH)

    models = BASELINES + [
        ("SFT Active Reader", sft_f1, sft_chunks, "#FFD700", "*", 600, 5),
    ]

    # ── print report ──────────────────────────────────────────────────────────
    print("=" * 58)
    print("  Pareto Plot — Token F1 vs Avg Chunks Read")
    print("=" * 58)
    print(f"  {'Model':<22}  {'Token F1':>9}  {'Avg Chunks':>10}  {'Source'}")
    print(f"  {'-'*22}  {'-'*9}  {'-'*10}  {'-'*10}")
    for label, f1, chunks, *_ in models:
        src = "empirical" if label == "SFT Active Reader" else "expected"
        print(f"  {label:<22}  {f1 * 100:>8.2f}%  {chunks:>10.2f}  {src}")
    print("=" * 58)

    # Relative gains of SFT vs baselines (at same K=2 budget)
    print("\n  SFT Active Reader vs same-budget baselines (K=2):")
    for label, f1, chunks, *_ in BASELINES:
        if chunks == 2.0:
            delta = (sft_f1 - f1) * 100
            print(f"    vs {label:<20}: {delta:+.2f} pp F1")
    print(f"\n  vs Full Context (+{10.45 - sft_chunks:.1f} extra chunks): "
          f"{(sft_f1 - 0.65) * 100:+.2f} pp F1  ← budget saving at ~same quality")

    make_plot(models, OUT_PATH)


if __name__ == "__main__":
    main()
