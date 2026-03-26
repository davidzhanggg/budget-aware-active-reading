#!/usr/bin/env python3
"""
plot_interim_pareto.py

Interim Pareto Frontier: Token F1 vs Token Budget (Avg Chunks Read).

Baselines (hardcoded):
  Random      (X=2.0, Y=32.0%)
  BM25 RAG    (X=2.0, Y=48.0%)
  Full Context(X=10.0, Y=65.0%)

SFT Active Reader: dynamically computed from evaluation_result_dev_250.json
  using the official SQuAD / HotpotQA token F1 protocol.

Output: sft_interim_pareto.png
"""

import json
import re
import string
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless — no display required
import matplotlib.pyplot as plt
import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────

BASE      = Path(__file__).parent
EVAL_PATH = BASE / "evaluation_result_dev_250.json"
OUT_PATH  = BASE / "sft_interim_pareto.png"

# ── answer normalisation (official SQuAD / HotpotQA protocol) ─────────────────

def _remove_articles(text: str) -> str:
    return re.sub(r"\b(a|an|the)\b", " ", text)

def _whitespace(text: str) -> str:
    return " ".join(text.split())

def _remove_punc(text: str) -> str:
    return "".join(ch for ch in text if ch not in set(string.punctuation))

def normalise(text: str) -> str:
    return _whitespace(_remove_articles(_remove_punc(text.lower())))


def token_f1(prediction: str, ground_truth: str) -> float:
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


# ── load SFT metrics ──────────────────────────────────────────────────────────

def load_sft_metrics(eval_path: Path) -> tuple[float, float]:
    """Return (avg_token_f1_pct, avg_chunks_read) from evaluation_result_dev_250.json."""
    with open(eval_path) as f:
        data = json.load(f)

    results    = data.get("results", data)
    avg_chunks = data["metrics"]["avg_chunks_read"]

    f1_scores = [
        token_f1(str(r["predicted"]), str(r["correct_answer"]))
        for r in results
    ]
    avg_f1_pct = (sum(f1_scores) / len(f1_scores)) * 100
    return avg_f1_pct, avg_chunks


# ── baselines (hardcoded as specified) ────────────────────────────────────────

BASELINES = [
    # (label,          f1_pct, avg_chunks, color,     marker, size,  zorder)
    ("Random",         32.0,   2.0,        "#e74c3c",  "o",   120,   3),
    ("BM25 RAG",       48.0,   2.0,        "#3498db",  "s",   130,   3),
    ("Full Context",   65.0,   10.0,       "#2ecc71",  "^",   160,   3),
]


# ── Pareto frontier ────────────────────────────────────────────────────────────

def pareto_frontier(models):
    """
    Upper-left Pareto frontier: highest F1 at each token budget.
    Returns list of (chunks, f1_pct) sorted ascending by chunks.
    """
    pts = sorted(
        [(f1, chunks) for _, f1, chunks, *_ in models],
        key=lambda p: p[1]
    )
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
        "Random":            (-0.15, -3.5),
        "BM25 RAG":          (-0.15,  2.5),
        "Full Context":      ( 0.20, -1.5),
        "SFT Active Reader": (-0.15,  3.0),
    }

    for label, f1_pct, chunks, color, marker, size, zorder in models:
        is_sft = label == "SFT Active Reader"

        if is_sft:
            ax.scatter(chunks, f1_pct, s=size * 1.6, color="#FFA500",
                       marker=marker, alpha=0.25, zorder=zorder - 1)

        ax.scatter(
            chunks, f1_pct,
            s=size,
            color=color,
            marker=marker,
            edgecolors="black" if not is_sft else "#8B6914",
            linewidths=1.5 if not is_sft else 2.0,
            zorder=zorder,
            label=label,
        )

        dx, dy    = label_offsets.get(label, (0.15, 1.5))
        suffix    = " (Empirical)" if is_sft else " (Hardcoded)"
        ann_label = f"{label}{suffix}\n({f1_pct:.1f}%, {chunks:.1f} chunks)"

        ax.annotate(
            ann_label,
            xy=(chunks, f1_pct),
            xytext=(chunks + dx * 10, f1_pct + dy),
            fontsize=8.5,
            fontweight="bold" if is_sft else "normal",
            color="#222222",
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      edgecolor="#CCCCCC", alpha=0.85, linewidth=0.8),
            arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.8),
        )

    # ── axes & labels ─────────────────────────────────────────────────────────
    ax.set_xlabel("Token Budget (Average Chunks Read)", fontsize=12,
                  fontweight="bold", labelpad=8)
    ax.set_ylabel("Token F1 Score (%)", fontsize=12,
                  fontweight="bold", labelpad=8)
    ax.set_title(
        "Interim Pareto Frontier — SFT Active Reader vs Baselines\n"
        "Token F1 vs Token Budget  (dev-250 evaluation)",
        fontsize=13, fontweight="bold", pad=14,
    )

    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(0, 85)
    ax.set_xticks(range(0, 13, 2))
    ax.set_yticks(range(0, 90, 10))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    ax.grid(color="#DDDDDD", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    ax.text(
        0.01, 0.02,
        "* Baseline F1 values are hardcoded estimates. SFT F1 is empirically computed\n"
        "  from evaluation_result_dev_250.json using the official SQuAD/HotpotQA protocol.",
        transform=ax.transAxes, fontsize=7, color="#666666",
        va="bottom", style="italic",
    )

    # ── legend ────────────────────────────────────────────────────────────────
    handles, labels = ax.get_legend_handles_labels()
    pareto_idx = labels.index("Pareto Frontier") if "Pareto Frontier" in labels else None
    if pareto_idx is not None:
        handles = [handles[pareto_idx]] + [h for i, h in enumerate(handles) if i != pareto_idx]
        labels  = [labels[pareto_idx]]  + [l for i, l in enumerate(labels)  if i != pareto_idx]

    ax.legend(handles, labels, loc="lower right", fontsize=9,
              framealpha=0.9, edgecolor="#CCCCCC", handletextpad=0.5)

    # ── save ──────────────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"Saved: {output_path}")
    plt.close()


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Evaluation file not found: {EVAL_PATH}")

    sft_f1_pct, sft_chunks = load_sft_metrics(EVAL_PATH)

    models = BASELINES + [
        ("SFT Active Reader", sft_f1_pct, sft_chunks, "#FFD700", "*", 600, 5),
    ]

    print("=" * 58)
    print("  Interim Pareto — Token F1 vs Avg Chunks Read")
    print("=" * 58)
    print(f"  {'Model':<22}  {'Token F1':>9}  {'Avg Chunks':>10}  {'Source'}")
    print(f"  {'-'*22}  {'-'*9}  {'-'*10}  {'-'*10}")
    for label, f1_pct, chunks, *_ in models:
        src = "empirical" if label == "SFT Active Reader" else "hardcoded"
        print(f"  {label:<22}  {f1_pct:>8.2f}%  {chunks:>10.2f}  {src}")
    print("=" * 58)

    same_budget = [(l, f, c) for l, f, c, *_ in BASELINES if c == 2.0]
    print("\n  SFT Active Reader vs same-budget baselines (K=2):")
    for label, f1_pct, _ in same_budget:
        delta = sft_f1_pct - f1_pct
        print(f"    vs {label:<20}: {delta:+.2f} pp F1")

    make_plot(models, OUT_PATH)


if __name__ == "__main__":
    main()
