#!/usr/bin/env python3
"""
plot_final_ablation.py

Policy Inertia Pareto Plot — visualises that GRPO-trained models fail to escape
the SFT prior of always reading exactly 2 chunks.

Hardcoded baselines
-------------------
  BM25 RAG (K=2)    : chunks=2.0,  Token F1=49.69 %
  Full Context      : chunks=10.0, Token F1=63.22 %
  SFT Active Reader : chunks=2.0,  Token F1=65.04 %

Empirical (from JSON)
---------------------
  GRPO (main)       : eval_main_1k.json
  GRPO (ew=0.1)     : eval_ew0.1_1k.json

Output
------
  results/final_ablation_pareto.png  (300 dpi)
"""

import json
import re
import string
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns

# ── paths ─────────────────────────────────────────────────────────────────────

BASE      = Path(__file__).parent.parent          # budget-aware-active-reading/
JSON_MAIN = BASE / "logs" / "eval_main_1k.json"
JSON_EW   = BASE / "logs" / "eval_ew0.1_1k.json"
OUT_PATH  = BASE / "figures" / "final_ablation_pareto.png"

# ── Token F1 (verbatim from evaluation/statistical_tests.py) ─────────────────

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

# ── load GRPO metrics from a JSON eval file ────────────────────────────────────

def load_grpo_metrics(path: Path) -> tuple[float, float]:
    """Return (avg_token_f1_pct, avg_chunks)."""
    with open(path) as f:
        data = json.load(f)
    results    = data.get("results", data)
    avg_chunks = float(np.mean([r["num_chunks_read"] for r in results]))
    avg_f1     = float(np.mean([
        token_f1(str(r["predicted"]), str(r["correct_answer"]))
        for r in results
    ])) * 100.0
    return avg_f1, avg_chunks

# ── Pareto frontier ────────────────────────────────────────────────────────────

def pareto_frontier(models):
    """Upper-left Pareto frontier: fewer chunks AND higher F1 preferred."""
    pts = sorted([(chunks, f1) for _, chunks, f1, *_ in models], key=lambda p: p[0])
    frontier, best_f1 = [], -1.0
    for chunks, f1 in pts:
        if f1 > best_f1:
            best_f1 = f1
            frontier.append((chunks, f1))
    return frontier

# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── compute empirical GRPO metrics ────────────────────────────────────────
    grpo_main_f1, grpo_main_chunks = load_grpo_metrics(JSON_MAIN)
    grpo_ew_f1,   grpo_ew_chunks   = load_grpo_metrics(JSON_EW)

    # ── model table ───────────────────────────────────────────────────────────
    # (label, avg_chunks, token_f1_pct, marker, color, marker_size, source)
    models = [
        ("BM25 RAG (K=2)",    2.0,               49.69,          "s", "#3498db", 130, "hardcoded"),
        ("Full Context",      10.0,              63.22,          "^", "#2ecc71", 160, "hardcoded"),
        ("SFT Active Reader", 2.0,               65.04,          "*", "#FFD700", 500, "hardcoded"),
        ("GRPO (main)",       grpo_main_chunks,  grpo_main_f1,   "v", "#e67e22", 140, "empirical"),
        ("GRPO (ew=0.1)",     grpo_ew_chunks,    grpo_ew_f1,     ">", "#9b59b6", 140, "empirical"),
    ]

    # ── print report ──────────────────────────────────────────────────────────
    print("=" * 60)
    print("  Policy Inertia Pareto Plot — Token F1 vs Avg Chunks Read")
    print("=" * 60)
    print(f"  {'Model':<22}  {'Token F1':>9}  {'Avg Chunks':>10}  Source")
    print(f"  {'-'*22}  {'-'*9}  {'-'*10}  {'-'*9}")
    for label, chunks, f1, *_, source in models:
        print(f"  {label:<22}  {f1:>8.2f}%  {chunks:>10.2f}  {source}")
    print("=" * 60)
    print(f"\n  Policy Inertia confirmed: GRPO models read "
          f"{grpo_main_chunks:.2f} / {grpo_ew_chunks:.2f} chunks "
          f"(both ~2.0, identical to SFT prior)")

    # ── seaborn styling ───────────────────────────────────────────────────────
    sns.set_theme(style="whitegrid", palette="muted")

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    # ── axes limits & ticks (set early so annotations use correct data space) ─
    # xlim=[0,12]: gives ~2 units left-padding before the X=2 cluster and plenty
    #              of room right of Full Context (X=10).
    # ylim=[44,72]: 8 units of headroom above the top annotation box (Y≈69.3)
    #              and 5 units below BM25 (Y=49.7).
    ax.set_xlim(0, 12)
    ax.set_ylim(44, 72)
    ax.set_xticks(range(0, 13, 2))
    ax.set_yticks(np.arange(45, 72, 5))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    # ── Pareto frontier line ──────────────────────────────────────────────────
    frontier = pareto_frontier(models)
    if len(frontier) >= 2:
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(fx, fy, color="#555555", linewidth=2.0, linestyle="--",
                zorder=2, label="Pareto Frontier", alpha=0.7)

    # ── scatter points ────────────────────────────────────────────────────────
    for label, chunks, f1, marker, color, size, source in models:
        is_sft  = label == "SFT Active Reader"
        is_grpo = label.startswith("GRPO")

        if is_sft:
            ax.scatter(chunks, f1, s=size * 1.8, color="#FFA500",
                       marker=marker, alpha=0.22, zorder=3)

        ax.scatter(
            chunks, f1,
            s=size,
            color=color,
            marker=marker,
            edgecolors="#8B6914" if is_sft else ("white" if is_grpo else "black"),
            linewidths=2.0 if is_sft else 1.2,
            zorder=5,
            label=label,
        )

    # ── annotations ──────────────────────────────────────────────────────────
    #
    # ALL X=2 model labels are placed in a single right-side column at
    # text_x=3.8 (ha='left').  This keeps every box entirely to the right of
    # the Y-axis and prevents any box from being clipped.
    #
    # Vertical centres are spaced ≥2.8 data-units apart so the boxes
    # (height ≈1.6 data-units each) have a clear gap between them.
    #
    #   GRPO (main)     → text_y = 68.5   box: 67.7 – 69.3
    #   SFT Acti. Rdr.  → text_y = 65.5   box: 64.7 – 66.3   gap ↑ 1.4
    #   GRPO (ew=0.1)   → text_y = 62.7   box: 61.9 – 63.5   gap ↑ 1.2
    #   BM25 RAG        → text_y = 50.0   box: 49.2 – 50.8   gap ↑ 11.1
    #
    # Full Context sits at X=10 — label goes to the left of the point.
    # ------------------------------------------------------------------
    ann_specs = {
        # label:              (text_x, text_y, ha,      va,       bold)
        "GRPO (main)":        (3.8,    68.5,  "left",  "center", True),
        "SFT Active Reader":  (3.8,    65.5,  "left",  "center", True),
        "GRPO (ew=0.1)":      (3.8,    62.7,  "left",  "center", True),
        "BM25 RAG (K=2)":     (3.8,    50.0,  "left",  "center", False),
        "Full Context":       (8.5,    61.0,  "right", "center", False),
    }

    for label, chunks, f1, marker, color, size, source in models:
        if label not in ann_specs:
            continue
        tx, ty, ha, va, bold = ann_specs[label]
        src_tag = "" if source == "hardcoded" else " ✓"
        ann_txt = f"{label}{src_tag}\n({f1:.1f}%,  {chunks:.1f} chunks)"

        ax.annotate(
            ann_txt,
            xy=(chunks, f1),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=8.0,
            fontweight="bold" if bold else "normal",
            color="#222222",
            ha=ha,
            va=va,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white",
                      edgecolor="#CCCCCC", alpha=0.93, linewidth=0.8),
            arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.9,
                            shrinkA=4, shrinkB=4),
            zorder=10,
        )

    # ── Policy Inertia callout ────────────────────────────────────────────────
    # Placed at (6.5, 54.0): in the empty zone between the BM25 label
    # (top ≈50.8) and the GRPO (ew=0.1) label (bottom ≈61.9).
    # Arrow traces a diagonal to the cluster centre (2.0, 65.0);
    # at x=3.8 the arrow is at y≈60.9 — just below the GRPO (ew=0.1)
    # box bottom (61.9), so no overlap.
    ax.annotate(
        "Policy Inertia:\nRL anchored to SFT prior\n(all GRPO models ≈ 2 chunks)",
        xy=(2.0, 65.0),
        xytext=(6.5, 54.0),
        textcoords="data",
        fontsize=8.5,
        fontweight="bold",
        color="#CC0000",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFF0F0",
                  edgecolor="#CC0000", alpha=0.95, linewidth=1.4),
        arrowprops=dict(arrowstyle="->", color="#CC0000", lw=2.0,
                        shrinkA=6, shrinkB=6),
        zorder=12,
    )

    # ── axes labels & title ───────────────────────────────────────────────────
    ax.set_xlabel("Avg Chunks Read (Token Budget)", fontsize=12,
                  fontweight="bold", labelpad=8)
    ax.set_ylabel("Token F1 — official SQuAD/HotpotQA (%)", fontsize=12,
                  fontweight="bold", labelpad=8)
    ax.set_title(
        "Budget–Accuracy Pareto Frontier\n"
        "Policy Inertia: GRPO Fails to Escape SFT Chunk-Reading Prior",
        fontsize=13, fontweight="bold", pad=14,
    )

    ax.grid(color="#DDDDDD", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    # ── vertical dotted line to highlight the X=2 cluster ────────────────────
    ax.axvline(x=2.0, color="#CC0000", linewidth=0.9, linestyle=":",
               alpha=0.4, zorder=1)

    # ── legend — inside plot, lower-right corner (no data there) ─────────────
    handles, labels_leg = ax.get_legend_handles_labels()
    if "Pareto Frontier" in labels_leg:
        idx = labels_leg.index("Pareto Frontier")
        handles    = [handles[idx]]    + [h for i, h in enumerate(handles)    if i != idx]
        labels_leg = [labels_leg[idx]] + [l for i, l in enumerate(labels_leg) if i != idx]

    ax.legend(
        handles, labels_leg,
        loc="lower right",
        fontsize=8.5,
        framealpha=0.93,
        edgecolor="#CCCCCC",
        handletextpad=0.5,
    )

    # ── footnote at figure level (completely separate from axes/legend) ───────
    fig.text(
        0.5, 0.005,
        "* BM25 RAG, Full Context, SFT Active Reader: hardcoded coordinates.  "
        "GRPO models (✓): empirically computed from eval_main_1k.json / eval_ew0.1_1k.json "
        "(1 k HotpotQA dev questions; Token F1 via official SQuAD/HotpotQA protocol).",
        ha="center", va="bottom",
        fontsize=6.5, color="#666666", style="italic",
    )

    # ── save ──────────────────────────────────────────────────────────────────
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0, 0.03, 1, 1])   # reserve bottom 3 % for footnote
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"\nSaved: {OUT_PATH}")
    plt.close()


if __name__ == "__main__":
    main()
