#!/usr/bin/env python3
"""
plot_sft_pareto.py

Publication-quality Pareto plot comparing baselines against the SFT Active Reader.

Models:
  - Random Agent        (Accuracy  ~0%, Avg Chunks: 2)
  - Standard BM25 RAG   (Accuracy ~45%, Avg Chunks: 2)
  - Full Context        (Accuracy ~75%, Avg Chunks: 10.45)
  - SFT Active Reader   (Accuracy  70%, Avg Chunks: 2)   ← gold star

Output:
  results/publication_pareto_v1.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

# ── data ──────────────────────────────────────────────────────────────────────

MODELS = [
    # (label,              accuracy, avg_chunks, color,      marker, size,  zorder)
    ("Random Agent",       0.00,     2.0,        "#e74c3c",  "o",    120,   3),
    ("BM25 RAG",           0.45,     2.0,        "#3498db",  "s",    130,   3),
    ("Full Context",       0.75,     10.45,      "#2ecc71",  "^",    160,   3),
    ("SFT Active Reader",  0.70,     2.0,        "#FFD700",  "*",    600,   5),
]

OUTPUT_PATH = Path(__file__).parent / "results" / "publication_pareto_v1.png"

# ── pareto frontier ───────────────────────────────────────────────────────────

def pareto_frontier(models):
    """
    Return the Pareto-optimal (chunks, accuracy) points sorted by chunks.

    A point dominates another if it achieves ≥ accuracy with ≤ chunks,
    with at least one strict inequality.  We compute the upper-left frontier:
    lowest token budget for each accuracy level, or equivalently, highest
    accuracy at each budget.
    """
    pts = sorted([(acc, chunks) for _, acc, chunks, *_ in models], key=lambda p: p[1])
    frontier = []
    best_acc = -1.0
    for acc, chunks in pts:
        if acc > best_acc:
            best_acc = acc
            frontier.append((chunks, acc))
    return frontier


# ── plot ──────────────────────────────────────────────────────────────────────

def make_plot(models, output_path: Path):
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    # ── Pareto frontier ───────────────────────────────────────────────────────
    frontier = pareto_frontier(models)
    if len(frontier) >= 2:
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        # Extend line slightly beyond last point for visual clarity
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
        "Random Agent":       (-0.15, -0.055),
        "BM25 RAG":           (-0.15,  0.025),
        "Full Context":       ( 0.25, -0.015),
        "SFT Active Reader":  (-0.15,  0.030),
    }

    for label, acc, chunks, color, marker, size, zorder in models:
        is_sft = label == "SFT Active Reader"

        # Outer glow for SFT star
        if is_sft:
            ax.scatter(
                chunks, acc,
                s=size * 1.6,
                color="#FFA500",
                marker=marker,
                alpha=0.25,
                zorder=zorder - 1,
            )

        ax.scatter(
            chunks, acc,
            s=size,
            color=color,
            marker=marker,
            edgecolors="black" if not is_sft else "#8B6914",
            linewidths=1.5 if not is_sft else 2.0,
            zorder=zorder,
            label=label,
        )

        # Annotation label
        dx, dy = label_offsets.get(label, (0.15, 0.015))
        text = ax.annotate(
            f"{label}\n({acc*100:.0f}%, {chunks:.0f} chunks)",
            xy=(chunks, acc),
            xytext=(chunks + dx * 10, acc + dy),
            fontsize=9,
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
            arrowprops=dict(
                arrowstyle="-",
                color="#AAAAAA",
                lw=0.8,
            ),
        )

    # ── axes & labels ─────────────────────────────────────────────────────────
    ax.set_xlabel("Token Budget (Chunks Read)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_ylabel("Accuracy / F1", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_title(
        "Budget–Accuracy Pareto Frontier\nBaselines vs. SFT Active Reader",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(-0.08, 0.95)
    ax.set_xticks(range(0, 13, 2))
    ax.set_yticks(np.arange(0.0, 1.0, 0.1))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y*100:.0f}%"))

    ax.grid(color="#DDDDDD", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    # ── legend ────────────────────────────────────────────────────────────────
    handles, labels = ax.get_legend_handles_labels()
    # Put Pareto Frontier first in legend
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


if __name__ == "__main__":
    make_plot(MODELS, OUTPUT_PATH)
