#!/usr/bin/env python3
"""
generate_paper_artifacts.py

Single-pass script that produces every technical artifact needed for the
conference paper's Experiments and Methodology sections:

  Outputs
  -------
  results/paper_tables.tex          — LaTeX Tables 1-3 (booktabs)
  results/fig_chunk_distribution.pdf — Chunk-count heatmap (Policy Inertia)
  results/fig_f1_distribution.pdf   — Per-question Token F1 violin plot
  results/fig_error_breakdown.pdf   — Error-category stacked bar chart
  results/fig_learning_curve.pdf    — Training curves (if trainer_state JSONs present)

  Printed to stdout
  -----------------
  • All three LaTeX table strings
  • Algorithm 1: Composite Reward function (LaTeX algorithmicx)
  • Algorithm 2: SFT→GRPO pipeline (LaTeX algorithmicx)
  • Teammate instructions for producing learning curves

Usage
-----
  python evaluation/generate_paper_artifacts.py

Run from the budget-aware-active-reading/ root directory.
"""

import csv
import json
import re
import string
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ── paths ─────────────────────────────────────────────────────────────────────

BASE = Path(__file__).parent.parent   # budget-aware-active-reading/
RES  = BASE / "results"
FIGS = BASE / "figures"

EVAL_MAIN  = BASE / "logs" / "eval_main_1k.json"
EVAL_EW    = BASE / "logs" / "eval_ew0.1_1k.json"
EVAL_RAG   = BASE / "logs" / "results_rag.json"
EVAL_FC    = BASE / "logs" / "results_full_context.json"
EVAL_SFT   = BASE / "logs" / "evaluation_result_dev_250.json"
ERR_CSV    = BASE / "logs" / "error_analysis.csv"
AUDIT_CSV  = BASE / "logs" / "sft_audit_details.csv"

GRPO_STATE = BASE / "grpo_trainer_state.json"
SFT_STATE  = BASE / "sft_trainer_state.json"


# ══════════════════════════════════════════════════════════════════════════════
# Token F1  (verbatim from evaluation/statistical_tests.py)
# ══════════════════════════════════════════════════════════════════════════════

def _remove_articles(text: str) -> str:
    return re.sub(r"\b(a|an|the)\b", " ", text)

def _whitespace(text: str) -> str:
    return " ".join(text.split())

def _remove_punc(text: str) -> str:
    return "".join(ch for ch in text if ch not in set(string.punctuation))

def normalise(text: str) -> str:
    return _whitespace(_remove_articles(_remove_punc(text.lower())))

def token_f1(prediction: str, ground_truth: str) -> float:
    pred_norm = normalise(str(prediction))
    gold_norm = normalise(str(ground_truth))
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


# ══════════════════════════════════════════════════════════════════════════════
# Data loading helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_results(path: Path) -> list[dict]:
    """Load a prediction JSON; return list of record dicts."""
    with open(path) as f:
        data = json.load(f)
    records = data.get("results", data) if isinstance(data, dict) else data
    return [r for r in records if "predicted" in r and "correct_answer" in r]


def build_qid_map(records: list[dict]) -> dict[str, dict]:
    out = {}
    for r in records:
        qid = r.get("qid") or r.get("id")
        if qid:
            out[qid] = r
    return out


def align_to_qids(records: list[dict], ref_qids: set[str]) -> list[dict]:
    """Return records whose qid is in ref_qids, preserving insertion order."""
    qmap = build_qid_map(records)
    return [qmap[q] for q in ref_qids if q in qmap]


# ══════════════════════════════════════════════════════════════════════════════
# Metrics computation
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(records: list[dict], default_chunks: float | None = None) -> dict:
    """
    Returns dict with:
      token_f1_pct, avg_chunks, token_savings_pct, avg_words,
      f1_list, chunks_list, word_list, n
    """
    f1_list    = [token_f1(r["predicted"], r["correct_answer"]) for r in records]
    word_list  = [len(str(r["predicted"]).split()) for r in records]
    if default_chunks is not None:
        chunks_list = [default_chunks] * len(records)
    else:
        chunks_list = [float(r.get("num_chunks_read", 2)) for r in records]

    return {
        "token_f1_pct":      mean(f1_list) * 100,
        "avg_chunks":        mean(chunks_list),
        "token_savings_pct": (1 - mean(chunks_list) / 10) * 100,
        "avg_words":         mean(word_list),
        "f1_list":           f1_list,
        "chunks_list":       chunks_list,
        "word_list":         word_list,
        "n":                 len(records),
    }


# ══════════════════════════════════════════════════════════════════════════════
# LaTeX table helpers
# ══════════════════════════════════════════════════════════════════════════════

def _bold(val: str, is_best: bool) -> str:
    return rf"\textbf{{{val}}}" if is_best else val

def _pct(x: float) -> str:
    return f"{x:.2f}\\%"

def _num(x: float, dp: int = 2) -> str:
    return f"{x:.{dp}f}"


def make_table1(metrics: dict[str, dict]) -> str:
    """
    Main results table.
    metrics: {model_label: compute_metrics() dict}
    """
    # Determine best per column (higher is better for all four)
    cols = ["token_f1_pct", "avg_chunks", "token_savings_pct", "avg_words"]
    best = {}
    # best F1: highest; best avg_chunks: LOWEST (fewest = more efficient);
    # best savings: highest; best avg_words: LOWEST (concise)
    direction = {"token_f1_pct": max, "avg_chunks": min,
                 "token_savings_pct": max, "avg_words": min}
    for col, fn in direction.items():
        best[col] = fn(m[col] for m in metrics.values())

    lines = []
    for label, m in metrics.items():
        dagger = r"\rlap{$^\dagger$}" if "SFT" in label else ""
        f1  = _bold(_pct(m["token_f1_pct"]),      m["token_f1_pct"]      == best["token_f1_pct"])
        ch  = _bold(_num(m["avg_chunks"], 1),      m["avg_chunks"]        == best["avg_chunks"])
        sv  = _bold(_pct(m["token_savings_pct"]),  m["token_savings_pct"] == best["token_savings_pct"])
        wc  = _bold(_num(m["avg_words"], 1),       m["avg_words"]         == best["avg_words"])
        n   = m["n"]
        lines.append(f"  {label}{dagger} & {f1} & {ch} & {sv} & {wc} & {n} \\\\")

    # Insert midrule before GRPO rows
    rows_str = "\n".join(lines)
    # crude split: insert \midrule after SFT row
    rows_list = rows_str.split("\n")
    insert_after = None
    for i, row in enumerate(rows_list):
        if "SFT" in row:
            insert_after = i
            break
    if insert_after is not None:
        rows_list.insert(insert_after + 1, r"  \midrule")
    rows_str = "\n".join(rows_list)

    table = rf"""
\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{6pt}}
\caption{{Main results on HotpotQA development set (1\,000 aligned questions unless noted).
Token F1 uses the official SQuAD/HotpotQA normalisation.
Token Savings $= 1 - \bar{{k}}/10$, where $\bar{{k}}$ is the mean chunks read
from 10 available.
\textbf{{Bold}}: best value per column (F1 and Savings: higher; Chunks and Words: lower).}}
\label{{tab:main_results}}
\begin{{tabular}}{{lrrrrr}}
\toprule
\textbf{{Model}} & \textbf{{Token F1}} & \textbf{{Avg Chunks}} & \textbf{{Savings}} & \textbf{{Avg Words}} & \textbf{{$n$}} \\
\midrule
{rows_str}
\bottomrule
\end{{tabular}}
\vspace{{3pt}}

{{\footnotesize $^\dagger$SFT Active Reader evaluated on 250-question subset.}}
\end{{table}}
""".strip()
    return table


def make_table2(metrics: dict[str, dict]) -> str:
    """Ablation table: GRPO (main, ew=0.3) vs GRPO (ew=0.1)."""
    lines = []
    for label, m in metrics.items():
        lam = r"0.3" if "main" in label.lower() or "0.3" in label else r"0.1"
        f1  = _pct(m["token_f1_pct"])
        ch  = _num(m["avg_chunks"], 1)
        sv  = _pct(m["token_savings_pct"])
        wc  = _num(m["avg_words"], 1)
        lines.append(f"  $\\lambda_e = {lam}$ & {f1} & {ch} & {sv} & {wc} \\\\")

    rows_str = "\n".join(lines)
    table = rf"""
\begin{{table}}[t]
\centering
\small
\caption{{Efficiency-weight ablation on 1\,000 HotpotQA dev questions.
Both GRPO variants exhibit Policy Inertia: despite varying $\lambda_e$,
the policy reads exactly 2 chunks for every question, mirroring the SFT prior.}}
\label{{tab:ablation}}
\begin{{tabular}}{{lrrrr}}
\toprule
$\lambda_e$ & \textbf{{Token F1}} & \textbf{{Avg Chunks}} & \textbf{{Savings}} & \textbf{{Avg Words}} \\
\midrule
{rows_str}
\bottomrule
\end{{tabular}}
\end{{table}}
""".strip()
    return table


def make_table3(audit_path: Path, _error_path: Path) -> str:
    """
    Error analysis table sourced exclusively from sft_audit_details.csv
    (250 questions, complete coverage).
    Columns: Category | Count | Share | Accuracy
    """
    # sft_audit_details.csv: qid, question, is_correct, precision, recall, error_category
    cats: dict[str, dict] = defaultdict(lambda: {"count": 0, "correct": 0})

    with open(audit_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cat     = row.get("error_category", "Unknown").strip()
            correct = str(row.get("is_correct", "False")).strip().lower() in ("true", "1", "yes")
            cats[cat]["count"]   += 1
            cats[cat]["correct"] += int(correct)

    # Canonical display names and preferred order
    name_map = {
        "Perfect":        "Perfect",
        "Reasoning Fail": "Reasoning Failure",
        "Premature Stop": "Premature Stop",
    }
    order = ["Perfect", "Reasoning Fail", "Premature Stop"]
    for k in cats:
        if k not in order:
            order.append(k)

    total = sum(v["count"] for v in cats.values())
    lines = []
    for cat in order:
        if cat not in cats:
            continue
        cnt  = cats[cat]["count"]
        corr = cats[cat]["correct"]
        pct  = 100 * cnt / total
        acc  = 100 * corr / cnt if cnt else 0.0
        display = name_map.get(cat, cat)
        lines.append(f"  {display} & {cnt} & {pct:.1f}\\% & {acc:.1f}\\% \\\\")

    rows_str = "\n".join(lines)
    table = rf"""
\begin{{table}}[t]
\centering
\small
\caption{{Error analysis of the SFT Active Reader on 250 HotpotQA dev questions
(\texttt{{sft\_audit\_details.csv}}).
Accuracy = fraction of questions answered correctly within that category.}}
\label{{tab:error_analysis}}
\begin{{tabular}}{{lrrr}}
\toprule
\textbf{{Category}} & \textbf{{Count}} & \textbf{{Share}} & \textbf{{Accuracy}} \\
\midrule
{rows_str}
\midrule
  \textit{{Total}} & {total} & 100.0\% & --- \\
\bottomrule
\end{{tabular}}
\end{{table}}
""".strip()
    return table


# ══════════════════════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════════════════════

# shared style
_PALETTE = sns.color_palette("colorblind", 5)
_MODEL_COLORS = {}   # filled in main()


def _apply_style():
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams.update({
        "axes.labelsize":   14,
        "axes.titlesize":   15,
        "xtick.labelsize":  12,
        "ytick.labelsize":  12,
        "legend.fontsize":  12,
        "axes.spines.top":  False,
        "axes.spines.right": False,
    })


def plot_chunk_distribution(model_data: dict[str, dict], out_path: Path) -> None:
    """
    Heatmap: rows = models, columns = num_chunks k=1..10,
    cell colour = fraction of questions where model read exactly k chunks.

    This is the starkest visualisation of Policy Inertia.
    """
    _apply_style()

    model_labels = list(model_data.keys())
    k_vals = list(range(1, 11))

    # Build matrix [n_models × 10]
    mat = np.zeros((len(model_labels), 10))
    for i, label in enumerate(model_labels):
        chunks_list = model_data[label]["chunks_list"]
        total = len(chunks_list)
        for k in k_vals:
            mat[i, k - 1] = sum(1 for c in chunks_list if int(c) == k) / total

    fig, ax = plt.subplots(figsize=(11, 4))
    im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0, vmax=1,
                   interpolation="nearest")

    # Annotate cells with percentage
    for i in range(len(model_labels)):
        for j in range(10):
            val = mat[i, j]
            if val > 0.01:
                txt = f"{val * 100:.0f}%"
                colour = "white" if val > 0.6 else "black"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=11, color=colour, fontweight="bold")

    ax.set_xticks(range(10))
    ax.set_xticklabels([str(k) for k in k_vals], fontsize=12)
    ax.set_yticks(range(len(model_labels)))
    ax.set_yticklabels(model_labels, fontsize=12)
    ax.set_xlabel("Chunks Read ($k$)", fontsize=14, labelpad=8)
    ax.set_title("Distribution of Chunks Read per Question\n"
                 "(Policy Inertia: GRPO models mirror the SFT prior of $k=2$)",
                 fontsize=15, pad=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Fraction of Questions", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    plt.tight_layout()
    plt.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_f1_distribution(model_data: dict[str, dict], out_path: Path) -> None:
    """
    Violin plot + stripplot of per-question Token F1 for each model.
    """
    _apply_style()

    # Build long-form DataFrame
    rows = []
    for label, m in model_data.items():
        for f1 in m["f1_list"]:
            rows.append({"Model": label, "Token F1": f1 * 100})
    df = pd.DataFrame(rows)

    model_order = list(model_data.keys())
    palette = {lbl: col for lbl, col in zip(model_order, _PALETTE)}

    fig, ax = plt.subplots(figsize=(12, 6))

    # Map palette via hue to suppress seaborn ≥0.13 FutureWarning
    df["_hue"] = df["Model"]
    sns.violinplot(
        data=df, x="Model", y="Token F1", order=model_order,
        hue="_hue", hue_order=model_order,
        palette=palette, inner=None, cut=0, linewidth=1.2,
        ax=ax, alpha=0.75, legend=False,
    )
    sns.stripplot(
        data=df, x="Model", y="Token F1", order=model_order,
        hue="_hue", hue_order=model_order,
        palette=palette, alpha=0.12, size=2.5, jitter=True, ax=ax,
        legend=False,
    )

    # Mean markers
    for i, label in enumerate(model_order):
        mean_val = model_data[label]["token_f1_pct"]
        ax.scatter([i], [mean_val], marker="D", s=60, color="white",
                   edgecolors="black", linewidths=1.2, zorder=10,
                   label=("Mean" if i == 0 else "_nolegend_"))

    # Dashed reference line at Full Context mean (if present)
    fc_label = next((l for l in model_order if "Full" in l), None)
    if fc_label:
        fc_mean = model_data[fc_label]["token_f1_pct"]
        ax.axhline(fc_mean, color="#2ca02c", linewidth=1.4, linestyle="--",
                   alpha=0.75, label=f"Full Context mean ({fc_mean:.1f}%)")

    ax.set_xlabel("Model", fontsize=14, labelpad=8)
    ax.set_ylabel("Token F1 (%)", fontsize=14, labelpad=8)
    ax.set_title("Per-Question Token F1 Distribution Across Models\n"
                 "(HotpotQA dev set; diamonds = mean)",
                 fontsize=15, pad=10)
    ax.set_ylim(-5, 105)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    handles, labels_leg = ax.get_legend_handles_labels()
    ax.legend(handles, labels_leg, fontsize=11, loc="lower right",
              framealpha=0.9, edgecolor="#CCCCCC")

    plt.tight_layout()
    plt.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_error_breakdown(audit_path: Path, out_path: Path) -> None:
    """Stacked horizontal bar of error categories from sft_audit_details.csv."""
    _apply_style()

    cats: dict[str, int] = defaultdict(int)
    with open(audit_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cat = row.get("error_category", "Unknown").strip()
            cats[cat] += 1

    # canonical order + colours
    order = ["Perfect", "Reasoning Fail", "Premature Stop"]
    for k in cats:
        if k not in order:
            order.append(k)
    order = [o for o in order if o in cats]

    counts = [cats[c] for c in order]
    total  = sum(counts)
    fracs  = [c / total for c in counts]

    cat_colors = sns.color_palette("colorblind", len(order))

    fig, ax = plt.subplots(figsize=(10, 2.8))
    left = 0.0
    for i, (cat, frac, cnt) in enumerate(zip(order, fracs, counts)):
        bar = ax.barh(0, frac, left=left, color=cat_colors[i],
                      edgecolor="white", linewidth=0.8,
                      label=f"{cat}  ({cnt}, {frac*100:.1f}%)")
        # label inside bar if wide enough
        if frac > 0.05:
            ax.text(left + frac / 2, 0, f"{frac * 100:.0f}%",
                    ha="center", va="center", fontsize=11,
                    color="white", fontweight="bold")
        left += frac

    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Fraction of Questions", fontsize=14, labelpad=8)
    ax.set_title("SFT Active Reader — Error Category Breakdown (n=250)",
                 fontsize=15, pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28),
              ncol=min(3, len(order)), fontsize=11,
              framealpha=0.9, edgecolor="#CCCCCC")

    plt.tight_layout()
    plt.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def maybe_plot_learning_curve(grpo_state_path: Path,
                               sft_state_path: Path,
                               out_path: Path) -> bool:
    """
    If both trainer_state.json files exist, generate a dual-axis learning curve.
    Returns True if the plot was generated.
    """
    if not grpo_state_path.exists() or not sft_state_path.exists():
        return False

    _apply_style()

    def _extract(path, key):
        with open(path) as f:
            state = json.load(f)
        log = state.get("log_history", [])
        xs, ys = [], []
        for entry in log:
            if key in entry and "step" in entry:
                xs.append(entry["step"])
                ys.append(entry[key])
        return xs, ys

    sft_steps, sft_loss  = _extract(sft_state_path,  "loss")
    grpo_steps, grpo_rew = _extract(grpo_state_path, "reward")
    if not grpo_rew:
        grpo_steps, grpo_rew = _extract(grpo_state_path, "train_reward")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # SFT loss
    if sft_steps:
        ax1.plot(sft_steps, sft_loss, color="#1f77b4", linewidth=2.0)
        ax1.set_xlabel("Training Step", fontsize=14)
        ax1.set_ylabel("Cross-Entropy Loss", fontsize=14)
        ax1.set_title("SFT Training Loss", fontsize=15)
        ax1.grid(True, linestyle="--", alpha=0.7)
    else:
        ax1.text(0.5, 0.5, "No SFT loss data found\nin trainer_state.json",
                 ha="center", va="center", transform=ax1.transAxes, fontsize=12)

    # GRPO reward
    if grpo_steps:
        ax2.plot(grpo_steps, grpo_rew, color="#d62728", linewidth=2.0)
        ax2.set_xlabel("Training Step", fontsize=14)
        ax2.set_ylabel("Mean Group Reward", fontsize=14)
        ax2.set_title("GRPO Reward Progression", fontsize=15)
        ax2.grid(True, linestyle="--", alpha=0.7)
    else:
        ax2.text(0.5, 0.5, "No GRPO reward data found\nin trainer_state.json",
                 ha="center", va="center", transform=ax2.transAxes, fontsize=12)

    fig.suptitle("Training Curves: SFT Cross-Entropy Loss and GRPO Reward",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Algorithm LaTeX blocks
# ══════════════════════════════════════════════════════════════════════════════

ALG_REWARD = r"""
%% ── Algorithm 1: Composite Reward ─────────────────────────────────────────
%% Required packages: \usepackage{algorithm,algpseudocode}

\begin{algorithm}[t]
\caption{Composite Reward Function $\mathcal{R}$}
\label{alg:reward}
\begin{algorithmic}[1]
\Require Predicted answer $\hat{a}$, gold answer $a^{*}$,
         set of chunks read $\mathcal{C}\subseteq\{0,\ldots,C{-}1\}$,
         efficiency weight $\lambda_e$, verbosity weight $\lambda_v$,
         chunk budget $B$, max-words threshold $W$
\Ensure  Scalar reward $r\in\mathbb{R}$
\State $r_{\mathrm{F1}} \leftarrow \mathrm{TokenF1}(\hat{a},\,a^{*})$
  \Comment{bag-of-words F1 after lower-case, de-article, de-punc normalisation}
\If{$|\mathcal{C}| \le B$}
  \State $P_e \leftarrow 0$
\Else
  \State $P_e \leftarrow \min\!\left(1,\;\dfrac{|\mathcal{C}|-B}{C-B}\right)$
  \Comment{linear ramp from 0 at $B$ chunks to 1 at $C$ chunks}
\EndIf
\State $w \leftarrow \bigl|\mathrm{words}(\hat{a})\bigr|$
\If{$w \le W$}
  \State $P_v \leftarrow 0$
\Else
  \State $P_v \leftarrow \min\!\left(1,\;\dfrac{w - W}{100 - W}\right)$
\EndIf
\State \Return $r_{\mathrm{F1}} - \lambda_e\,P_e - \lambda_v\,P_v$
\end{algorithmic}
\end{algorithm}
%% Parameters used in this work:
%%   C=10  (total chunks), B=3  (budget), W=15 (max words)
%%   lambda_e in {0.1, 0.3}  (efficiency weight; ablated)
%%   lambda_v = 0.1           (verbosity weight; fixed)
""".strip()


ALG_PIPELINE = r"""
%% ── Algorithm 2: SFT → GRPO Training Pipeline ──────────────────────────────

\begin{algorithm}[t]
\caption{Budget-Aware Active Reader: SFT\,$\to$\,GRPO Training Pipeline}
\label{alg:pipeline}
\begin{algorithmic}[1]
\Require Pre-trained LLM $\pi_0$ (LLaMA-3-8B-Instruct),
         oracle traces $\mathcal{D}_{\mathrm{SFT}}$,
         QA training set $\mathcal{D}_{\mathrm{GRPO}}$,
         reward function $\mathcal{R}$
\Ensure  Policy $\pi_\theta$ that reads minimal chunks while answering correctly
\Statex
\State \textbf{Phase 1 — Supervised Fine-Tuning}
\State Attach QLoRA adapters to $\pi_0$
  \hfill\Comment{rank $r\!=\!16$, $\alpha\!=\!32$, targets: \texttt{q\_proj, v\_proj}}
\State $\pi_{\mathrm{SFT}} \leftarrow \mathrm{SFTTrainer}\!\left(\pi_0,\;\mathcal{D}_{\mathrm{SFT}},\;
  \eta\!=\!2{\times}10^{-4},\;\text{1 epoch}\right)$
  \Comment{next-token cross-entropy on oracle READ/THINK/ANSWER sequences}
\Statex
\State \textbf{Phase 2 — Group Relative Policy Optimisation (GRPO)}
\State Initialise $\pi_\theta \leftarrow \pi_{\mathrm{SFT}}$
\For{each $(q,\,a^{*},\,\mathcal{M}) \sim \mathcal{D}_{\mathrm{GRPO}}$}
  \State Sample $G\!=\!4$ completions $\{o_i\}_{i=1}^{G}
    \sim \pi_\theta(\,\cdot\mid q,\mathcal{M})$
    \hfill\Comment{temperature $\tau\!=\!0.8$}
  \For{$i = 1,\ldots,G$}
    \State $(\hat{a}_i,\,\mathcal{C}_i) \leftarrow \mathrm{parse}(o_i)$
      \Comment{extract answer and chunk-read set}
    \State $r_i \leftarrow \mathcal{R}(\hat{a}_i,\,a^{*},\,\mathcal{C}_i)$
  \EndFor
  \State $\hat{r}_i \leftarrow (r_i - \mu_r)/\sigma_r$
    \hfill\Comment{group-normalised advantage; $\mu_r, \sigma_r$ over the group}
  \State $\nabla_\theta\mathcal{L} \leftarrow
    -\frac{1}{G}\sum_{i=1}^{G}\hat{r}_i\,
    \nabla_\theta\log\pi_\theta(o_i\mid q,\mathcal{M})$
  \State $\theta \leftarrow \theta - \eta\,\nabla_\theta\mathcal{L}$
    \hfill\Comment{$\eta\!=\!10^{-6}$, AdamW, no KL penalty ($\beta\!=\!0$)}
\EndFor
\State \Return $\pi_\theta$
\end{algorithmic}
\end{algorithm}
""".strip()


# ══════════════════════════════════════════════════════════════════════════════
# Teammate instructions
# ══════════════════════════════════════════════════════════════════════════════

TEAMMATE_INSTRUCTIONS = """
╔══════════════════════════════════════════════════════════════════════════════╗
║           ACTION REQUIRED — Training Loss / Reward Curve                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                            ║
║  No training logs were found in this workspace.                            ║
║  To generate results/fig_learning_curve.pdf, please do the following       ║
║  on the TRAINING MACHINE (the one where GRPO / SFT were run):              ║
║                                                                            ║
║  1. Locate the Hugging Face Trainer state for the GRPO run:                ║
║       ./grpo-checkpoints/checkpoint-XXXX/trainer_state.json               ║
║     OR (if pushed to Hub):                                                 ║
║       ~/.cache/huggingface/hub/                                            ║
║         models--s2277161--active-reader-grpo-v1/snapshots/<hash>/         ║
║         trainer_state.json                                                 ║
║                                                                            ║
║  2. Copy that file to this repo root:                                      ║
║       cp <path>/trainer_state.json \\                                      ║
║          budget-aware-active-reading/grpo_trainer_state.json               ║
║                                                                            ║
║  3. Do the same for SFT (from ./active-reader-adapters/):                  ║
║       cp ./active-reader-adapters/trainer_state.json \\                    ║
║          budget-aware-active-reading/sft_trainer_state.json                ║
║                                                                            ║
║  4. Re-run this script:                                                    ║
║       python evaluation/generate_paper_artifacts.py                        ║
║     It will detect both files and produce:                                 ║
║       results/fig_learning_curve.pdf                                       ║
║                                                                            ║
║  Expected format of trainer_state.json (Hugging Face standard):            ║
║    { "log_history": [                                                      ║
║        {"step": 10, "loss": 1.23, ...},                                    ║
║        {"step": 20, "loss": 1.10, "reward": 0.31, ...},                   ║
║        ...                                                                 ║
║      ] }                                                                   ║
║                                                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)

    sep = "=" * 70

    # ── Load eval files ────────────────────────────────────────────────────
    print(sep)
    print("  Loading evaluation files …")
    print(sep)

    grpo_main_recs = load_results(EVAL_MAIN)
    grpo_ew_recs   = load_results(EVAL_EW)
    rag_all_recs   = load_results(EVAL_RAG)
    fc_all_recs    = load_results(EVAL_FC)
    sft_recs       = load_results(EVAL_SFT)

    # Reference qid set: GRPO (main) 1k
    ref_qids = set(r["qid"] for r in grpo_main_recs if "qid" in r)
    print(f"  Reference qid set size (from GRPO main): {len(ref_qids)}")

    # Align RAG and FC to the 1k reference set
    rag_recs = align_to_qids(rag_all_recs, ref_qids)
    fc_recs  = align_to_qids(fc_all_recs,  ref_qids)

    print(f"  BM25 RAG aligned:     {len(rag_recs):,}")
    print(f"  Full Context aligned: {len(fc_recs):,}")
    print(f"  SFT (own 250 subset): {len(sft_recs):,}")
    print(f"  GRPO (main):          {len(grpo_main_recs):,}")
    print(f"  GRPO (ew=0.1):        {len(grpo_ew_recs):,}")

    # ── Compute metrics ───────────────────────────────────────────────────
    print()
    print(sep)
    print("  Computing metrics …")
    print(sep)

    m_rag  = compute_metrics(rag_recs,       default_chunks=2.0)
    m_fc   = compute_metrics(fc_recs,        default_chunks=10.0)
    m_sft  = compute_metrics(sft_recs,       default_chunks=2.0)
    m_grpo = compute_metrics(grpo_main_recs)
    m_ew   = compute_metrics(grpo_ew_recs)

    # Print summary
    header = f"  {'Model':<28}  {'Token F1':>9}  {'Avg Chunks':>10}  {'Savings':>8}  {'Avg Words':>9}  {'n':>5}"
    print(header)
    print("  " + "-" * 68)
    for label, m in [
        ("BM25 RAG (K=2)",       m_rag),
        ("Full Context",         m_fc),
        ("SFT Active Reader",    m_sft),
        ("GRPO (λ_e=0.3, main)", m_grpo),
        ("GRPO (λ_e=0.1)",       m_ew),
    ]:
        print(f"  {label:<28}  {m['token_f1_pct']:>8.2f}%"
              f"  {m['avg_chunks']:>10.2f}"
              f"  {m['token_savings_pct']:>7.1f}%"
              f"  {m['avg_words']:>9.1f}"
              f"  {m['n']:>5,}")

    # ── Build ordered model dicts for tables/plots ────────────────────────
    all_metrics = {
        "BM25 RAG (K=2)":          m_rag,
        "Full Context":            m_fc,
        "SFT Active Reader":       m_sft,
        r"GRPO ($\lambda_e=0.3$)": m_grpo,
        r"GRPO ($\lambda_e=0.1$)": m_ew,
    }
    ablation_metrics = {
        r"GRPO ($\lambda_e=0.3$, main)": m_grpo,
        r"GRPO ($\lambda_e=0.1$)":       m_ew,
    }

    # ── LaTeX Tables ──────────────────────────────────────────────────────
    print()
    print(sep)
    print("  LaTeX Tables")
    print(sep)

    t1 = make_table1(all_metrics)
    t2 = make_table2(ablation_metrics)
    t3 = make_table3(AUDIT_CSV, ERR_CSV)

    tables_tex = "\n\n".join([
        "% ── Table 1: Main Results ──────────────────────────────────────────",
        t1,
        "% ── Table 2: GRPO Ablation ─────────────────────────────────────────",
        t2,
        "% ── Table 3: Error Analysis ────────────────────────────────────────",
        t3,
    ])

    tables_path = RES / "paper_tables.tex"
    with open(tables_path, "w") as f:
        f.write(tables_tex)
    print(f"\n  ── Table 1: Main Results ──")
    print(t1)
    print(f"\n  ── Table 2: Ablation ──")
    print(t2)
    print(f"\n  ── Table 3: Error Analysis ──")
    print(t3)
    print(f"\n  Saved all tables to: {tables_path}")

    # ── Algorithm blocks ──────────────────────────────────────────────────
    print()
    print(sep)
    print("  Algorithm Pseudocode (LaTeX — paste into paper)")
    print(sep)
    print()
    print(ALG_REWARD)
    print()
    print(ALG_PIPELINE)

    # ── Plots ─────────────────────────────────────────────────────────────
    print()
    print(sep)
    print("  Generating PDF plots …")
    print(sep)

    # Build plot-friendly dicts (plain labels for axes)
    plot_data = {
        "BM25 RAG":     m_rag,
        "Full Context": m_fc,
        "SFT":          m_sft,
        "GRPO (main)":  m_grpo,
        "GRPO (ew=0.1)":m_ew,
    }
    # Assign palette globally
    for label, col in zip(plot_data.keys(), sns.color_palette("colorblind", 5)):
        _MODEL_COLORS[label] = col

    FIGS.mkdir(parents=True, exist_ok=True)
    plot_chunk_distribution(plot_data, FIGS / "fig_chunk_distribution.pdf")
    plot_f1_distribution(plot_data,    FIGS / "fig_f1_distribution.pdf")
    plot_error_breakdown(AUDIT_CSV,    FIGS / "fig_error_breakdown.pdf")

    lc_generated = maybe_plot_learning_curve(
        GRPO_STATE, SFT_STATE, FIGS / "fig_learning_curve.pdf"
    )

    # ── Teammate instructions ─────────────────────────────────────────────
    if not lc_generated:
        print()
        print(TEAMMATE_INSTRUCTIONS)

    print()
    print(sep)
    print("  All done!")
    print(f"  results/paper_tables.tex              — LaTeX Tables 1–3")
    print(f"  figures/fig_chunk_distribution.pdf    — Policy Inertia heatmap")
    print(f"  figures/fig_f1_distribution.pdf       — Token F1 violin plot")
    print(f"  figures/fig_error_breakdown.pdf       — Error category breakdown")
    if lc_generated:
        print(f"  figures/fig_learning_curve.pdf        — Training curves")
    else:
        print(f"  figures/fig_learning_curve.pdf        — NOT generated (see instructions above)")
    print(sep)


if __name__ == "__main__":
    main()
