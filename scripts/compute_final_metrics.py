"""
compute_final_metrics.py
========================
Calculates final evaluation metrics for the academic report.

All three systems (Full Context, RAG, SFT) are aligned to the exact same
250 qids present in evaluation_result_dev_250.json, ensuring a valid
apples-to-apples comparison with no sampling variance between sets.

Statistical tests:
  - Test 1: Wilcoxon signed-rank (one-tailed), H1: SFT > RAG
  - Test 2: Wilcoxon signed-rank (two-tailed), H0: SFT == Full Context

Run from the budget-aware-active-reading/ directory:
    python compute_final_metrics.py
"""

import json
import os
import sys

# Reuse the official HotpotQA Token F1 logic from this repo
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from compute_reward import compute_f1

from scipy import stats

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
FC_PATH  = os.path.join(_ROOT, "logs", "results_full_context.json")
RAG_PATH = os.path.join(_ROOT, "logs", "results_rag.json")
SFT_PATH = os.path.join(_ROOT, "logs", "evaluation_result_dev_250.json")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading result files...")
with open(FC_PATH)  as f: fc_data  = json.load(f)
with open(RAG_PATH) as f: rag_data = json.load(f)
with open(SFT_PATH) as f: sft_data = json.load(f)

sft_results = sft_data["results"]   # 250 entries — the anchor set

# Build qid-keyed lookup dicts for the two large result files
rag_by_qid = {r["qid"]: r for r in rag_data["results"]}
fc_by_qid  = {r["qid"]: r for r in fc_data["results"]}

# ---------------------------------------------------------------------------
# Align all three systems to the same 250 qids
# ---------------------------------------------------------------------------
sft_f1s = []
rag_f1s = []
fc_f1s  = []

missing_rag = []
missing_fc  = []

for sft_entry in sft_results:
    qid  = sft_entry["qid"]
    gold = sft_entry["correct_answer"]

    if qid not in rag_by_qid:
        missing_rag.append(qid)
        continue
    if qid not in fc_by_qid:
        missing_fc.append(qid)
        continue

    sft_f1s.append(compute_f1(gold, sft_entry["predicted"]))
    rag_f1s.append(compute_f1(gold, rag_by_qid[qid]["predicted"]))
    fc_f1s.append( compute_f1(gold, fc_by_qid[qid]["predicted"]))

if missing_rag:
    raise ValueError(f"{len(missing_rag)} SFT qid(s) missing from RAG results: {missing_rag[:5]}")
if missing_fc:
    raise ValueError(f"{len(missing_fc)} SFT qid(s) missing from Full Context results: {missing_fc[:5]}")

n = len(sft_f1s)
assert n == 250, f"Expected 250 aligned triples, got {n}"

mean_sft = sum(sft_f1s) / n
mean_rag = sum(rag_f1s) / n
mean_fc  = sum(fc_f1s)  / n

# ---------------------------------------------------------------------------
# Wilcoxon Test 1: SFT vs RAG  (one-tailed, H1: SFT > RAG)
# ---------------------------------------------------------------------------
stat1, p1 = stats.wilcoxon(sft_f1s, rag_f1s, alternative="greater")
sig1 = p1 < 0.05

# ---------------------------------------------------------------------------
# Wilcoxon Test 2: SFT vs Full Context  (two-tailed, H0: SFT == FC)
# ---------------------------------------------------------------------------
stat2, p2 = stats.wilcoxon(sft_f1s, fc_f1s, alternative="two-sided")
sig2 = p2 < 0.05

# ---------------------------------------------------------------------------
# Formatted report
# ---------------------------------------------------------------------------
W = 58  # inner width

def row(text="", pad=True):
    if pad:
        return f"║  {text:<{W-4}}║"
    return f"║{text:^{W}}║"

SEP = "╠" + "═" * W + "╣"
TOP = "╔" + "═" * W + "╗"
BOT = "╚" + "═" * W + "╝"

print()
print(TOP)
print(row("FINAL METRICS REPORT  —  HotpotQA Dev Set", pad=False))
print(row("(all metrics aligned to n=250 qids)", pad=False))
print(SEP)
print(row())
print(row(f"Full Context F1    (n={n})  :  {mean_fc:.4f}"))
print(row(f"RAG Baseline F1    (n={n})  :  {mean_rag:.4f}"))
print(row(f"SFT Model F1       (n={n})  :  {mean_sft:.4f}"))
print(row())
print(SEP)
print(row("Test 1 — Wilcoxon  (H1: SFT > RAG,  one-tailed)"))
print(row(f"  statistic          :  {stat1:.1f}"))
print(row(f"  p-value            :  {p1:.4e}"))
print(row(f"  significant (α=0.05):  {'YES ✓' if sig1 else 'NO'}"))
print(SEP)
print(row("Test 2 — Wilcoxon  (H0: SFT == FC,  two-tailed)"))
print(row(f"  statistic          :  {stat2:.1f}"))
print(row(f"  p-value            :  {p2:.4e}"))
print(row(f"  significant (α=0.05):  {'YES — gap is real' if sig2 else 'NO — statistically tied'}"))
print(row())
print(BOT)
print()
