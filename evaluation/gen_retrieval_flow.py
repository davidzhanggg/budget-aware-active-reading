#!/usr/bin/env python3
"""
gen_retrieval_flow.py

Generates figures/retrieval_flow.pdf — a publication-ready flowchart of
the Active Reader agent's decision loop during inference.

Output
------
  figures/retrieval_flow.pdf   (high-resolution, vector PDF)

Requirements
------------
  pip install graphviz
  # plus the system graphviz package:
  #   apt-get install graphviz   (Debian/Ubuntu)
  #   conda install graphviz     (conda)
"""

from pathlib import Path

try:
    from graphviz import Digraph
except ImportError:
    raise SystemExit(
        "ERROR: 'graphviz' Python package not found.\n"
        "Install with:  pip install graphviz\n"
        "Also ensure the system 'dot' binary is on PATH:\n"
        "  apt-get install graphviz   OR   conda install graphviz"
    )

# ── Output path ──────────────────────────────────────────────────────────────

BASE    = Path(__file__).resolve().parent.parent
OUT_DIR = BASE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "retrieval_flow"   # graphviz appends .pdf

# ── Graph attributes ─────────────────────────────────────────────────────────

g = Digraph(
    name="retrieval_flow",
    graph_attr={
        "rankdir":  "TB",
        "bgcolor":  "white",
        "fontname": "Helvetica",
        "fontsize": "11",
        "dpi":      "300",
        "splines":  "polyline",
        "nodesep":  "0.55",
        "ranksep":  "0.80",
        "margin":   "0.2",
    },
    node_attr={
        "fontname": "Helvetica",
        "fontsize": "10",
        "style":    "filled",
        "fillcolor": "white",
        "color":    "black",
        "penwidth": "1.4",
    },
    edge_attr={
        "fontname":  "Helvetica",
        "fontsize":  "9",
        "fontcolor": "#444444",
        "color":     "black",
        "arrowsize": "0.75",
        "penwidth":  "1.0",
    },
)

# ── Helper: HTML label builder ────────────────────────────────────────────────

def hl(title: str, body: str = "") -> str:
    """Build a graphviz HTML label: bold title, optional body text below."""
    if body:
        return f"<<B>{title}</B><BR/><FONT POINT-SIZE=\"9\">{body}</FONT>>"
    return f"<<B>{title}</B>>"


# ── Nodes ────────────────────────────────────────────────────────────────────

# Terminal endpoints — oval, light gray fill
g.node("start",
       hl("START", "Receive question + chunk menu"),
       shape="oval", fillcolor="#F0F0F0")

# Main loop nodes — rectangle
g.node("observe",
       hl("Observe State", "Current context, chunk menu, step count"),
       shape="rectangle")

g.node("generate",
       hl("LLM Policy", "Generate action tokens<BR/>(max 150 new tokens, T = 0.3)"),
       shape="rectangle")

# Decision diamond — pale yellow
g.node("parse",
       hl("Parse Action"),
       shape="diamond", fillcolor="#FFFDE7",
       width="1.8", height="0.9")

# Action branch nodes — rectangle
g.node("read",
       hl("READ<SUB>i</SUB>",
          "Fetch chunk i; append full text to context<BR/>"
          "Increment step counter  |  per-step cost: \u22120.1"),
       shape="rectangle")

g.node("think",
       hl("THINK",
          "Append reasoning token to context<BR/>"
          "Increment step counter  |  cost: 0"),
       shape="rectangle")

g.node("answer",
       hl("ANSWER: &lt;text&gt;",
          "Extract predicted answer string<BR/>"
          "Terminal action \u2014 episode ends"),
       shape="rectangle")

# Step-limit check — pale yellow diamond
g.node("step_check",
       hl("Steps \u2265 15?"),
       shape="diamond", fillcolor="#FFFDE7",
       width="1.5", height="0.9")

# Reward computation
g.node("reward",
       hl("Compute Reward",
          "R = F<SUB>1</SUB> \u2212 0.3\u00b7P<SUB>e</SUB>"
          " \u2212 0.1\u00b7P<SUB>v</SUB><BR/>"
          "F<SUB>1</SUB>: HotpotQA token-F1  |  "
          "P<SUB>e</SUB>: efficiency (budget 3)  |  "
          "P<SUB>v</SUB>: verbosity (thresh 15 w)"),
       shape="rectangle")

# Success endpoint
g.node("end_ok",
       hl("Episode End", "Record result, F\u2081, chunks read, efficiency"),
       shape="oval", fillcolor="#F0F0F0")

# Failure/timeout endpoint — dashed border
g.node("end_fail",
       hl("Episode End (Timeout)", "GAVE\u2011UP or max steps reached"),
       shape="oval", fillcolor="white",
       style="filled,dashed")

# ── Edges ────────────────────────────────────────────────────────────────────

# Main trunk
g.edge("start",    "observe")
g.edge("observe",  "generate")
g.edge("generate", "parse")

# Branches from parse
g.edge("parse", "read",    label=" READ\u1d62")
g.edge("parse", "think",   label=" THINK")
g.edge("parse", "answer",  label=" ANSWER:")
g.edge("parse", "end_fail", label=" no valid action")

# READ / THINK → step check
g.edge("read",  "step_check")
g.edge("think", "step_check")

# Step-check outcomes
g.edge("step_check", "end_fail",
       label=" Yes (timeout)",
       color="#CC0000", fontcolor="#CC0000")

# Back-loop: step_check → observe (loop continue)
# constraint=false keeps rank layout clean; ports route the arrow left of graph
g.edge("step_check", "observe",
       label=" No (continue)",
       constraint="false",
       tailport="w", headport="w",
       color="#007700", fontcolor="#007700")

# Answer → reward → end
g.edge("answer", "reward")
g.edge("reward", "end_ok")

# ── Rank constraints for clean column layout ──────────────────────────────────

# read / think / answer all on the same horizontal rank (parallel branches)
with g.subgraph() as s:
    s.attr(rank="same")
    s.node("read")
    s.node("think")
    s.node("answer")

# ── Render ───────────────────────────────────────────────────────────────────

output_file = g.render(str(OUT_PATH), format="pdf", cleanup=True, view=False)
print(f"Saved: {output_file}")
