# -*- coding: utf-8 -*-
"""Graphical abstract for the JBI submission (English)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 11,
    "figure.dpi": 150,
    "savefig.dpi": 350,
})

BLUE = "#2E5EAA"
ORANGE = "#D97706"
GREY = "#6B7280"
RED = "#C0392B"
GREEN = "#2E7D32"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    fig = plt.figure(figsize=(13.0, 5.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1.0, 1.0],
                          wspace=0.32, hspace=0.50, top=0.84)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # (a) study shift: same peptide score, different study intercepts
    s = np.linspace(-4, 4, 300)
    for b, color, lab in [(-1.5, GREY, "Study A (b = -1.5)"),
                          (0.0, BLUE, "Study B (b = 0)"),
                          (1.5, RED, "Study C (b = +1.5)")]:
        ax_a.plot(s, sigmoid(s + b), color=color, lw=2.0, label=lab)
    ax_a.axvline(0.0, color="black", ls="--", lw=1.0, alpha=0.7)
    for b, color in [(-1.5, GREY), (0.0, BLUE), (1.5, RED)]:
        ax_a.plot([0.0], [sigmoid(b)], marker="o", color=color, ms=7, zorder=5)
    ax_a.set_xlim(-4, 4)
    ax_a.set_ylim(0, 1)
    ax_a.set_xlabel("peptide score (study-invariant)")
    ax_a.set_ylabel("P(positive)")
    ax_a.set_title("(a) Study shift\nsame score, different probability", loc="left", fontsize=13.5, weight="bold")
    ax_a.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax_a.grid(alpha=0.2)
    ax_a.set_axisbelow(True)

    ms = np.array([0, 1, 2, 5, 10])
    hier_brier = [0.238, 0.193, 0.167, 0.135, 0.118]
    mle_brier = [0.238, 0.198, 0.148, 0.117, 0.108]
    global_brier = [0.238, 0.240, 0.238, 0.237, 0.236]
    hier_cov = [0.728, 0.772, 0.803, 0.867, 0.910]
    mle_cov = [0.728, 1.000, 0.990, 0.977, 0.971]
    global_cov = [0.728, 0.307, 0.303, 0.300, 0.301]

    ax_b.plot(ms, hier_brier, marker="o", color=BLUE, lw=2.0, label="Hierarchical")
    ax_b.plot(ms, mle_brier, marker="s", color=ORANGE, lw=1.8, ls="--", label="Study MLE")
    ax_b.plot(ms, global_brier, marker="^", color=GREY, lw=1.8, ls=":", label="Global Platt")
    ax_b.set_xlabel("labelled peptides per study (m)")
    ax_b.set_ylabel("Brier score")
    ax_b.set_title("(b) Calibration budget: Brier", loc="left", fontsize=13, weight="bold")
    ax_b.set_xticks(ms)
    ax_b.grid(alpha=0.2)
    ax_b.set_axisbelow(True)
    ax_b.annotate("m = 5", xy=(5, 0.135), xytext=(5.2, 0.185),
                  arrowprops=dict(arrowstyle="->", color="black", lw=1.0), fontsize=9.5)

    ax_c.plot(ms, hier_cov, marker="o", color=BLUE, lw=2.0, label="Hierarchical")
    ax_c.plot(ms, mle_cov, marker="s", color=ORANGE, lw=1.8, ls="--", label="Study MLE")
    ax_c.plot(ms, global_cov, marker="^", color=GREY, lw=1.8, ls=":", label="Global Platt")
    ax_c.axhline(0.95, color="black", ls="--", lw=1.0, alpha=0.7)
    ax_c.text(0.2, 0.965, "nominal 0.95", fontsize=8.5, ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax_c.set_xlabel("labelled peptides per study (m)")
    ax_c.set_ylabel("study-level coverage")
    ax_c.set_title("(c) Study-level coverage", loc="left", fontsize=13, weight="bold")
    ax_c.set_xticks(ms)
    ax_c.set_ylim(0.2, 1.02)
    ax_c.grid(alpha=0.2)
    ax_c.set_axisbelow(True)
    ax_c.annotate("5 labels/study:\nBrier 0.238 -> 0.135\ncoverage 0.728 -> 0.867",
                  xy=(5, 0.867), xytext=(0.7, 0.40),
                  arrowprops=dict(arrowstyle="->", color="black", lw=1.0), fontsize=9.5,
                  bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.90))

    fig.suptitle("Calibration budget for B-cell peptide assay prediction under study shift",
                 fontsize=15.5, weight="bold", y=0.985)
    handles = [
        Line2D([0], [0], color=BLUE, lw=2.0, marker="o", label="Hierarchical"),
        Line2D([0], [0], color=ORANGE, lw=1.8, ls="--", marker="s", label="Study MLE"),
        Line2D([0], [0], color=GREY, lw=1.8, ls=":", marker="^", label="Global Platt"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.77, 0.945),
               ncol=3, frameon=False, fontsize=10.5)
    fig.text(0.5, 0.012,
             "Main model: ESM-mean hierarchical Bayesian model. External cohort: 45 studies / 5,217 peptides; 200 random splits; "
             "study-cluster bootstrap. Replicated in a later-period IEDB cohort and the independent Bcipep database.",
             ha="center", fontsize=9, color="#333333")

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"jbi_graphical_abstract.{ext}", bbox_inches="tight", facecolor="white")
    print("[done]", OUT / "jbi_graphical_abstract.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
