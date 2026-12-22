# -*- coding: utf-8 -*-
"""Controlled calibration-budget simulation figure (2026-12-18).

Uses the fixed-prior simulation (prior tau=1.5) for two target heterogeneity
levels: tau_true=1.5 (correctly specified) and tau_true=3.0 (prior mismatch,
mimicking the external cohort).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
FIG = ROOT / "methods_results" / "w4_calib_simulation_prior15_mc" / "curve.csv"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 120,
    "savefig.dpi": 400,
})

TAUS = [1.5, 3.0]
METHODS = [("pop", "No budget (p_pop)", "black", ":", "X"),
           ("hier", "Hierarchical prior", "#2E5EAA", "-", "o"),
           ("mle", "Study MLE", "#E67E22", "--", "s"),
           ("global_platt", "Global Platt", "#777777", "-.", "^")]
METRICS = [("brier_row", "Brier"), ("nll_row", "NLL"),
           ("ece_row", "ECE"), ("coverage", "predictive-interval coverage")]


def get(d, meth, tau, metric, key):
    s = d[(d.method == meth) & (d.tau_true == tau) & (d.metric == metric)]
    return s.sort_values("m")[key].values


def main():
    d = pd.read_csv(FIG)
    ms = sorted(d.m.unique())
    xs = np.arange(len(ms))
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 6.6), sharex=True)
    for row, tau in enumerate(TAUS):
        for col, (metric, ylabel) in enumerate(METRICS):
            ax = axes[row, col]
            if metric == "coverage":
                ax.axhline(0.95, color="black", ls="--", lw=0.7, alpha=0.6)
                ax.set_ylim(0.2, 1.03)
            for meth, label, color, ls, marker in METHODS:
                mean = get(d, meth, tau, metric, "mean")
                lo = get(d, meth, tau, metric, "lo")
                hi = get(d, meth, tau, metric, "hi")
                ax.plot(xs, mean, color=color, ls=ls, marker=marker, ms=3.5,
                        lw=1.3, label=label)
                ax.fill_between(xs, lo, hi, color=color, alpha=0.08, lw=0)
            if metric == "nll_row":
                ax.set_yscale("log")
            ax.set_xticks(xs)
            ax.set_xticklabels([str(m) for m in ms])
            ax.set_xlabel("m calibration peptides / study")
            ax.set_ylabel(ylabel)
            ax.set_title(f"tau_true={tau} — {ylabel}",
                         loc="left", fontsize=8.8)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=7.2, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Simulation: calibration budget under study shift "
                 "(model prior tau=1.5; 100 replicates)",
                 fontsize=11.0, weight="bold", y=1.04)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig23_calib_budget_simulation.{ext}",
                    bbox_inches="tight")
    plt.close(fig)
    print("[done]", OUT / "fig23_calib_budget_simulation.png")


if __name__ == "__main__":
    main()
