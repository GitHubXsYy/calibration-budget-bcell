# -*- coding: utf-8 -*-
"""Calibration-budget baseline comparison figure (2026-12-18).

Rows: ESM-mean HBM and HAC-Net full. Columns: Brier, NLL, ECE, coverage.
Methods: hierarchical prior (our layer), unpenalised study MLE, global Platt;
the m=0 point is the uncalibrated p_pop baseline.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
FIG = ROOT / "methods_results" / "w4_calib_budget_baselines_mc"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 120,
    "savefig.dpi": 400,
})

MODELS = [("esm_hbm", "ESM-mean HBM"), ("full", "HAC-Net full")]
METHODS = [("hier", "Hierarchical prior", "#2E5EAA", "-", "o"),
           ("mle", "Study MLE", "#E67E22", "--", "s"),
           ("global_platt", "Global Platt", "#777777", ":", "^")]
METRICS = [("brier_row", "Brier"), ("nll_row", "NLL"),
           ("ece_row", "ECE"), ("coverage", "predictive-interval coverage")]


def get(d, method, model, metric, key):
    return np.array([d["split_summary"][method][model][str(m)][metric][key]
                     for m in d["ms"]])


def boot(d, method, model, metric, key):
    return np.array([d["bootstrap"][method][model][str(m)][metric][key]
                     for m in d["ms"]])


def main():
    d = json.load(open(FIG / "metrics.json", encoding="utf-8"))
    ms = d["ms"]
    xs = np.arange(len(ms))
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 6.6), sharex=True)
    for row, (model, model_label) in enumerate(MODELS):
        # common uncalibrated baseline (m=0)
        p0 = d["split_summary"]["hier"][model]["0"]
        for col, (metric, ylabel) in enumerate(METRICS):
            ax = axes[row, col]
            # baseline m=0
            ax.plot([0], [p0[metric]["mean"]], color="black", marker="X",
                    ms=5, ls="none", label="m=0 p_pop")
            if metric == "coverage":
                ax.axhline(0.95, color="black", ls="--", lw=0.7, alpha=0.6)
                ax.set_ylim(0.2, 1.03)
            for meth, label, color, ls, marker in METHODS:
                mean = get(d, meth, model, metric, "mean")
                lo = boot(d, meth, model, metric, "lo")
                hi = boot(d, meth, model, metric, "hi")
                ax.plot(xs, mean, color=color, ls=ls, marker=marker, ms=3.5,
                        lw=1.3, label=label)
                ax.fill_between(xs, lo, hi, color=color, alpha=0.10, lw=0)
            if metric == "nll_row":
                ax.set_yscale("log")
            ax.set_xticks(xs)
            ax.set_xticklabels([str(m) for m in ms])
            ax.set_xlabel("m calibration peptides / study")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{model_label} — {ylabel}",
                         loc="left", fontsize=8.8)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               fontsize=7.2, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("External calibration budget: hierarchical prior vs study MLE "
                 "vs global Platt (200 splits, study-bootstrap 95% CI)",
                 fontsize=11.0, weight="bold", y=1.04)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig22_calib_budget_baselines.{ext}",
                    bbox_inches="tight")
    plt.close(fig)
    print("[done]", OUT / "fig22_calib_budget_baselines.png")


if __name__ == "__main__":
    main()
