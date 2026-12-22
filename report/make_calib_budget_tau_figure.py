# -*- coding: utf-8 -*-
"""Sensitivity of the calibration budget to the study-effect prior tau.

Plots the calibration-budget curves of the ESM-mean HBM for tau = 1.44
(training Laplace-EM estimate) and tau = 2, 3, 5 (weaker priors).  Each curve
is the split mean over 200 random 50/50 splits.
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
PATHS = {
    1.44: ROOT / "methods_results" / "w4_calib_budget_ci_mc" / "metrics.json",
    2.0: ROOT / "methods_results" / "w4_calib_tau2_mc" / "metrics.json",
    3.0: ROOT / "methods_results" / "w4_calib_tau3_mc" / "metrics.json",
    5.0: ROOT / "methods_results" / "w4_calib_tau5_mc" / "metrics.json",
}
COLORS = {1.44: "#2E5EAA", 2.0: "#4C9A2A", 3.0: "#E67E22", 5.0: "#C0392B"}
METRICS = [("brier_row", "(a) Brier", "Brier"),
           ("ece_row", "(b) ECE", "ECE"),
           ("coverage", "(c) predictive-interval coverage",
            "predictive-interval coverage")]

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 120,
    "savefig.dpi": 400,
})


def main():
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6))
    ms = [0, 1, 2, 5, 10]
    xs = np.arange(len(ms))
    for ax, (metric, title, ylabel) in zip(axes, METRICS):
        for tau, path in PATHS.items():
            d = json.load(open(path, encoding="utf-8"))
            mean = [d["split_summary"]["esm_hbm"][str(m)][metric]["mean"] for m in ms]
            sd = [d["split_summary"]["esm_hbm"][str(m)][metric]["sd"] for m in ms]
            ax.plot(xs, mean, marker="o", ms=3.5, lw=1.4,
                    color=COLORS[tau], label=f"tau={tau:g}")
            ax.fill_between(xs, np.array(mean) - np.array(sd),
                            np.array(mean) + np.array(sd),
                            color=COLORS[tau], alpha=0.08, lw=0)
        if metric == "coverage":
            ax.axhline(0.95, color="black", ls="--", lw=0.7, alpha=0.6)
            ax.set_ylim(0.55, 1.01)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(m) for m in ms])
        ax.set_xlabel("m calibration peptides / study")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=7.4, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Prior-variance sensitivity of the calibration budget "
                 "(ESM-mean HBM, external n>=20, 200 splits)",
                 fontsize=10.6, weight="bold", y=1.07)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig24_calib_budget_tau.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[done]", OUT / "fig24_calib_budget_tau.png")


if __name__ == "__main__":
    main()
