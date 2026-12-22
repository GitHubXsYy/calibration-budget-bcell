# -*- coding: utf-8 -*-
"""Bcipep second-database validation figure (2026-12-19)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
T = ROOT / "methods_results" / "w4_bcipep_external"
B = ROOT / "methods_results" / "w4_calib_budget_baselines_bcipep_n10_mc"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Arial"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 120,
    "savefig.dpi": 400,
})


def main():
    pred = pd.read_csv(T / "predictions.csv", encoding="utf-8-sig")
    tab = pd.read_csv(T / "bcipep_model_table.csv", encoding="utf-8-sig")
    curve = pd.read_csv(B / "curve.csv", encoding="utf-8-sig")
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2))
    axes = axes.ravel()

    # (a) model AUC with CIs
    ax = axes[0]
    tab = tab.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(tab))
    ax.barh(y, tab.auc, color="#2E5EAA", alpha=0.85)
    ax.errorbar(tab.auc, y, xerr=[tab.auc - tab.auc_lo, tab.auc_hi - tab.auc],
                fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(tab.model_label, fontsize=7.5)
    ax.set_xlim(0.3, 0.85)
    ax.set_xlabel("AUC")
    ax.set_title("(a) Bcipep external discrimination", loc="left", fontsize=9.5)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    # (b) reliability curve
    ax = axes[1]
    q = pd.qcut(pred.esm_hbm_ens, 10, duplicates="drop")
    g = pred.groupby(q, observed=True).agg(p=("esm_hbm_ens", "mean"),
                                            y=("y", "mean"),
                                            n=("y", "size"))
    ax.plot([0, 1], [0, 1], color="black", ls="--", lw=0.9)
    ax.plot(g.p, g.y, color="#2E5EAA", marker="o", ms=4, lw=1.4)
    ax.scatter(g.p, g.y, s=g.n * 0.6, color="#2E5EAA", alpha=0.5,
               edgecolor="none")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted p_pop (decile)")
    ax.set_ylabel("Observed positive rate")
    ax.set_title("(b) Bcipep calibration", loc="left", fontsize=9.5)
    ax.text(0.03, 0.94,
            f"pred mean {pred.esm_hbm_ens.mean():.3f}  obs {pred.y.mean():.3f}",
            transform=ax.transAxes, fontsize=7.5, va="top")
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)

    ms = sorted(curve.m.unique())
    xs = np.arange(len(ms))
    colors = {"hier": "#2E5EAA", "mle": "#C0392B", "global_platt": "#7F7F7F"}
    labels = {"hier": "Hierarchical", "mle": "Study MLE",
              "global_platt": "Global Platt"}

    # (c) Brier
    ax = axes[2]
    for meth in ("hier", "mle", "global_platt"):
        vals = [curve[(curve.method == meth) & (curve.m == m) &
                      (curve.metric == "brier_row")].iloc[0] for m in ms]
        mean = [v.split_mean for v in vals]
        lo = [v.boot_lo for v in vals]
        hi = [v.boot_hi for v in vals]
        ax.plot(xs, mean, color=colors[meth], marker="o", ms=3.5, lw=1.4,
                label=labels[meth])
        if meth == "hier":
            ax.fill_between(xs, lo, hi, color=colors[meth], alpha=0.12, lw=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlabel("m calibration peptides / study")
    ax.set_ylabel("Brier")
    ax.set_title("(c) Bcipep calibration budget: Brier", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    # (d) coverage
    ax = axes[3]
    for meth in ("hier", "mle", "global_platt"):
        vals = [curve[(curve.method == meth) & (curve.m == m) &
                      (curve.metric == "coverage")].iloc[0] for m in ms]
        mean = [v.split_mean for v in vals]
        lo = [v.boot_lo for v in vals]
        hi = [v.boot_hi for v in vals]
        ax.plot(xs, mean, color=colors[meth], marker="o", ms=3.5, lw=1.4,
                label=labels[meth])
        if meth == "hier":
            ax.fill_between(xs, lo, hi, color=colors[meth], alpha=0.12, lw=0)
    ax.axhline(0.95, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.set_ylim(0.2, 1.01)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlabel("m calibration peptides / study")
    ax.set_ylabel("Study-level predictive-interval coverage")
    ax.set_title("(d) Bcipep calibration budget: predictive-interval coverage", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.suptitle("Bcipep: independent second-database external validation "
                 "(IEDB-trained ESM-mean HBM)", fontsize=11.0, weight="bold",
                 y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig27_bcipep_external.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[done]", OUT / "fig27_bcipep_external.png")


if __name__ == "__main__":
    main()
