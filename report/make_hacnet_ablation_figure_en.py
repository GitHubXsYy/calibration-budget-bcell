# -*- coding: utf-8 -*-
"""English submission version of the HAC-Net ablation + classic external benchmark figure.

(a) internal P1/P2 AUC; (b) internal P1/P2 study-level coverage;
(c) classic external peptide benchmark AUC.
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
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 120,
    "savefig.dpi": 350,
})

MODELS = ["full", "noctx", "nore", "noboth", "lenonly"]
LABELS = ["full", "no context", "no study-RE", "neither", "length-only"]
COLORS = ["#C0392B", "#2E5EAA", "#B7791F", "#7F8C8D", "#27AE60"]


def grouped(ax, values, title, ylim, ylabel):
    x = np.arange(len(MODELS))
    w = 0.36
    for j, proto in enumerate(["P1", "P2"]):
        v = [values[proto][m] for m in MODELS]
        ax.bar(x + (j - 0.5) * w, v, w, label=proto,
               color=("#4C78A8" if j == 0 else "#F58518"))
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, rotation=20, ha="right")
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def main():
    abl = json.load(open(ROOT / "methods_results" / "w4_hacnet_ablations" / "metrics.json",
                         encoding="utf-8"))
    ext = json.load(open(ROOT / "methods_results" / "w4_hacnet_external" / "metrics.json",
                         encoding="utf-8"))
    figures = {
        "auc": {p: {m: abl["protocols"][p]["metrics"][m]["auc"] for m in MODELS}
                for p in ("P1", "P2")},
        "coverage": {p: {m: abl["protocols"][p]["coverage"][m]["mean"] for m in MODELS}
                     for p in ("P1", "P2")},
    }

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.9))
    grouped(axes[0], figures["auc"], "(a) P1/P2 AUC (mean-pool HAC-Net)",
            (0.65, 0.95), "AUC")
    grouped(axes[1], figures["coverage"], "(b) P1/P2 study-level coverage",
            (0.70, 1.0), "coverage")
    axes[1].axhline(0.95, color="black", ls="--", lw=0.7, alpha=0.6)

    # external: BCPreds vs Blind387
    ext_models = ["full", "noctx", "nore", "noboth", "esm_hbm"]
    ext_labels = ["full", "no context", "no study-RE", "neither", "ESM-mean HBM"]
    x = np.arange(len(ext_models))
    w = 0.27
    for j, bench in enumerate(["bcpreds", "blind387", "chen"]):
        v = [ext["benchmarks"][bench]["ensemble"][m]["auc"] for m in ext_models]
        axes[2].bar(x + (j - 1) * w, v, w, label={"bcpreds": "BCPreds", "blind387": "Blind387", "chen": "Chen"}[bench],
                    color=("#4C78A8", "#F58518", "#54A24B")[j])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(ext_labels, rotation=20, ha="right")
    axes[2].set_ylim(0.5, 0.75)
    axes[2].set_ylabel("AUC")
    axes[2].set_title("(c) Classic peptide benchmarks (3 sets, 3-seed ensemble)", loc="left", fontsize=9.5)
    axes[2].legend(frameon=False, fontsize=7)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_axisbelow(True)
    axes[2].axhline(0.5, color="black", ls="--", lw=0.7, alpha=0.6)

    fig.tight_layout()
    for ext_name in ("png", "pdf"):
        fig.savefig(OUT / f"fig17_hacnet_ablation_external_en.{ext_name}",
                    bbox_inches="tight")
    print("[done]", OUT / "fig17_hacnet_ablation_external_en.png")


if __name__ == "__main__":
    main()
