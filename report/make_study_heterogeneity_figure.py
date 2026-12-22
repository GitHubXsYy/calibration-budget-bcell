# -*- coding: utf-8 -*-
"""Motivation figure: study heterogeneity and P1-vs-study-held-out AUC.

(a) distribution of study positive rates (679 studies);
(b) P1 (family/near-duplicate-held-out) vs study-held-out P2 AUC for three models;
(c) composition of studies (all-positive / all-negative / mixed).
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

plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 140,
    "savefig.dpi": 400,
})


def main():
    d = pd.read_csv(ROOT / "data" / "w4_pep" / "peptides_dedup.csv",
                    encoding="utf-8-sig")
    g = d.groupby("refs")["y"].agg(["mean", "size"])
    rates = g["mean"].values
    median_size = float(g["size"].median())
    all_pos = float(np.mean(rates == 1))
    all_neg = float(np.mean(rates == 0))
    mixed = 1.0 - all_pos - all_neg

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))

    ax = axes[0]
    ax.hist(rates, bins=np.linspace(0, 1, 26), color="#4C78A8",
            edgecolor="white", linewidth=0.4)
    ax.set_xlabel("study positive rate")
    ax.set_ylabel("number of studies")
    ax.set_title("(a) Study positive-rate heterogeneity", loc="left", fontsize=9.5)
    ax.text(0.02, 0.95,
            f"679 studies; median {median_size:.0f} peptides/study\n"
            f"all-positive {all_pos*100:.1f}%\nall-negative {all_neg*100:.1f}%",
            transform=ax.transAxes, va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", lw=0.5))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax = axes[1]
    models = ["Standard MLP", "ESM-mean HBM", "HAC-Net full"]
    p1 = [0.858, 0.850, 0.892]
    p2 = [0.372, 0.751, 0.775]
    x = np.arange(len(models))
    w = 0.36
    ax.bar(x - w / 2, p1, w, label="P1 (family/near-dup)", color="#4C78A8")
    ax.bar(x + w / 2, p2, w, label="P2 (study-held-out)", color="#F58518")
    for i, (a, b) in enumerate(zip(p1, p2)):
        ax.text(i - w / 2, a + 0.015, f"{a:.3f}", ha="center", fontsize=6.5)
        ax.text(i + w / 2, b + 0.015, f"{b:.3f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("AUC")
    ax.set_title("(b) P1 vs study-held-out P2 AUC", loc="left", fontsize=9.5)
    ax.text(0.01, 0.98,
            "blue: P1 (family/near-dup)\norange: P2 (study-held-out)",
            transform=ax.transAxes, va="top", fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", lw=0.4))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax = axes[2]
    vals = [all_pos, all_neg, mixed]
    labels = ["all-positive", "all-negative", "mixed"]
    colors = ["#C0392B", "#7F8C8D", "#2E7D32"]
    bars = ax.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015,
                f"{v*100:.1f}%", ha="center", fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("fraction of studies")
    ax.set_title("(c) Study label composition", loc="left", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig25_study_heterogeneity.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[done]", OUT / "fig25_study_heterogeneity.png")


if __name__ == "__main__":
    main()
