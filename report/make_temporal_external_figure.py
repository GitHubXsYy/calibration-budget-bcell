# -*- coding: utf-8 -*-
"""Temporal external validation figure (train <=2015 / evaluate >2015)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
T = ROOT / "methods_results" / "w4_temporal_external"
T18 = ROOT / "methods_results" / "w4_temporal_external_2018"
C = ROOT / "methods_results" / "w4_calib_budget_ci_temporal_mc"
C18 = ROOT / "methods_results" / "w4_calib_budget_ci_temporal_2018_mc"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Arial"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 120,
    "savefig.dpi": 400,
})


def load(p):
    return json.load(open(p, encoding="utf-8"))


def curve(d, metric, key):
    return np.array([d["split_summary"]["esm_hbm"][str(m)][metric][key]
                     for m in d["ms"]])


def boot_curve(d, metric, key):
    return np.array([d["bootstrap"]["esm_hbm"][str(m)][metric][key]
                     for m in d["ms"]])


def main():
    pred = pd.read_csv(T / "predictions.csv", encoding="utf-8-sig")
    g = pred.groupby("study").agg(n=("y", "size"), obs=("y", "mean"),
                                  pred=("esm_hbm_ens", "mean")).reset_index()
    d = load(T / "metrics.json")
    d18 = load(T18 / "metrics.json")
    ds = load(T / "metrics_strict.json")
    dfull = load(T / "metrics_full_trained_on_same_subset.json")
    b = load(C / "metrics.json")
    b18 = load(C18 / "metrics.json")

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2))
    axes = axes.ravel()

    ax = axes[0]
    sz = np.clip(g.n.values, 2, 80) * 0.5
    ax.scatter(g.pred, g.obs, s=sz, alpha=0.55, color="#2E5EAA",
               edgecolor="none")
    ax.plot([0, 1], [0, 1], color="black", ls="--", lw=0.9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted p_pop")
    ax.set_ylabel("Observed positive rate")
    ax.set_title("(a) Future-study calibration",
                 loc="left", fontsize=9.5)
    ax.text(0.03, 0.94,
            f"pred mean {pred.esm_hbm_ens.mean():.3f}  obs {pred.y.mean():.3f}",
            transform=ax.transAxes, fontsize=7.5, va="top")
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)

    ax = axes[1]
    xs = np.arange(len(b["ms"]))
    ax.plot(xs, curve(b, "brier_row", "mean"), color="#2E5EAA", marker="s",
            lw=1.6, ms=4, label="train <=2015")
    ax.fill_between(xs, boot_curve(b, "brier_row", "lo"),
                    boot_curve(b, "brier_row", "hi"), color="#2E5EAA",
                    alpha=0.15, lw=0)
    ax.plot(xs, curve(b18, "brier_row", "mean"), color="#C0392B", marker="o",
            lw=1.2, ms=3.5, ls="--", label="train <=2018")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(m) for m in b["ms"]])
    ax.set_xlabel("m calibration peptides / study")
    ax.set_ylabel("Brier")
    ax.set_title("(b) Brier (future n>=20)", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax = axes[2]
    ax.plot(xs, curve(b, "coverage", "mean"), color="#2E5EAA", marker="s",
            lw=1.6, ms=4, label="train <=2015")
    ax.fill_between(xs, boot_curve(b, "coverage", "lo"),
                    boot_curve(b, "coverage", "hi"), color="#2E5EAA",
                    alpha=0.15, lw=0)
    ax.plot(xs, curve(b18, "coverage", "mean"), color="#C0392B", marker="o",
            lw=1.2, ms=3.5, ls="--", label="train <=2018")
    ax.axhline(0.95, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.set_ylim(0.55, 1.01)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(m) for m in b["ms"]])
    ax.set_xlabel("m calibration peptides / study")
    ax.set_ylabel("Study-level predictive-interval coverage")
    ax.set_title("(c) Study-level predictive-interval coverage", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax = axes[3]
    labels = ["Train<=2015", "Strict", "Full-trained", "Train<=2018"]
    briers = [d["point"]["brier"], ds["point"]["brier"],
              dfull["point"]["brier"], d18["point"]["brier"]]
    covs = [d["coverage"]["coverage"], ds["coverage"]["coverage"],
            dfull["coverage"]["coverage"], d18["coverage"]["coverage"]]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, briers, w, color="#2E5EAA", label="Brier")
    ax.bar(x + w / 2, covs, w, color="#7FA6D9", label="Coverage")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Value")
    ax.set_title("(d) Main temporal metrics", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.suptitle("Temporal external validation: train <=2015, evaluate >2015 "
                 "(ESM-mean HBM, 3 seeds)", fontsize=11.0, weight="bold",
                 y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig26_temporal_external.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[done]", OUT / "fig26_temporal_external.png")


if __name__ == "__main__":
    main()
