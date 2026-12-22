# -*- coding: utf-8 -*-
"""Calibration-budget stability + study-cluster bootstrap CI figure (2026-12-18).

Reads methods_results/w4_calib_budget_ci/metrics.json (200 splits, 45 studies
with n>=20) and the n>=10 sensitivity run.  Solid lines: split mean. Shaded
bands: study-cluster bootstrap 95% CI. Dotted thin lines: n>=10 sensitivity.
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
FIG = ROOT / "methods_results" / "w4_calib_budget_ci_mc"
FIG10 = ROOT / "methods_results" / "w4_calib_budget_ci_min10_mc"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 120,
    "savefig.dpi": 400,
})

MODELS = [("full", "HAC-Net full", "#C0392B", "o"),
          ("esm_hbm", "ESM-mean HBM", "#2E5EAA", "s")]
METRICS = [
    ("brier_row", "(a) Brier (row-weighted)", "Brier"),
    ("coverage", "(b) study-level predictive-interval coverage (MC)", "coverage"),
    ("study_macro_abs_bias", "(c) study-macro |bias|", "abs bias"),
    ("ece_row", "(d) ECE (row-weighted)", "ECE"),
]


def series(d, model, metric, key):
    return np.array([d["split_summary"][model][str(m)][metric][key] for m in d["ms"]])


def boot_series(d, model, metric, key):
    return np.array([d["bootstrap"][model][str(m)][metric][key] for m in d["ms"]])


def main():
    d = json.load(open(FIG / "metrics.json", encoding="utf-8"))
    d10 = json.load(open(FIG10 / "metrics.json", encoding="utf-8"))
    ms = d["ms"]
    ms10 = d10["ms"]

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2))
    axes = axes.ravel()
    for ax, (metric, title, ylabel) in zip(axes, METRICS):
        xs = np.arange(len(ms))
        for name, label, color, marker in MODELS:
            mean = series(d, name, metric, "mean")
            lo = boot_series(d, name, metric, "lo")
            hi = boot_series(d, name, metric, "hi")
            ax.plot(xs, mean, color=color, marker=marker, lw=1.6, ms=4,
                    label=label)
            ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0)
            # n>=10 sensitivity: dotted, no band
            mean10 = np.array([d10["split_summary"][name][str(m)][metric]["mean"]
                               for m in ms10])
            if ms10 == ms:
                ax.plot(xs, mean10, color=color, lw=1.0, ls=":", alpha=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(m) for m in ms])
        ax.set_xlabel("m calibration peptides / study")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if metric == "coverage":
            ax.axhline(0.95, color="black", ls="--", lw=0.8, alpha=0.6)
            ax.set_ylim(0.60, 1.01)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color="black", lw=1.0, ls=":"))
    labels.append("n≥10 sensitivity (split mean)")
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=7.2, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("External calibration budget: 200 random 50/50 splits + "
                 "study-cluster bootstrap 95% CI (n≥20, 45 studies)",
                 fontsize=11.0, weight="bold", y=1.045)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig21_calib_budget_ci.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[done]", OUT / "fig21_calib_budget_ci.png")


if __name__ == "__main__":
    main()
