# -*- coding: utf-8 -*-
"""Final CBAC Figure 1: data preprocessing, input branches, model logic and
hierarchical feature fusion.

Design goals (supervisor, 2026-12-24):
  * highlight data preprocessing and the evaluation cohorts;
  * make the three input branches explicit (peptide, assay-context metadata, study);
  * show the logical order of the components and the two fusion stages;
  * no equations in the figure (conceptual block diagram only).

CBAC naming: input branches, not modalities. The assay context is structured
metadata/covariates, not an information modality.

Output:
    figures/Figure1.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "report"))

from make_framework_figure import arrow, box  # noqa: E402

plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 7.2,
    "figure.dpi": 160,
    "savefig.dpi": 1000,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SEQ = "#2E5EAA"
CTX = "#2A7F7F"
STUDY = "#B03A2E"
FUSE = "#6A4C93"
OUTP = "#2E7D32"
AMBER = "#9A6700"
GREY = "#4D4D4D"
BLUE_BG = "#F3F8FE"
BLUE_ED = "#C9DCF2"
YELLOW_BG = "#FFFDF3"
YELLOW_ED = "#EADFB9"
GREEN_BG = "#F5FBF5"
GREEN_ED = "#CBE3CC"


def panel_bg(ax, face, edge):
    ax.add_patch(FancyBboxPatch((0.0, 0.0), 100.0, ax.get_ylim()[1],
                                boxstyle="round,pad=0.0,rounding_size=1.1",
                                linewidth=0.9, edgecolor=edge,
                                facecolor=face, zorder=0))


def group_label(ax, x, y, text, color, size=8.0):
    ax.text(x, y, text, ha="left", va="center", fontsize=size,
            weight="bold", color=color, zorder=5)


# --------------------------------------------------------------------------- (a)
def panel_a(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")
    panel_bg(ax, BLUE_BG, BLUE_ED)
    ax.set_title("(a) Data preprocessing: from assay records to study-aware cohorts",
                 fontsize=10.0, pad=5, loc="left", weight="bold")

    box(ax, 1.0, 9.0, 14.0, 14.0, "Raw assay records",
        "IEDB B-cell records\n\npeptide sequence\nassay readout\nhost / method\nreference",
        GREY, tsize=7.6, bsize=6.5)

    box(ax, 18.0, 4.0, 20.0, 24.0, "Cleaning and label aggregation",
        "standard amino acids\n8-30 residues\nbinding assays only\nmajority-vote labels\nexact / near-duplicate audit\ncomponent-aware grouping",
        SEQ, tsize=7.5, bsize=6.4, lw=1.0)

    box(ax, 41.0, 9.0, 13.0, 14.0, "Study table",
        "study ID\nassay context\npeptide length\nbinary label",
        CTX, tsize=7.5, bsize=6.4)

    arrow(ax, 15.2, 16.0, 17.8, 16.0)
    arrow(ax, 38.2, 16.0, 40.8, 16.0)
    arrow(ax, 54.2, 16.0, 57.0, 16.0, color=GREY)

    group_label(ax, 57.0, 30.6, "Evaluation cohorts and protocols", SEQ, 8.0)

    cohorts = [
        ("P1: antigen-family held-out",
         "5-fold; family and near-duplicate components stay together"),
        ("P2: study-held-out stress test",
         "5-fold; all peptides from a study are held out"),
        ("Same-period external cohort",
         "6202 peptides / 328 unseen studies"),
        ("Temporal external cohort",
         "train in or before 2015; evaluate after 2015"),
        ("Bcipep: independent database",
         "815 peptides / 289 citations\nimmunogenicity label (not IEDB binding)"),
    ]
    y = 24.8
    for title, body in cohorts:
        box(ax, 57.0, y, 42.0, 4.6, title, body, SEQ if "P" in title[:2] else CTX,
            tsize=7.0, bsize=6.2)
        y -= 5.35

    ax.text(1.0, 0.6,
            "Every evaluation unit is a study (or held-out family); IEDB labels: binding-assay positivity; Bcipep labels: immunogenicity (different endpoint).",
            fontsize=6.2, color=GREY, va="bottom")


# --------------------------------------------------------------------------- (b)
def panel_b(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")
    panel_bg(ax, YELLOW_BG, YELLOW_ED)
    ax.set_title("(b) Model: input-specific encoders, hierarchical fusion and calibrated outputs",
                 fontsize=10.0, pad=5, loc="left", weight="bold")

    # three input branches (peptide sequence, assay-context metadata, study identity)
    box(ax, 1.0, 27.0, 13.0, 8.5, "Peptide sequence",
        "8-30 amino acids", SEQ, tsize=7.4, bsize=6.4)
    box(ax, 1.0, 15.0, 13.0, 8.5, "Assay context",
        "host / method / length", CTX, tsize=7.4, bsize=6.4)
    box(ax, 1.0, 3.0, 13.0, 8.5, "Study identity",
        "training study / new study", STUDY, tsize=7.4, bsize=6.4)

    # sequence branch
    box(ax, 17.0, 26.0, 16.0, 10.0, "ESM-2 (650M, frozen)",
        "per-residue protein language model", SEQ, tsize=7.1, bsize=6.1)
    box(ax, 35.0, 26.0, 11.0, 10.0, "Mean pooling",
        "peptide representation", SEQ, tsize=7.0, bsize=6.1)
    box(ax, 48.0, 26.0, 10.0, 10.0, "MLP",
        "peptide score", SEQ, tsize=7.0, bsize=6.1)

    # context branch
    box(ax, 17.0, 14.0, 16.0, 10.0, "Context encoding",
        "host + method indicators\n+ log length", CTX, tsize=7.1, bsize=6.1)
    box(ax, 35.0, 14.0, 14.0, 10.0, "Context encoder",
        "linear map", CTX, tsize=7.0, bsize=6.1)

    # study branch
    box(ax, 17.0, 2.0, 16.0, 10.0, "Gaussian study prior",
        "Laplace-EM variance (training)", STUDY, tsize=7.0, bsize=6.0)
    box(ax, 35.0, 2.0, 14.0, 10.0, "Study random intercept",
        "posterior updated with\ncalibration labels", STUDY, tsize=7.0, bsize=5.9)

    # fusion: two explicit stages
    ax.add_patch(FancyBboxPatch((60.5, 2.5), 18.0, 33.0,
                                boxstyle="round,pad=0.03,rounding_size=0.8",
                                linewidth=1.0, edgecolor=FUSE,
                                facecolor=FUSE + "09", zorder=1))
    group_label(ax, 61.2, 34.2, "Two-stage fusion", FUSE, 8.0)
    box(ax, 62.2, 21.5, 14.6, 11.0, "Feature fusion",
        "peptide score\n+ assay-context contribution\n→ study-invariant score", FUSE,
        tsize=7.2, bsize=5.9)
    box(ax, 62.2, 5.0, 14.6, 13.0, "Hierarchical fusion",
        "study-invariant score\n+ study-specific random intercept\n→ study-specific probability", FUSE,
        tsize=7.2, bsize=5.9)

    # outputs
    box(ax, 81.0, 3.0, 17.5, 31.0, "Calibrated outputs",
        "unseen study:\npopulation-average probability\n\nseen study:\nstudy-specific probability\n\nstudy-level 95% interval",
        OUTP, tsize=7.6, bsize=6.4)

    # forward arrows
    arrow(ax, 14.2, 31.2, 16.8, 31.2, color=SEQ)
    arrow(ax, 14.2, 19.2, 16.8, 19.2, color=CTX)
    arrow(ax, 14.2, 7.2, 16.8, 7.2, color=STUDY)
    arrow(ax, 33.2, 31.0, 34.8, 31.0, color=SEQ)
    arrow(ax, 46.2, 31.0, 47.8, 31.0, color=SEQ)
    arrow(ax, 58.2, 31.0, 62.0, 27.5, color=SEQ)
    arrow(ax, 49.2, 19.0, 62.0, 24.5, color=CTX)
    arrow(ax, 49.2, 7.0, 62.0, 12.0, color=STUDY)
    arrow(ax, 69.5, 21.3, 69.5, 18.2, color=FUSE)
    arrow(ax, 77.0, 11.0, 80.8, 11.0, color=FUSE)

    ax.text(1.0, 0.8,
            "Black arrows: forward pass. Study prior estimated on training studies; calibration labels update the new study at inference. HAC-Net is an ablation.",
            fontsize=5.9, color=GREY, va="bottom")


# --------------------------------------------------------------------------- (c)
def panel_c(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")
    panel_bg(ax, GREEN_BG, GREEN_ED)
    ax.set_title("(c) Calibration budget and de-confounded evaluation",
                 fontsize=10.0, pad=5, loc="left", weight="bold")

    # left: calibration budget
    box(ax, 1.0, 22.0, 14.0, 11.0, "New study",
        "unlabeled peptides\n+ m calibration peptides", AMBER, tsize=7.4, bsize=6.3)
    box(ax, 18.0, 22.0, 15.0, 11.0, "Hierarchical update",
        "Prior + m labeled\ncalibration peptides\n(m = 0, 1, 2, 5, 10)", AMBER,
        tsize=7.2, bsize=5.8)
    box(ax, 36.0, 22.0, 13.0, 11.0, "Calibrated outputs",
        "study-specific\nprobability and interval", OUTP, tsize=7.0, bsize=6.2)

    arrow(ax, 15.2, 27.5, 17.8, 27.5, color=AMBER)
    arrow(ax, 33.2, 27.5, 35.8, 27.5, color=AMBER)

    # inset: prior -> posterior as m grows
    ins = ax.inset_axes([0.025, 0.075, 0.215, 0.37])
    x = np.linspace(-3.2, 3.2, 300)
    prior = np.exp(-0.5 * (x / 1.15) ** 2)
    small = np.exp(-0.5 * ((x - 0.45) / 0.85) ** 2)
    large = np.exp(-0.5 * ((x - 0.70) / 0.42) ** 2)
    ins.plot(x, prior, color=GREY, lw=0.9, ls=(0, (3, 2)), label="prior")
    ins.plot(x, small, color=AMBER, lw=1.0, label="small m")
    ins.plot(x, large, color=STUDY, lw=1.0, label="large m")
    ins.set_xlim(-3.2, 3.2)
    ins.set_ylim(0, 1.02)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_title("study effect: prior → posterior", fontsize=5.6, pad=1.5)
    ins.legend(fontsize=4.9, frameon=False, loc="upper right")
    for spine in ins.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#888888")

    box(ax, 25.5, 3.0, 22.5, 15.0, "Comparison methods",
        "external baselines, not model components\n\nglobal: no study-specific effect\nstudy MLE: unpooled study intercept\nhierarchical: prior-shrunk intercept",
        FUSE, tsize=7.2, bsize=5.9)
    ax.text(18.0, 19.4,
            "m = 0: prior only → population-average probability",
            fontsize=5.9, color=GREY, va="center")
    ax.text(1.0, 1.4,
            "m = 0, 1, 2, 5, 10; calibration and evaluation labels are disjoint.",
            fontsize=6.0, color=GREY, va="bottom")

    # right: evaluation protocol
    ax.add_patch(FancyBboxPatch((51.0, 2.0), 47.0, 33.0,
                                boxstyle="round,pad=0.03,rounding_size=0.8",
                                linewidth=1.0, edgecolor=GREEN_ED,
                                facecolor="#FFFFFF", zorder=1))
    group_label(ax, 52.0, 33.6, "De-confounded evaluation protocol", OUTP, 8.0)
    box(ax, 52.5, 22.5, 21.0, 8.5, "P1", "antigen-family held-out; 5-fold",
        OUTP, tsize=7.0, bsize=6.1)
    box(ax, 75.0, 22.5, 21.0, 8.5, "P2", "study-held-out; 5-fold",
        OUTP, tsize=7.0, bsize=6.1)
    box(ax, 52.5, 12.5, 21.0, 8.5, "External", "same-period unseen studies",
        OUTP, tsize=7.0, bsize=6.1)
    box(ax, 75.0, 12.5, 21.0, 8.5, "Temporal + Bcipep", "future studies; independent database",
        OUTP, tsize=6.7, bsize=5.9)
    box(ax, 52.5, 3.0, 43.5, 8.0, "Metrics",
        "primary: Brier, NLL, ECE, study-level coverage\nsecondary: AUC, AP; study-cluster bootstrap",
        GREY, tsize=6.9, bsize=5.9)


def main():
    fig = plt.figure(figsize=(9.2, 10.6))
    ax_a = fig.add_axes([0.018, 0.685, 0.964, 0.295])
    ax_b = fig.add_axes([0.018, 0.355, 0.964, 0.305])
    ax_c = fig.add_axes([0.018, 0.020, 0.964, 0.305])
    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)

    fig.text(0.018, 0.006,
             "Data → inputs → encoders → feature fusion → hierarchical fusion → calibrated outputs and evaluation.",
             fontsize=6.3, color=GREY, va="bottom")

    png = OUT / "Figure1.png"
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png, png.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
