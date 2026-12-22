# -*- coding: utf-8 -*-
"""English submission version of the main-model framework figure v4.

Main model: frozen ESM-2 650M mean-pool representation + assay
context (host / method / L) + study random intercept (ESM-mean HBM).
The HAC-Net token encoder is an optional ablation/interpretability branch.

Three panels (MDCDR-style layout):
    (a) Overview: sequence / context / study -> ESM-mean -> f + g -> hierarchical calibration -> output
    (b) Main backbone: frozen ESM-2 mean -> MLP; HAC-Net as an optional dashed branch
    (c) Model-agnostic hierarchical calibration layer: any peptide score + study RE + calibration budget
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "report"))

from make_framework_figure import arrow, box  # noqa: E402

plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 140,
    "savefig.dpi": 400,
})

SEQ = "#2E5EAA"
CTX = "#2A7F7F"
CAL = "#C0392B"
OUTP = "#2E7D32"
LOSS = "#6A4C93"
OPT = "#777777"
GREY = "#555555"


def dashed_box(ax, x, y, w, h, title, body, color, tsize=7.0, bsize=6.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.03,rounding_size=0.35",
                                linewidth=0.9, linestyle=(0, (4, 2)),
                                edgecolor=color, facecolor=color + "08",
                                zorder=2))
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
            fontsize=tsize, weight="bold", color=color, zorder=3)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
            fontsize=bsize, color="#444444", linespacing=1.35, zorder=3)


def vec(ax, x, y, n, color, w=1.6, h=1.7, gap=0.28):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * (w + gap), y), w, h, linewidth=0.6,
                               edgecolor=color, facecolor=color, alpha=0.28,
                               zorder=4))


# --------------------------------------------------------------------------- (a)
def panel_a(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")
    ax.set_title("(a) Overview: frozen ESM-mean + assay context + study random effect",
                 fontsize=10.0, pad=5, loc="left")

    box(ax, 1, 44, 12, 14, "Peptide sequence s", "s = a1...aL\nlinear B-cell epitope peptide",
        SEQ, tsize=7.2, bsize=5.7)
    box(ax, 1, 25, 12, 12, "Assay context", "host / method / L",
        CTX, tsize=7.0, bsize=5.7)
    box(ax, 15, 42, 15, 18, "ESM-2 (650M)", "frozen; per-residue H\nmean -> h in R^1280",
        SEQ, tsize=7.1, bsize=5.7)
    box(ax, 33, 44, 11, 14, "f_θ(·)", "MLP\n1280→256→1", SEQ,
        tsize=7.1, bsize=5.7)
    box(ax, 15, 21, 15, 13, "Context encoder", "one-hot host/method\n+ log L → g_γ",
        CTX, tsize=6.8, bsize=5.6)
    box(ax, 47, 34, 9, 11, "η_i", "f + g\nstudy-invariant",
        "#3A3A3A", tsize=7.1, bsize=5.5)
    box(ax, 60, 18, 17, 42, "Hierarchical calibration", "b_s ~ N(0, τ²)\nLaplace-EM\n\n"
        "seen: b_hat\nunseen: p_pop\n\ncalibration budget:\n"
        "m study peptides -> b_hat", CAL, tsize=7.2, bsize=5.5)
    box(ax, 82, 26, 15, 34, "Output", "η_i\n\np_pop / p_study\n\n"
        "95% study\nprediction\ninterval", OUTP, tsize=7.1, bsize=5.7)
    box(ax, 60, 4, 17, 11, "calibration budget", "m labelled peptides\nnot overlapping evaluation",
        CAL, tsize=6.6, bsize=5.5)
    box(ax, 82, 5, 15, 12, "Training objective", "L_BCE\n+ lambda L_RE", LOSS,
        tsize=6.7, bsize=5.7)

    arrow(ax, 13.2, 50.5, 15.0, 50.5, color=SEQ)
    arrow(ax, 13.2, 31.0, 15.0, 31.0, color=CTX)
    arrow(ax, 30.2, 50.5, 33.0, 50.5, color=SEQ)
    arrow(ax, 44.2, 50.5, 47.0, 39.5, color=SEQ)
    arrow(ax, 30.2, 27.5, 47.0, 36.5, color=CTX)
    arrow(ax, 56.2, 39.5, 60.0, 39.5, color="#3A3A3A")
    arrow(ax, 77.2, 44.0, 82.0, 44.0, color=CAL)
    arrow(ax, 68.5, 15.3, 68.5, 17.8, color=CAL)
    arrow(ax, 89.5, 25.8, 89.5, 17.3, color=LOSS, ls=(0, (4, 2)))

    ax.text(1, 4.5,
            "Arrows: forward pass. Dashed: training signal. The main path uses the frozen ESM-mean representation;"
            "the HAC-Net token encoder is an optional/ablation branch (see b).",
            fontsize=5.8, color=GREY, va="bottom")


# --------------------------------------------------------------------------- (b)
def panel_b(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.set_title("(b) Main backbone: frozen ESM-2 mean -> MLP (HAC-Net is an optional branch)",
                 fontsize=9.4, pad=5, loc="left")

    box(ax, 1, 18, 12, 17, "Peptide sequence s", "a1...aL", SEQ, tsize=7.0, bsize=6.0)
    box(ax, 15, 16, 21, 22, "ESM-2 (650M)", "frozen; per-residue\nH = (h1,...,hL)",
        SEQ, tsize=7.1, bsize=5.8)
    vec(ax, 37.5, 31.0, 5, SEQ, w=1.4, h=2.2, gap=0.3)
    ax.text(42.0, 29.6, "mean over L\n-> h in R^1280", ha="center", va="top",
            fontsize=5.6, color=SEQ)
    box(ax, 52, 17, 20, 22, "f_theta (main path)", "Linear 1280->256\nReLU + dropout\n"
        "Linear 256->1", SEQ, tsize=7.0, bsize=5.8)
    box(ax, 75, 20, 11, 17, "η_pep", "f_θ(h)", SEQ, tsize=7.0, bsize=5.8)
    dashed_box(ax, 36, 3, 32, 12, "HAC-Net token encoder (optional)",
               "token encoder; interpretability/ablation branch", OPT,
               tsize=6.2, bsize=5.3)

    arrow(ax, 13.2, 26.5, 15.0, 26.5, color=SEQ)
    arrow(ax, 36.2, 27.0, 37.5, 27.0, color=SEQ)
    arrow(ax, 46.4, 32.0, 52.0, 31.5, color=SEQ)
    arrow(ax, 72.2, 28.5, 75.0, 28.5, color=SEQ)
    arrow(ax, 36.0, 18.0, 42.0, 15.2, color=OPT, ls=(0, (4, 2)))

    ax.text(1, 1.0,
            "The main model uses only the frozen ESM-2 mean-pool representation; the HAC-Net token encoder "
            "is retained as an ablation/interpretability branch (assay context and study RE in a/c).",
            fontsize=5.7, color=GREY, va="bottom")


# --------------------------------------------------------------------------- (c)
def panel_c(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.set_title("(c) Model-agnostic hierarchical calibration layer: any peptide score + study random effect + calibration budget",
                 fontsize=9.0, pad=5, loc="left")

    box(ax, 1, 25, 28, 13, "Any peptide score / backbone", "s_i (ESM-mean or other)\n"
        "as fixed effect η_i", SEQ, tsize=6.7, bsize=5.8)
    box(ax, 32, 25, 26, 13, "Study random intercept", "b_s ~ N(0, τ²)\n"
        "Laplace-EM / posterior q(b_s)", CAL, tsize=6.8, bsize=5.8)

    axg = ax.inset_axes([0.62, 0.56, 0.22, 0.33])
    x = np.linspace(-3.2, 3.2, 200)
    prior = np.exp(-0.5 * (x / 1.1) ** 2)
    post = np.exp(-0.5 * (x / 0.5) ** 2)
    axg.plot(x, prior, color=GREY, lw=1.0, label="prior")
    axg.plot(x, post, color=CAL, lw=1.0, label="posterior")
    axg.set_xlim(-3.2, 3.2)
    axg.set_ylim(0, 1.05)
    axg.set_xticks([])
    axg.set_yticks([])
    axg.set_title("b_s prior / posterior", fontsize=5.5, pad=2)
    axg.legend(fontsize=4.6, frameon=False, loc="upper right")

    box(ax, 1, 13, 48, 9, "seen / unseen probability",
        "seen: p_i = sigma(eta_i + b_s); unseen: p_pop = integral sigma(eta_i + b) N(b;0,tau^2) db",
        OUTP, tsize=6.5, bsize=5.7)
    box(ax, 51, 13, 48, 9, "calibration budget",
        "m study calibration peptides -> posterior b_hat -> p_i = sigma(eta_i + b_hat)",
        CAL, tsize=6.5, bsize=5.7)
    box(ax, 1, 1, 98, 8, "Output and evaluation",
        "study-invariant score eta_i; p_pop / p_study; study-level 95% prediction intervals;"
        "primary metrics Brier / NLL / ECE / coverage; AUC secondary",
        LOSS, tsize=6.4, bsize=5.7)

    arrow(ax, 15, 24.8, 15, 22.5, color=SEQ)
    arrow(ax, 45, 24.8, 45, 22.5, color=CAL)
    arrow(ax, 49.2, 17.5, 50.8, 17.5, color=CAL)


def main():
    fig = plt.figure(figsize=(15.0, 10.0))
    fig.suptitle("Model-agnostic hierarchical calibration with a calibration budget for B-cell peptide assay prediction",
                 fontsize=13.6, weight="bold", y=0.985)

    ax_a = fig.add_axes([0.015, 0.37, 0.97, 0.55])
    ax_b = fig.add_axes([0.015, 0.055, 0.49, 0.30])
    ax_c = fig.add_axes([0.505, 0.055, 0.485, 0.30])
    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)

    fig.text(0.015, 0.018,
             "Evaluation: P1 (family/near-duplicate-held-out) / P2 (study-held-out) 5-fold; separate IEDB unseen-study external cohort"
             "(6,202 peptides / 328 studies); study-level coverage and calibration budget m.",
             fontsize=6.0, color=GREY, va="bottom")

    png = OUT / "fig20_esm_hbm_framework_v4_en.png"
    pdf = OUT / "fig20_esm_hbm_framework_v4_en.pdf"
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    for f in (png, pdf):
        print(f, f.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
