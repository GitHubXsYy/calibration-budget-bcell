# -*- coding: utf-8 -*-
"""Narrative mode diagram for the final CBAC Figure 1.

The figure tells one left-to-right story instead of three boxed panels:
    peptide chain -> ESM-2 + assay context -> feature fusion -> prior-to-
    posterior study-effect calibration -> study-specific prediction after a
    few labels.

The model shown is the main ESM-mean HBM path.  HAC-Net is an ablation and is
not drawn as the main path.  No result numbers are shown; the prior/posterior
curves and the final interval are schematic.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
    RegularPolygon,
)
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG = OUT_DIR / "Figure1.png"

plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 9.2,
    "figure.dpi": 180,
    "savefig.dpi": 220,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SEQ = "#2E5EAA"
SEQ_LIGHT = "#DCE8FA"
CTX = "#2A7F7F"
CTX_LIGHT = "#DDF0EE"
FUSE = "#6A4C93"
FUSE_LIGHT = "#E9E1F3"
STUDY = "#B03A2E"
STUDY_LIGHT = "#F8E1DD"
GOLD = "#C89312"
GOLD_LIGHT = "#FBF0D6"
OUTP = "#2E7D32"
OUTP_LIGHT = "#E2F2E4"
INK = "#2B2B2B"
GREY = "#6B6B6B"
WHITE = "#FFFFFF"
BG = "#FDFDFB"


# --------------------------------------------------------------------------- helpers
def add_text(ax, x, y, text, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("zorder", 20)
    return ax.text(x, y, text, **kw)


def halo(ax, x, y, w, h, color, alpha=0.075):
    ax.add_patch(Ellipse((x, y), w, h, facecolor=color, edgecolor="none",
                         alpha=alpha, zorder=0))


def curved_arrow(ax, p0, p1, color, rad=0.0, lw=2.4, ms=11, alpha=0.95,
                 zorder=5, ls="-"):
    arrow = FancyArrowPatch(
        p0, p1, connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
        color=color, alpha=alpha, linestyle=ls, zorder=zorder,
        shrinkA=0, shrinkB=0,
    )
    ax.add_patch(arrow)
    return arrow


def bead(ax, x, y, r, color, label, fs=8.2, z=6, check=False):
    ax.add_patch(Circle((x + 0.08, y - 0.12), r * 1.05, facecolor="#000000",
                        edgecolor="none", alpha=0.07, zorder=z - 1))
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=WHITE,
                        linewidth=0.9, zorder=z))
    if label:
        ax.text(x, y, label, ha="center", va="center", color=WHITE,
                fontsize=fs, weight="bold", zorder=z + 1)
    if check:
        ax.plot([x - 0.45 * r, x - 0.08 * r, x + 0.55 * r],
                [y - 0.02 * r, y - 0.42 * r, y + 0.42 * r],
                color=WHITE, lw=1.6, solid_capstyle="round", zorder=z + 2)


def stage_header(ax, x, n, title, color):
    ax.add_patch(Circle((x - 6.7, 51.6), 1.0, facecolor=color,
                        edgecolor=WHITE, linewidth=1.0, zorder=12))
    ax.text(x - 6.7, 51.6, str(n), color=WHITE, ha="center", va="center",
            fontsize=10.2, weight="bold", zorder=13)
    ax.text(x, 51.6, title, color=INK, ha="center", va="center",
            fontsize=12.0, weight="bold", zorder=12)


# --------------------------------------------------------------------------- icons
def draw_peptide_chain(ax):
    xs = np.linspace(2.5, 14.9, 8)
    ys = 27.2 + 1.15 * np.sin(np.linspace(0.0, 2.15 * np.pi, 8))
    ax.plot(xs, ys, color=SEQ, lw=2.2, alpha=0.38, zorder=1,
            solid_capstyle="round")
    aa = list("ACDEFGHK")
    palette = [SEQ, SEQ, GOLD, GOLD, CTX, CTX, SEQ, GOLD]
    for x, y, letter, color in zip(xs, ys, aa, palette):
        bead(ax, x, y, 1.2, color, letter, fs=9.0)
    add_text(ax, 8.7, 17.6, "8–30 aa", color=GREY, fontsize=8.8)
    add_text(ax, 8.7, 14.8, "new-study peptides", color=GREY, fontsize=8.2)


def draw_esm(ax, x=27.0, y=36.3):
    for rad, col in [(4.3, "#EEF4FD"), (3.65, "#C9DDF6"), (2.95, SEQ)]:
        ax.add_patch(RegularPolygon((x, y), 6, radius=rad,
                                    orientation=np.pi / 6, facecolor=col,
                                    edgecolor=WHITE, linewidth=0.8, zorder=2))
    add_text(ax, x, y + 0.55, "ESM-2", color=WHITE, fontsize=11.2, weight="bold")
    add_text(ax, x, y - 1.45, "650M", color=WHITE, fontsize=7.8)
    # Small frozen snowflake at the upper-right of the model.
    sx, sy = x + 4.5, y + 3.25
    for ang in np.linspace(0, np.pi, 3, endpoint=False):
        dx, dy = 0.75 * np.cos(ang), 0.75 * np.sin(ang)
        ax.plot([sx - dx, sx + dx], [sy - dy, sy + dy], color="#7E9FC8",
                lw=0.9, zorder=7)
    add_text(ax, sx + 0.1, sy + 1.1, "frozen", color=GREY, fontsize=7.2)


def draw_mouse(ax, x, y):
    color = CTX
    ax.add_patch(Ellipse((x + 0.15, y), 2.2, 1.35, facecolor=color,
                         edgecolor="none", alpha=0.95, zorder=3))
    ax.add_patch(Circle((x - 0.95, y + 0.18), 0.55, facecolor=color,
                        edgecolor="none", zorder=4))
    ax.add_patch(Circle((x - 1.15, y + 0.76), 0.25, facecolor=color,
                        edgecolor="none", zorder=4))
    ax.add_patch(Circle((x - 0.72, y + 0.78), 0.25, facecolor=color,
                        edgecolor="none", zorder=4))
    ax.add_patch(Circle((x - 1.22, y + 0.25), 0.085, facecolor=WHITE,
                        edgecolor="none", zorder=5))
    ax.add_patch(Arc((x + 1.25, y + 0.55), 1.5, 1.2, theta1=200, theta2=380,
                     edgecolor=color, linewidth=1.4, zorder=3))
    add_text(ax, x, y - 1.25, "host", color=GREY, fontsize=8.4)


def draw_plate(ax, x, y):
    ax.add_patch(FancyBboxPatch((x - 1.25, y - 0.88), 2.5, 1.76,
                                boxstyle="round,pad=0.02,rounding_size=0.18",
                                facecolor="#F4FAF9", edgecolor=CTX,
                                linewidth=1.1, zorder=3))
    for i in range(3):
        for j in range(3):
            ax.add_patch(Circle((x - 0.82 + i * 0.82, y - 0.52 + j * 0.52),
                                0.15, facecolor=CTX, edgecolor="none",
                                alpha=0.85, zorder=4))
    add_text(ax, x, y - 1.25, "assay", color=GREY, fontsize=8.4)


def draw_ruler(ax, x, y):
    ax.add_patch(Rectangle((x - 1.25, y - 0.35), 2.5, 0.7,
                           facecolor="#FBF4DF", edgecolor=GOLD,
                           linewidth=1.1, zorder=3))
    for i in range(6):
        xx = x - 1.25 + i * 0.5
        ax.plot([xx, xx], [y - 0.35, y - 0.05], color=GOLD, lw=0.8, zorder=4)
    add_text(ax, x, y - 1.25, "length", color=GREY, fontsize=8.4)


def draw_context(ax, x=27.0, y=20.0):
    draw_mouse(ax, x - 4.1, y)
    draw_plate(ax, x, y)
    draw_ruler(ax, x + 4.1, y)
    add_text(ax, x, 15.0, "assay context", color=INK, fontsize=9.3, weight="bold")


def draw_fusion(ax, x=47.0, y=27.2):
    ax.add_patch(Circle((x, y), 2.2, facecolor=FUSE, edgecolor=WHITE,
                        linewidth=1.4, zorder=6))
    add_text(ax, x, y, "η", color=WHITE, fontsize=14.5, weight="bold", zorder=7)
    add_text(ax, x, y - 3.2, "study-invariant score", color=FUSE,
             fontsize=8.8, weight="bold")
    add_text(ax, x, 15.0, "feature fusion", color=FUSE, fontsize=8.8,
             weight="bold")


def draw_prior_posterior(fig):
    ins = fig.add_axes([0.575, 0.56, 0.155, 0.255])
    ins.set_facecolor("none")
    x = np.linspace(-3.4, 3.4, 500)
    prior = np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)
    post = np.exp(-0.5 * ((x - 1.0) / 0.55) ** 2) / (0.55 * np.sqrt(2 * np.pi))
    ins.plot(x, prior, color=GREY, lw=1.6, ls=(0, (4, 3)), zorder=3)
    ins.fill_between(x, 0, post, color=STUDY, alpha=0.13, zorder=1)
    ins.plot(x, post, color=STUDY, lw=2.0, zorder=4)
    ins.axvline(0.0, color=GREY, lw=1.0, ls=(0, (2, 2)), zorder=2)
    ins.axvline(1.0, color=STUDY, lw=1.2, zorder=2)
    ins.axhline(0.0, color="#B9B9B9", lw=0.8, zorder=2)
    ins.set_xlim(-3.3, 3.3)
    ins.set_ylim(0, 0.86)
    ins.axis("off")
    add_text(ins, -1.55, 0.70, "prior", color=GREY, fontsize=8.8)
    add_text(ins, 1.35, 0.81, "posterior", color=STUDY, fontsize=8.8)
    add_text(ins, 0.0, -0.10, "0", color=GREY, fontsize=7.6)
    return ins


def draw_hierarchical_node(ax, x=75.2, y=26.8):
    ax.add_patch(Circle((x, y), 1.55, facecolor=FUSE_LIGHT, edgecolor=FUSE,
                        linewidth=1.3, zorder=6))
    add_text(ax, x, y, "+", color=FUSE, fontsize=14.5, weight="bold", zorder=7)
    add_text(ax, x, y - 2.55, "hierarchical fusion", color=FUSE, fontsize=8.2,
             weight="bold")
    add_text(ax, x, y - 4.1, "η + b_s", color=FUSE, fontsize=8.0)


def draw_new_study(ax, x=84.0, y=39.0):
    # Clipboard.
    ax.add_patch(FancyBboxPatch((x - 2.5, y - 3.0), 5.0, 5.8,
                                boxstyle="round,pad=0.02,rounding_size=0.3",
                                facecolor="#FFF8E8", edgecolor=GOLD,
                                linewidth=1.2, zorder=3))
    ax.add_patch(FancyBboxPatch((x - 1.1, y + 2.55), 2.2, 0.85,
                                boxstyle="round,pad=0.02,rounding_size=0.2",
                                facecolor="#F2DCA7", edgecolor=GOLD,
                                linewidth=0.9, zorder=4))
    add_text(ax, x, y + 1.05, "New study", color=INK, fontsize=8.8, weight="bold")
    beaddata = ["#E8C35A", "#D7A52F", "#E8C35A", "#D7A52F", "#E8C35A"]
    for i, col in enumerate(beaddata):
        xx = x - 1.65 + i * 0.82
        bead(ax, xx, y - 1.45, 0.42, col, "", fs=6.8, z=7, check=True)
    add_text(ax, x, y - 3.75, "a few labeled peptides", color=GREY, fontsize=7.8)


def draw_prediction_card(ax, x=91.0, y=25.0):
    ax.add_patch(FancyBboxPatch((x - 5.4, y - 3.4), 10.8, 6.6,
                                boxstyle="round,pad=0.02,rounding_size=0.35",
                                facecolor=WHITE, edgecolor=OUTP,
                                linewidth=1.2, zorder=4))
    ax.add_patch(FancyBboxPatch((x - 5.4, y + 2.3), 10.8, 0.9,
                                boxstyle="round,pad=0.02,rounding_size=0.3",
                                facecolor=OUTP_LIGHT, edgecolor="none", zorder=5))
    add_text(ax, x, y + 2.76, "study-specific prediction", color=OUTP,
             fontsize=8.6, weight="bold")
    add_text(ax, x - 3.4, y + 0.55, "p_s", color=OUTP, fontsize=13.0, weight="bold")
    # Interval bar.
    y0 = y - 1.35
    ax.plot([x - 3.4, x + 4.1], [y0, y0], color="#BFC8C2", lw=1.1, zorder=5)
    ax.add_patch(FancyBboxPatch((x - 1.4, y0 - 0.28), 2.6, 0.56,
                                boxstyle="round,pad=0.0,rounding_size=0.25",
                                facecolor=OUTP_LIGHT, edgecolor="none", zorder=6))
    ax.add_patch(Circle((x - 0.35, y0), 0.30, facecolor=OUTP, edgecolor=WHITE,
                        linewidth=0.8, zorder=7))
    ax.plot([x - 1.4, x - 1.4], [y0 - 0.35, y0 + 0.35], color=OUTP, lw=1.0, zorder=6)
    ax.plot([x + 1.2, x + 1.2], [y0 - 0.35, y0 + 0.35], color=OUTP, lw=1.0, zorder=6)
    add_text(ax, x, y - 2.55, "95% interval", color=GREY, fontsize=7.8)


# --------------------------------------------------------------------------- main
def main():
    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.set_aspect("equal")
    ax.axis("off")

    # Soft halos behind the five visual beats.
    for x, col, w, h in [
        (8.5, SEQ, 15.0, 22.0),
        (27.0, CTX, 15.0, 29.0),
        (46.5, FUSE, 12.0, 18.0),
        (64.5, STUDY, 18.0, 20.0),
        (88.0, OUTP, 18.0, 28.0),
    ]:
        halo(ax, x, 27.5, w, h, col)

    # Top story labels.
    stage_header(ax, 8.5, 1, "Peptide", SEQ)
    stage_header(ax, 27.0, 2, "Inputs", CTX)
    stage_header(ax, 46.5, 3, "Fusion", FUSE)
    stage_header(ax, 64.0, 4, "Calibration", STUDY)
    stage_header(ax, 86.5, 5, "Prediction", OUTP)

    # 1. Peptide chain.
    draw_peptide_chain(ax)

    # 2. Model and context icons.
    draw_esm(ax)
    draw_context(ax)

    # 3. Two streams into the feature-fusion node.
    curved_arrow(ax, (15.6, 27.6), (22.0, 35.4), SEQ, rad=0.16, lw=2.4)
    curved_arrow(ax, (31.9, 36.0), (45.0, 28.6), SEQ, rad=0.14, lw=3.0)
    curved_arrow(ax, (32.0, 20.6), (45.0, 25.8), CTX, rad=-0.15, lw=3.0)
    add_text(ax, 37.2, 34.2, "mean + MLP", color=SEQ, fontsize=7.8, rotation=18)
    add_text(ax, 37.2, 22.6, "context encoder", color=CTX, fontsize=7.8, rotation=-14)
    add_text(ax, 45.2, 31.0, "peptide\nscore", color=SEQ, fontsize=7.4, ha="center")
    add_text(ax, 45.2, 18.3, "context\nvector", color=CTX, fontsize=7.4, ha="center")
    draw_fusion(ax)

    # 4. Prior-to-posterior study-effect plot.
    draw_prior_posterior(fig)
    add_text(ax, 65.0, 45.2, "study effect b_s", color=STUDY, fontsize=9.2,
             weight="bold")
    # m labeled peptides, left of the plot.
    for i in range(5):
        xx = 51.6 + i * 0.95
        bead(ax, xx, 37.0, 0.60, GOLD if i % 2 == 0 else "#D7A52F", "",
             fs=6.8, z=7, check=True)
    add_text(ax, 51.0, 34.5, "m labels", color=STUDY, fontsize=8.0, weight="bold", ha="left")
    add_text(ax, 51.0, 32.5, "new study", color=GREY, fontsize=7.0, ha="left")
    curved_arrow(ax, (55.55, 37.0), (57.2, 37.0), STUDY, lw=1.5, ms=8)

    # 5. Study-effect posterior and hierarchical fusion.
    curved_arrow(ax, (67.0, 32.0), (73.6, 27.4), STUDY, rad=0.10, lw=2.6)
    curved_arrow(ax, (49.5, 27.2), (73.6, 26.8), FUSE, rad=0.02, lw=3.4)
    draw_hierarchical_node(ax)
    curved_arrow(ax, (76.9, 26.8), (85.2, 25.1), OUTP, rad=-0.08, lw=2.8)

    # 6. New study and final prediction.
    draw_new_study(ax)
    draw_prediction_card(ax)
    curved_arrow(ax, (85.0, 33.8), (87.9, 28.2), OUTP, rad=0.16, lw=1.8, ls=(0, (3, 3)))

    # Bottom narrative line.
    add_text(ax, 50.0, 5.0,
             "peptide  →  ESM-2 + context  →  feature fusion  →  prior → posterior  →  study-specific prediction",
             color=GREY, fontsize=8.6)

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT_PNG, dpi=1000, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("[done]", OUT_PNG)


if __name__ == "__main__":
    main()
