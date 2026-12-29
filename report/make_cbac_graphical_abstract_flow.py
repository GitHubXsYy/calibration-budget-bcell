# -*- coding: utf-8 -*-
"""CBAC Graphical Abstract: concise horizontal 4-stage overview.

Reference size: 1328 x 531 px (width x height), i.e. about 2.5:1.
This figure is drawn at 13.28 cm x 5.31 cm and saved at 1000 dpi, so the PNG is
5228 x 2090 px (same ratio, higher resolution).  This repository copy writes
PNG only; the preparation tree also writes the vector PDF.  It is a
standalone overview, not Figure 1 and not the earlier 2-panel result figure.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1F3864"
GREY = "#6B7280"
BLUE_FILL = "#EAF2FB"
BLUE_EDGE = "#B6CBE4"
GREEN_FILL = "#E8F5E9"
GREEN_EDGE = "#A5C8A8"
METRIC_FILL = "#F1F8E9"
METRIC_EDGE = "#C5E1A5"
BANNER_FILL = "#F8FAFC"
BANNER_EDGE = "#E5E7EB"


def wrapped(text: str, width: int) -> str:
    return textwrap.fill(text, width=width, break_long_words=False,
                         break_on_hyphens=False)


def add_box(ax, x, y, w, h, fill, edge, title, subtitle=None,
            title_size=7.0, subtitle_size=6.0):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=6",
        linewidth=0.8, edgecolor=edge, facecolor=fill, zorder=2,
    ))
    if "\n" in title:
        title_text = "\n".join(wrapped(line, 18) for line in title.splitlines())
    else:
        title_text = wrapped(title, 18)
    if subtitle is None:
        ax.text(x + w / 2, y + h / 2, title_text, ha="center", va="center",
                fontsize=title_size, weight="bold", color=NAVY,
                linespacing=1.15, zorder=3)
    else:
        ax.text(x + w / 2, y + h - 8, title_text, ha="center", va="top",
                fontsize=title_size, weight="bold", color=NAVY,
                linespacing=1.15, zorder=3)
        ax.text(x + w / 2, y + 18, wrapped(subtitle, 21), ha="center",
                va="center", fontsize=subtitle_size, color="#334155",
                linespacing=1.15, zorder=3)


def main():
    fig = plt.figure(figsize=(13.28 / 2.54, 5.31 / 2.54), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 250)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(125, 96, "Calibration budget for B-cell peptide assay prediction "
                     "under study shift",
            ha="center", va="top", fontsize=8.0, weight="bold", color=NAVY)

    # Four stages, left to right.
    add_box(ax, 2, 32, 56, 53, BLUE_FILL, BLUE_EDGE,
            "Heterogeneous B-cell peptide studies",
            subtitle="Sequence · Assay context · Study identity")
    add_box(ax, 63, 32, 56, 53, BLUE_FILL, BLUE_EDGE,
            "ESM-2 peptide score + study-aware hierarchical prior")
    add_box(ax, 124, 32, 56, 53, GREEN_FILL, GREEN_EDGE,
            "Calibration budget: 0 → 1 → 2 → 5 → 10 labels")
    add_box(ax, 185, 32, 56, 53, METRIC_FILL, METRIC_EDGE,
            "Brier\nNLL / ECE\nCoverage")

    for x1, x2 in ((58, 63), (119, 124), (180, 185)):
        ax.add_patch(FancyArrowPatch(
            (x1, 58.5), (x2, 58.5),
            arrowstyle="-|>", mutation_scale=12, linewidth=1.4,
            color=GREY, shrinkA=0, shrinkB=0, zorder=4,
        ))

    # Key result banner.
    ax.add_patch(FancyBboxPatch(
        (2, 4), 239, 18, boxstyle="round,pad=0,rounding_size=6",
        linewidth=0.8, edgecolor=BANNER_EDGE, facecolor=BANNER_FILL, zorder=2,
    ))
    ax.text(121.5, 13,
            "5 labels per study recover most gain: Brier 0.238 → 0.135; "
            "coverage 0.728 → 0.868",
            ha="center", va="center", fontsize=6.8, weight="bold",
            color=NAVY, zorder=3)

    fig.savefig(OUT / "Graphical_Abstract.png", dpi=1000, facecolor="white")
    print("[done]", OUT / "Graphical_Abstract.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
