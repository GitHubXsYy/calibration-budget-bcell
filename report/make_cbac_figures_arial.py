#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Re-render the remaining CBAC main/supplementary figures at 1000 dpi.

Figure 1, Figure 3 and the graphical abstract have their own CBAC scripts.
This wrapper handles Figure 2/4/5 and S1-S4: the original scripts read the
frozen result files and are not changed.  Output goes to figures/ as PNG with
the CBAC file names.
"""
from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "report"))

# module, intermediate base name written by that module, final CBAC name
FIGURES = [
    ("make_calib_budget_ci_figure", "fig21_calib_budget_ci", "Figure2"),
    ("make_temporal_external_figure", "fig26_temporal_external", "Figure4"),
    ("make_bcipep_external_figure", "fig27_bcipep_external", "Figure5"),
    ("make_study_heterogeneity_figure", "fig25_study_heterogeneity", "FigureS1"),
    ("make_calib_budget_simulation_figure", "fig23_calib_budget_simulation", "FigureS2"),
    ("make_calib_budget_tau_figure", "fig24_calib_budget_tau", "FigureS3"),
    ("make_hacnet_ablation_figure_en", "fig17_hacnet_ablation_external_en", "FigureS4"),
]


def main() -> None:
    for module_name, src_base, dst_base in FIGURES:
        module = importlib.import_module(module_name)
        module.OUT = OUT
        # The modules set Microsoft YaHei at import time; override after import.
        plt.rcParams.update({
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.family": "sans-serif",
            "savefig.dpi": 1000,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        })
        module.main()
        src = OUT / f"{src_base}.png"
        dst = OUT / f"{dst_base}.png"
        if not src.exists():
            raise SystemExit(f"missing generated figure: {src}")
        shutil.copyfile(src, dst)
        print("wrote", dst)
        # Remove intermediate PNG/PDF; this repository stores PNG figures only.
        for ext in ("png", "pdf"):
            src = OUT / f"{src_base}.{ext}"
            if src.exists():
                src.unlink()


if __name__ == "__main__":
    main()
