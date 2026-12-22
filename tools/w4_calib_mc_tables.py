#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate markdown rows for the updated calibration-budget tables."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MR = ROOT / "methods_results"


def load(name):
    return json.load(open(MR / name / "metrics.json", encoding="utf-8"))


def bfmt(d, meth, model, m, metric):
    s = d["split_summary"][meth][model][str(m)][metric]
    b = d["bootstrap"][meth][model][str(m)][metric]
    return f"{s['mean']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"


def bp(d, meth, model, m, metric):
    x = d["paired_diff"]["method_diff"][f"{meth[0]}_minus_{meth[1]}"][
        model][str(m)][metric]
    return f"{x['point']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"


def cpa(d, model, m, metric):
    x = d["paired_diff"]["vs_m0"][model][str(m)][metric]
    return f"{x['point']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"


def main():
    d = load("w4_calib_budget_baselines_mc")
    ci = load("w4_calib_budget_ci_mc")
    ms = d["ms"]

    print("## S4c coverage (baselines)")
    print("| m | Hierarchical | Study MLE | Global Platt |")
    print("|---:|---:|---:|---:|")
    for m in ms:
        print(f"| {m} | {bfmt(d,'hier','esm_hbm',m,'coverage')} | "
              f"{bfmt(d,'mle','esm_hbm',m,'coverage')} | "
              f"{bfmt(d,'global_platt','esm_hbm',m,'coverage')} |")

    print("\n## S4e integrated-MLE sensitivity (ESM-mean HBM)")
    print("| m | MLE Brier | MLE-int Brier | MLE NLL | MLE-int NLL | "
          "MLE ECE | MLE-int ECE | coverage | width |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in ms:
        print(
            f"| {m} | {bfmt(d,'mle','esm_hbm',m,'brier_row')} | "
            f"{bfmt(d,'mle_post','esm_hbm',m,'brier_row')} | "
            f"{bfmt(d,'mle','esm_hbm',m,'nll_row')} | "
            f"{bfmt(d,'mle_post','esm_hbm',m,'nll_row')} | "
            f"{bfmt(d,'mle','esm_hbm',m,'ece_row')} | "
            f"{bfmt(d,'mle_post','esm_hbm',m,'ece_row')} | "
            f"{bfmt(d,'mle','esm_hbm',m,'coverage')} | "
            f"{bfmt(d,'mle','esm_hbm',m,'interval_width')} |")

    print("\n## S4f MLE diagnostics (ESM-mean HBM)")
    print("| m | study-splits | \\|a\\| at bound | variance capped | "
          "all-same labels |")
    print("|---:|---:|---:|---:|---:|")
    for m in ms:
        if m == 0:
            continue
        x = d["diagnostics"]["esm_hbm"][str(m)]
        print(f"| {m} | {x['n_study_splits']} | "
              f"{x['a_at_bound_rate']*100:.1f}% | "
              f"{x['var_capped_rate']*100:.1f}% | "
              f"{x['all_same_labels_rate']*100:.1f}% |")

    print("\n## S4g widths (ESM-mean HBM)")
    print("| m | Hierarchical | Study MLE | MLE integrated | Global Platt |")
    print("|---:|---:|---:|---:|---:|")
    for m in ms:
        print(
            f"| {m} | {bfmt(d,'hier','esm_hbm',m,'interval_width')} | "
            f"{bfmt(d,'mle','esm_hbm',m,'interval_width')} | "
            f"{bfmt(d,'mle_post','esm_hbm',m,'interval_width')} | "
            f"{bfmt(d,'global_platt','esm_hbm',m,'interval_width')} |")

    print("\n## Paired hier - MLE integrated (ESM-mean HBM)")
    print("| m | dBrier | dNLL | dECE | dcov |")
    print("|---:|---:|---:|---:|---:|")
    for m in ms:
        print(f"| {m} | "
              f"{bp(d,('hier','mle_post'),'esm_hbm',m,'brier_row')} | "
              f"{bp(d,('hier','mle_post'),'esm_hbm',m,'nll_row')} | "
              f"{bp(d,('hier','mle_post'),'esm_hbm',m,'ece_row')} | "
              f"{bp(d,('hier','mle_post'),'esm_hbm',m,'coverage')} |")

    print("\n## Same-period budget paired vs m0 (CI, ESM-mean HBM)")
    print("| m | dBrier | dNLL(base hier) | dcov | dwidth |")
    print("|---:|---:|---:|---:|---:|")
    for m in ms:
        nll = d["paired_diff"]["vs_m0"]["hier"]["esm_hbm"][str(m)]["nll_row"]
        print(f"| {m} | {cpa(ci,'esm_hbm',m,'brier_row')} | "
              f"{nll['point']:+.3f} [{nll['lo']:+.3f}, {nll['hi']:+.3f}] | "
              f"{cpa(ci,'esm_hbm',m,'coverage')} | "
              f"{cpa(ci,'esm_hbm',m,'interval_width')} |")


if __name__ == "__main__":
    main()
