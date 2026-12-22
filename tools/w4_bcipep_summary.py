#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarise the Bcipep second-database validation.

Reads the predictions and calibration-budget artifacts already produced by
``w4_bcipep_external.py`` and ``w4_calib_budget_*`` and writes compact tables
for the report/manuscript.  No model is retrained.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import w4_hier_bootstrap as HB  # noqa: E402

T = os.path.join(ROOT, "methods_results", "w4_bcipep_external")
CI = os.path.join(ROOT, "methods_results", "w4_calib_budget_ci_bcipep_n10")
BASE = os.path.join(ROOT, "methods_results", "w4_calib_budget_baselines_bcipep_n10")
MODELS = {
    "esm_hbm_ens": "ESM-mean HBM",
    "esm_only_ens": "ESM-only MLP",
    "esm_ctx_nore_ens": "ESM+context, no RE",
    "std_mlp_ens": "Standard MLP (ESM+context)",
    "meta_only": "Meta-only LR",
}


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    d = pd.read_csv(os.path.join(T, "predictions.csv"), encoding="utf-8-sig")
    keys = [k for k in MODELS if k in d.columns]
    point = {}
    for k in keys:
        p = d[k].values
        m = {kind: HB.metric(d.y.values, p, kind)
             for kind in ("auc", "ap", "brier", "nll", "ece", "slope")}
        m["within_study_auc"], m["n_within_study"] = HB.macro_auc(
            d.y.values, p, d.study.values, min_n=5)
        point[k] = m
    bm = HB.bootstrap_metrics(d, keys, n_boot=1000, seed=917)
    rows = []
    for k in keys:
        r = {"model": k, "model_label": MODELS[k]}
        for metric in ("auc", "ap", "brier", "nll", "ece", "slope"):
            r[metric] = point[k][metric]
            r[f"{metric}_lo"] = bm["metrics"][k][metric]["lo"]
            r[f"{metric}_hi"] = bm["metrics"][k][metric]["hi"]
        r["within_study_auc"] = point[k]["within_study_auc"]
        r["n_within_study"] = point[k]["n_within_study"]
        rows.append(r)
    tab = pd.DataFrame(rows)
    # cohort-level coverage (main model only)
    cg = pd.read_csv(os.path.join(T, "coverage.csv"), encoding="utf-8-sig")
    cov = HB.bootstrap_coverage(cg, n_boot=1000, seed=917)
    tab["coverage"] = np.nan
    tab["coverage_lo"] = np.nan
    tab["coverage_hi"] = np.nan
    tab["coverage_n10"] = np.nan
    tab["coverage_n10_lo"] = np.nan
    tab["coverage_n10_hi"] = np.nan
    i = tab.index[tab.model == "esm_hbm_ens"][0]
    tab.loc[i, "coverage"] = float(cg.covered.mean())
    tab.loc[i, "coverage_lo"] = cov["lo"]
    tab.loc[i, "coverage_hi"] = cov["hi"]
    tab.loc[i, "coverage_n10"] = float(cg.loc[cg.n >= 10, "covered"].mean())
    tab.loc[i, "coverage_n10_lo"] = cov["lo_n10"]
    tab.loc[i, "coverage_n10_hi"] = cov["hi_n10"]
    tab.to_csv(os.path.join(T, "bcipep_model_table.csv"), index=False,
               encoding="utf-8-sig")
    lines = ["# Bcipep external validation (second database)", "",
             "Point estimates with study-cluster bootstrap 95% CIs (B=1000, seed 917). "
             "Labels are Bcipep immunogenicity categories; study = citation.", "",
             "| Model | AUC | Brier | NLL | ECE | Coverage | n>=10 coverage | within-study AUC |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def cov_cell(v, lo, hi):
        if pd.isna(v):
            return "—"
        return f"{fmt(v)} [{fmt(lo)}, {fmt(hi)}]"

    for _, r in tab.iterrows():
        lines.append(
            f"| {r.model_label} | {fmt(r.auc)} [{fmt(r.auc_lo)}, {fmt(r.auc_hi)}] | "
            f"{fmt(r.brier)} [{fmt(r.brier_lo)}, {fmt(r.brier_hi)}] | "
            f"{fmt(r.nll)} [{fmt(r.nll_lo)}, {fmt(r.nll_hi)}] | "
            f"{fmt(r.ece)} [{fmt(r.ece_lo)}, {fmt(r.ece_hi)}] | "
            f"{cov_cell(r.coverage, r.coverage_lo, r.coverage_hi)} | "
            f"{cov_cell(r.coverage_n10, r.coverage_n10_lo, r.coverage_n10_hi)} | "
            f"{fmt(r.within_study_auc)} |")
    lines.append("")
    with open(os.path.join(T, "bcipep_model_table.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines))

    # calibration-budget compact tables
    b = pd.read_csv(os.path.join(CI, "curve.csv"), encoding="utf-8-sig")
    lines = ["# Bcipep calibration budget (n>=10, 13 studies, 305 peptides)", "",
             "Split means [study-bootstrap 95% CI] (B=1000).", "",
             "| m | Brier | ECE | macro |bias| | coverage |",
             "|--:|---:|---:|---:|---:|"]
    for m in sorted(b.m.unique()):
        r = {}
        for metric, label in (("brier_row", "brier"), ("ece_row", "ece"),
                              ("study_macro_abs_bias", "bias"),
                              ("coverage", "coverage")):
            x = b[(b.m == m) & (b.metric == metric)].iloc[0]
            r[label] = f"{x.split_mean:.3f} [{x.boot_lo:.3f}, {x.boot_hi:.3f}]"
        lines.append(f"| {int(m)} | {r['brier']} | {r['ece']} | {r['bias']} | "
                     f"{r['coverage']} |")
    lines.append("")
    with open(os.path.join(T, "bcipep_budget_table.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("[done]", T)


if __name__ == "__main__":
    main()
