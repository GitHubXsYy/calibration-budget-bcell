#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Collect the temporal-external results into review tables.

Reads the artifacts written by ``w4_temporal_external.py`` and the
calibration-budget scripts, computes study-bootstrap coverage CIs from the saved
coverage-group files, and writes compact CSV/Markdown tables under
``methods_results/w4_temporal_external/``.

Outputs:
  temporal_main_table.csv / .md
  temporal_budget_ci_table.csv / .md
  temporal_budget_baseline_table.csv / .md
  temporal_2018_sensitivity.csv / .md (if the 2018 run exists)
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

OUT = os.path.join(ROOT, "methods_results", "w4_temporal_external")
METRICS = ("auc", "ap", "brier", "nll", "ece", "slope")


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def metric_row(tag, path, coverage_path, tau=None):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    p = m["point"]
    boot = m["bootstrap"].get("esm_hbm", m["bootstrap"])
    row = {
        "dataset": tag,
        "n": m.get("n"),
        "n_studies": m.get("n_studies"),
        "pos_rate": m.get("pos_rate"),
    }
    for k in METRICS:
        row[k] = p.get(k)
        if k in boot:
            row[f"{k}_lo"] = boot[k]["lo"]
            row[f"{k}_hi"] = boot[k]["hi"]
    row["within_study_auc"] = p.get("within_study_auc")
    row["n_within_study"] = p.get("n_within_study")
    row["macro_family_auc"] = p.get("macro_family_auc")
    row["n_macro_family"] = p.get("n_macro_family")
    if coverage_path and os.path.exists(coverage_path):
        cg = pd.read_csv(coverage_path, encoding="utf-8-sig")
        ci = HB.bootstrap_coverage(cg, n_boot=1000, seed=917)
        row["coverage"] = float(cg.covered.mean())
        row["coverage_lo"] = ci["lo"]
        row["coverage_hi"] = ci["hi"]
        row["coverage_n10"] = float(cg.loc[cg.n >= 10, "covered"].mean())
        row["coverage_n10_lo"] = ci["lo_n10"]
        row["coverage_n10_hi"] = ci["hi_n10"]
        row["n_groups_n10"] = int((cg.n >= 10).sum())
    if tau is not None:
        row["tau"] = tau
    return row


def write_main():
    with open(os.path.join(OUT, "metrics.json"), encoding="utf-8") as f:
        base = json.load(f)
    rows = [
        metric_row("Temporal >2015 (historical-trained)",
                   os.path.join(OUT, "metrics.json"),
                   os.path.join(OUT, "coverage.csv"), base.get("tau")),
        metric_row("Temporal >2015 strict (unseen family)",
                   os.path.join(OUT, "metrics_strict.json"),
                   os.path.join(OUT, "coverage_strict.csv"), base.get("tau")),
        metric_row("Temporal >2015 (full-trained descriptive)",
                   os.path.join(OUT, "metrics_full_trained_on_same_subset.json"),
                   os.path.join(OUT, "coverage_full_trained.csv")),
    ]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "temporal_main_table.csv"), index=False,
              encoding="utf-8-sig")
    lines = ["# Temporal external validation (ESM-mean HBM)", "",
             "Point estimates with study-cluster bootstrap 95% CIs (B=1000, seed 917). "
             "All future studies are unseen and predicted with the population-average "
             "probability p_pop. The full-trained row is descriptive only: its training "
             "set includes studies published after the cutoff.", ""]
    for _, r in df.iterrows():
        lines += [f"## {r.dataset}", "",
                  f"n={int(r.n)}, studies={int(r.n_studies)}, "
                  f"pos rate={r.pos_rate:.3f}", "",
                  "| Metric | Estimate | 95% CI |", "|---|---:|---|"]
        for k in METRICS + ("within_study_auc", "macro_family_auc"):
            lo, hi = r.get(f"{k}_lo"), r.get(f"{k}_hi")
            ci = f"[{fmt(lo)}, {fmt(hi)}]" if lo is not None and hi is not None else ""
            lines.append(f"| {k} | {fmt(r.get(k))} | {ci} |")
        for k in ("coverage", "coverage_n10"):
            lo, hi = r.get(f"{k}_lo"), r.get(f"{k}_hi")
            ci = f"[{fmt(lo)}, {fmt(hi)}]" if lo is not None and hi is not None else ""
            lines.append(f"| {k} | {fmt(r.get(k))} | {ci} |")
        lines.append("")
    with open(os.path.join(OUT, "temporal_main_table.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines))


def compact_curve(curve_path, out_csv, out_md, title):
    d = pd.read_csv(curve_path, encoding="utf-8-sig")
    rows = []
    for m in sorted(d.m.unique()):
        r = {"m": int(m)}
        for metric, label in (("brier_row", "brier"), ("ece_row", "ece"),
                              ("study_macro_abs_bias", "macro_abs_bias"),
                              ("coverage", "coverage")):
            x = d[(d.m == m) & (d.metric == metric)].iloc[0]
            r[f"{label}_mean"] = x.split_mean
            r[f"{label}_boot_lo"] = x.boot_lo
            r[f"{label}_boot_hi"] = x.boot_hi
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    lines = [f"# {title}", "",
             "Split means (200 random 50/50 splits) with study-bootstrap 95% CIs "
             "(B=1000).", "", "| m | Brier | ECE | macro |bias| | coverage |",
             "|--:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        lines.append(
            f"| {int(r.m)} | {fmt(r.brier_mean)} "
            f"[{fmt(r.brier_boot_lo)}, {fmt(r.brier_boot_hi)}] | "
            f"{fmt(r.ece_mean)} [{fmt(r.ece_boot_lo)}, {fmt(r.ece_boot_hi)}] | "
            f"{fmt(r.macro_abs_bias_mean)} "
            f"[{fmt(r.macro_abs_bias_boot_lo)}, {fmt(r.macro_abs_bias_boot_hi)}] | "
            f"{fmt(r.coverage_mean)} "
            f"[{fmt(r.coverage_boot_lo)}, {fmt(r.coverage_boot_hi)}] |")
    lines.append("")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def baseline_table(path, out_csv, out_md, title):
    d = pd.read_csv(path, encoding="utf-8-sig")
    rows = []
    for m in sorted(d.m.unique()):
        r = {"m": int(m)}
        for meth in ("hier", "mle", "global_platt"):
            for metric, label in (("brier_row", "brier"), ("nll_row", "nll"),
                                  ("ece_row", "ece"), ("coverage", "coverage")):
                x = d[(d.m == m) & (d.method == meth) & (d.metric == metric)].iloc[0]
                r[f"{meth}_{label}"] = x.split_mean
                r[f"{meth}_{label}_lo"] = x.boot_lo
                r[f"{meth}_{label}_hi"] = x.boot_hi
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    lines = [f"# {title}", "",
             "Split means with study-bootstrap 95% CIs (B=1000). Hierarchical = "
             "Gaussian prior; MLE = unpenalised study intercept; Global = one global "
             "Platt calibrator.", "",
             "| m | Hier Brier | MLE Brier | Global Brier | Hier NLL | MLE NLL | "
             "Global NLL | Hier cov | MLE cov | Global cov |",
             "|--:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def cell(r, k):
        return f"{fmt(r[k])} [{fmt(r[k+'_lo'])}, {fmt(r[k+'_hi'])}]"
    for _, r in df.iterrows():
        lines.append(
            f"| {int(r.m)} | {cell(r, 'hier_brier')} | {cell(r, 'mle_brier')} | "
            f"{cell(r, 'global_platt_brier')} | {cell(r, 'hier_nll')} | "
            f"{cell(r, 'mle_nll')} | {cell(r, 'global_platt_nll')} | "
            f"{fmt(r.hier_coverage)} | {fmt(r.mle_coverage)} | "
            f"{fmt(r.global_platt_coverage)} |")
    lines.append("")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    write_main()
    compact_curve(
        os.path.join(ROOT, "methods_results", "w4_calib_budget_ci_temporal",
                     "curve.csv"),
        os.path.join(OUT, "temporal_budget_ci_table.csv"),
        os.path.join(OUT, "temporal_budget_ci_table.md"),
        "Temporal calibration budget: n>=20 (23 studies, 3,858 peptides)")
    baseline_table(
        os.path.join(ROOT, "methods_results",
                     "w4_calib_budget_baselines_temporal", "curve.csv"),
        os.path.join(OUT, "temporal_budget_baseline_table.csv"),
        os.path.join(OUT, "temporal_budget_baseline_table.md"),
        "Temporal calibration-budget baselines: n>=20 (23 studies, 3,858 peptides)")
    # Optional 2018-cutoff sensitivity.
    if os.path.exists(os.path.join(ROOT, "methods_results",
                                   "w4_temporal_external_2018", "metrics.json")):
        m2018 = os.path.join(ROOT, "methods_results",
                             "w4_temporal_external_2018")
        df = pd.DataFrame([
            metric_row("Temporal >2018 (historical-trained)",
                       os.path.join(m2018, "metrics.json"),
                       os.path.join(m2018, "coverage.csv")),
            metric_row("Temporal >2018 strict (unseen family)",
                       os.path.join(m2018, "metrics_strict.json"),
                       os.path.join(m2018, "coverage_strict.csv")),
        ])
        df.to_csv(os.path.join(OUT, "temporal_2018_sensitivity.csv"), index=False,
                  encoding="utf-8-sig")
        lines = ["# Temporal external validation: 2018 cutoff sensitivity", "",
                 "Train <=2018, external >2018; ESM-mean HBM with three seeds.",
                 "", "| Dataset | n | Studies | Pos rate | AUC | Brier | NLL | ECE | "
                 "Coverage | n>=10 coverage |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in df.iterrows():
            lines.append(
                f"| {r.dataset} | {int(r.n)} | {int(r.n_studies)} | "
                f"{fmt(r.pos_rate)} | {fmt(r.auc)} | {fmt(r.brier)} | "
                f"{fmt(r.nll)} | {fmt(r.ece)} | {fmt(r.coverage)} | "
                f"{fmt(r.coverage_n10)} |")
        lines.append("")
        with open(os.path.join(OUT, "temporal_2018_sensitivity.md"), "w",
                  encoding="utf-8") as f:
            f.write("\n".join(lines))
    print("[done]", OUT)


if __name__ == "__main__":
    main()
