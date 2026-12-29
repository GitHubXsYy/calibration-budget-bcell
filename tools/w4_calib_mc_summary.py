#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarise the MC calibration-budget reruns for the CBAC manuscript.

Writes report/W4_CALIB_MC_RESULTS_2026-12-20.md.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MR = ROOT / "methods_results"
OUT = ROOT / "report" / "W4_CALIB_MC_RESULTS_2026-12-20.md"

FILES = {
    "ci": MR / "w4_calib_budget_ci_mc" / "metrics.json",
    "ci_min10": MR / "w4_calib_budget_ci_min10_mc" / "metrics.json",
    "ci_strict": MR / "w4_calib_budget_ci_strict_mc" / "metrics.json",
    "base": MR / "w4_calib_budget_baselines_mc" / "metrics.json",
    "temporal": MR / "w4_calib_budget_ci_temporal_mc" / "metrics.json",
    "temporal_min10": MR / "w4_calib_budget_ci_temporal_min10_mc" / "metrics.json",
    "temporal_strict": MR / "w4_calib_budget_ci_temporal_strict_mc" / "metrics.json",
    "temporal_2018": MR / "w4_calib_budget_ci_temporal_2018_mc" / "metrics.json",
    "temporal_base": MR / "w4_calib_budget_baselines_temporal_mc" / "metrics.json",
    "temporal_base_2018": MR / "w4_calib_budget_baselines_temporal_2018_mc" / "metrics.json",
    "bcipep": MR / "w4_calib_budget_ci_bcipep_n10_mc" / "metrics.json",
    "bcipep_both": MR / "w4_calib_budget_ci_bcipep_both_n10_mc" / "metrics.json",
    "bcipep_base": MR / "w4_calib_budget_baselines_bcipep_n10_mc" / "metrics.json",
    "tau2": MR / "w4_calib_tau2_mc" / "metrics.json",
    "tau3": MR / "w4_calib_tau3_mc" / "metrics.json",
    "tau5": MR / "w4_calib_tau5_mc" / "metrics.json",
    "sim": MR / "w4_calib_simulation_prior15_mc" / "curve.csv",
    "sim_meta": MR / "w4_calib_simulation_prior15_mc" / "metrics.json",
    "val": MR / "w4_calib_coverage_validation" / "summary.csv",
    "val_stab": MR / "w4_calib_coverage_validation" / "stability.csv",
}


def J(key):
    return json.load(open(FILES[key], encoding="utf-8"))


def ci(d, model, m, metric):
    s = d["split_summary"][model][str(m)][metric]
    b = d["bootstrap"][model][str(m)][metric]
    return s["mean"], b["lo"], b["hi"]


def ci_fmt(d, model, m, metric, digits=3):
    mean, lo, hi = ci(d, model, m, metric)
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def base(d, meth, model, m, metric):
    s = d["split_summary"][meth][model][str(m)][metric]
    b = d["bootstrap"][meth][model][str(m)][metric]
    return s["mean"], b["lo"], b["hi"]


def base_fmt(d, meth, model, m, metric, digits=3):
    mean, lo, hi = base(d, meth, model, m, metric)
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def base_point(d, meth, model, m, metric, digits=3):
    s = d["split_summary"][meth][model][str(m)][metric]
    return f"{s['mean']:.{digits}f}"


def paired(d, kind, a, b, model, m, metric, digits=3):
    key = f"{a}_minus_{b}" if kind == "method" else None
    if kind == "method":
        x = d["paired_diff"]["method_diff"][key][model][str(m)][metric]
    elif kind == "vs_m0":
        # baselines structure: paired_diff.vs_m0.method.model.m.metric
        x = d["paired_diff"]["vs_m0"][a][model][str(m)][metric]
    else:
        # CI structure: paired_diff.vs_m0.model.m.metric
        x = d["paired_diff"]["vs_m0"][a][str(m)][metric]
    return f"{x['point']:+.{digits}f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"


def table(rows, header):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    L = []
    L.append("# Calibration-budget Monte Carlo rerun results (2026-12-20)")
    L.append("")
    L.append("All calibration-budget coverage values below use the new Monte "
             "Carlo definition (study-level predictive-interval coverage, "
             "n_draw=2000, separate seed streams; 200 splits, study-cluster "
             "bootstrap B=1000, seed 917).  Legacy normal-approximation results "
             "remain in the original `w4_calib_budget_*` directories.")
    L.append("")

    d = J("ci")
    L.append("## 1. Same-period external calibration budget (ESM-mean HBM)")
    L.append("")
    rows = []
    for m in d["ms"]:
        rows.append([
            m,
            ci_fmt(d, "esm_hbm", m, "brier_row"),
            base_fmt(J("base"), "hier", "esm_hbm", m, "nll_row"),
            ci_fmt(d, "esm_hbm", m, "ece_row"),
            ci_fmt(d, "esm_hbm", m, "coverage"),
            ci_fmt(d, "esm_hbm", m, "interval_width"),
        ])
    L.append(table(rows, ["m", "Brier", "NLL", "ECE", "coverage", "width"]))
    L.append("")
    L.append("### HAC-Net full backbone")
    L.append("")
    rows = []
    for m in d["ms"]:
        rows.append([
            m,
            ci_fmt(d, "full", m, "brier_row"),
            base_fmt(J("base"), "hier", "full", m, "nll_row"),
            ci_fmt(d, "full", m, "ece_row"),
            ci_fmt(d, "full", m, "coverage"),
            ci_fmt(d, "full", m, "interval_width"),
        ])
    L.append(table(rows, ["m", "Brier", "NLL", "ECE", "coverage", "width"]))
    L.append("")
    L.append("### Paired m=5 / m=10 vs m=0 (ESM-mean HBM)")
    L.append("")
    rows = []
    for m in (5, 10):
        for metric in ("brier_row", "ece_row", "coverage", "interval_width"):
            rows.append([m, metric, paired(d, "vs0", "esm_hbm", None,
                                           "esm_hbm", m, metric)])
        rows.append([m, "nll_row", paired(
            J("base"), "vs_m0", "hier", None, "esm_hbm", m,
            "nll_row")])
    L.append(table(rows, ["m", "metric", "difference [95% CI]"]))
    L.append("")

    db = J("base")
    L.append("## 2. Same-period calibration-budget baselines (ESM-mean HBM)")
    L.append("")
    rows = []
    for m in db["ms"]:
        rows.append([
            m,
            base_point(db, "hier", "esm_hbm", m, "brier_row"),
            base_point(db, "mle", "esm_hbm", m, "brier_row"),
            base_point(db, "mle_post", "esm_hbm", m, "brier_row"),
            base_point(db, "global_platt", "esm_hbm", m, "brier_row"),
            base_point(db, "hier", "esm_hbm", m, "coverage"),
            base_point(db, "mle", "esm_hbm", m, "coverage"),
            base_point(db, "mle_post", "esm_hbm", m, "coverage"),
            base_point(db, "global_platt", "esm_hbm", m, "coverage"),
        ])
    L.append(table(rows, ["m", "Hier Brier", "MLE Brier", "MLE-post Brier",
                          "Global Brier", "Hier cov", "MLE cov",
                          "MLE-post cov", "Global cov"]))
    L.append("")
    rows = []
    for m in db["ms"]:
        rows.append([
            m,
            base_point(db, "hier", "esm_hbm", m, "nll_row"),
            base_point(db, "mle", "esm_hbm", m, "nll_row"),
            base_point(db, "mle_post", "esm_hbm", m, "nll_row"),
            base_point(db, "global_platt", "esm_hbm", m, "nll_row"),
            base_point(db, "hier", "esm_hbm", m, "ece_row"),
            base_point(db, "mle", "esm_hbm", m, "ece_row"),
            base_point(db, "mle_post", "esm_hbm", m, "ece_row"),
            base_point(db, "global_platt", "esm_hbm", m, "ece_row"),
        ])
    L.append(table(rows, ["m", "Hier NLL", "MLE NLL", "MLE-post NLL",
                          "Global NLL", "Hier ECE", "MLE ECE",
                          "MLE-post ECE", "Global ECE"]))
    L.append("")
    rows = []
    for m in db["ms"]:
        rows.append([
            m,
            base_point(db, "hier", "esm_hbm", m, "interval_width"),
            base_point(db, "mle", "esm_hbm", m, "interval_width"),
            base_point(db, "mle_post", "esm_hbm", m, "interval_width"),
            base_point(db, "global_platt", "esm_hbm", m, "interval_width"),
        ])
    L.append(table(rows, ["m", "Hier width", "MLE width", "MLE-post width",
                          "Global width"]))
    L.append("")
    L.append("### Paired contrasts (ESM-mean HBM)")
    L.append("")
    rows = []
    for pair in (("hier", "mle"), ("hier", "mle_post"),
                 ("mle", "mle_post"), ("hier", "global_platt")):
        for m in (1, 2, 5, 10):
            if m not in db["ms"]:
                continue
            for metric in ("brier_row", "nll_row", "ece_row", "coverage"):
                rows.append([
                    f"{pair[0]} - {pair[1]}", m, metric,
                    paired(db, "method", pair[0], pair[1], "esm_hbm", m,
                           metric),
                ])
    L.append(table(rows, ["contrast", "m", "metric", "difference [95% CI]"]))
    L.append("")
    L.append("### MLE numerical diagnostics (same-period, ESM-mean HBM)")
    L.append("")
    rows = []
    for m in db["ms"]:
        if m == 0:
            continue
        x = db["diagnostics"]["esm_hbm"][str(m)]
        rows.append([
            m, x["n_study_splits"],
            f"{x['a_at_bound_rate']:.3f}",
            f"{x['var_capped_rate']:.3f}",
            f"{x['all_same_labels_rate']:.3f}",
        ])
    L.append(table(rows, ["m", "study-splits", "|a|>=9.9 rate",
                          "var capped rate", "all-same labels rate"]))
    L.append("")

    # Temporal and Bcipep summaries.
    L.append("## 3. Temporal and Bcipep (MC coverage)")
    L.append("")
    for label, key, base_key in (
        ("Temporal >2015, historical-trained (n>=20)", "temporal",
         "temporal_base"),
        ("Bcipep n>=10, 13 citations", "bcipep", "bcipep_base"),
    ):
        dt = J(key)
        dbt = J(base_key)
        L.append(f"### {label}")
        L.append("")
        rows = []
        for m in dt["ms"]:
            rows.append([
                m,
                ci_fmt(dt, "esm_hbm", m, "brier_row"),
                base_fmt(dbt, "hier", "esm_hbm", m, "nll_row"),
                ci_fmt(dt, "esm_hbm", m, "ece_row"),
                ci_fmt(dt, "esm_hbm", m, "coverage"),
                ci_fmt(dt, "esm_hbm", m, "interval_width"),
            ])
        L.append(table(rows, ["m", "Brier", "NLL", "ECE", "coverage", "width"]))
        L.append("")
        rows = []
        for m in dbt["ms"]:
            rows.append([
                m,
                base_point(dbt, "hier", "esm_hbm", m, "brier_row"),
                base_point(dbt, "mle", "esm_hbm", m, "brier_row"),
                base_point(dbt, "mle_post", "esm_hbm", m, "brier_row"),
                base_point(dbt, "global_platt", "esm_hbm", m, "brier_row"),
                base_point(dbt, "hier", "esm_hbm", m, "nll_row"),
                base_point(dbt, "mle", "esm_hbm", m, "nll_row"),
                base_point(dbt, "mle_post", "esm_hbm", m, "nll_row"),
                base_point(dbt, "global_platt", "esm_hbm", m, "nll_row"),
                base_point(dbt, "hier", "esm_hbm", m, "coverage"),
                base_point(dbt, "mle", "esm_hbm", m, "coverage"),
                base_point(dbt, "mle_post", "esm_hbm", m, "coverage"),
                base_point(dbt, "global_platt", "esm_hbm", m, "coverage"),
            ])
        L.append(table(rows, ["m", "Hier Brier", "MLE Brier",
                              "MLE-post Brier", "Global Brier", "Hier NLL",
                              "MLE NLL", "MLE-post NLL", "Global NLL",
                              "Hier cov", "MLE cov", "MLE-post cov",
                              "Global cov"]))
        L.append("")
        rows = []
        for pair in (("hier", "mle"), ("hier", "mle_post"),
                     ("hier", "global_platt")):
            for m in (1, 5):
                if m not in dbt["ms"]:
                    continue
                for metric in ("brier_row", "nll_row", "coverage"):
                    rows.append([
                        f"{pair[0]} - {pair[1]}", m, metric,
                        paired(dbt, "method", pair[0], pair[1], "esm_hbm",
                               m, metric),
                    ])
        L.append(table(rows, ["contrast", "m", "metric",
                              "difference [95% CI]"]))
        L.append("")

    L.append("### Temporal sensitivity cohorts (MC coverage)")
    L.append("")
    rows = []
    for label, key in (
        ("2015 n>=20 (23 studies)", "temporal"),
        ("2015 n>=10 (33 studies)", "temporal_min10"),
        ("2015 strict n>=20 (13 studies)", "temporal_strict"),
        ("2018 n>=20 (19 studies)", "temporal_2018"),
    ):
        dt = J(key)
        row = [label]
        for m in (0, 5, 10):
            mean, lo, hi = ci(dt, "esm_hbm", m, "coverage")
            row.append(f"{mean:.3f} [{lo:.3f}, {hi:.3f}]")
        rows.append(row)
    L.append(table(rows, ["cohort", "m=0 coverage", "m=5 coverage",
                          "m=10 coverage"]))
    L.append("")
    rows = []
    for label, key in (
        ("2015 n>=20", "temporal"),
        ("2015 n>=10", "temporal_min10"),
        ("2015 strict", "temporal_strict"),
        ("2018 n>=20", "temporal_2018"),
    ):
        dt = J(key)
        row = [label]
        for m in (0, 5, 10):
            mean, lo, hi = ci(dt, "esm_hbm", m, "brier_row")
            row.append(f"{mean:.3f}")
        rows.append(row)
    L.append(table(rows, ["cohort", "m=0 Brier", "m=5 Brier", "m=10 Brier"]))
    L.append("")

    L.append("### Simulation (prior tau=1.5, tau_true=3.0)")
    L.append("")
    sim = pd.read_csv(FILES["sim"], encoding="utf-8-sig")
    for m in (0, 1, 5, 10):
        sub = sim[(sim.tau_true == 3.0) & (sim.m == m)]
        vals = {(r.method, r.metric): r["mean"] for _, r in sub.iterrows()}
        L.append(
            f"- m={m}: " +
            ", ".join(
                f"{meth} Brier {vals[(meth, 'brier_row')]:.3f}, coverage "
                f"{vals[(meth, 'coverage')]:.3f}"
                for meth in ("pop", "hier", "mle", "mle_post",
                             "global_platt")
                if (meth, "brier_row") in vals
            ) + "."
        )
    L.append("")

    L.append("### Prior-variance sensitivity (MC coverage, ESM-mean HBM)")
    L.append("")
    rows = []
    for label, key in (("1.44", "ci"), ("2", "tau2"), ("3", "tau3"),
                       ("5", "tau5")):
        dt = J(key)
        row = [label]
        for m in (1, 5, 10):
            mean, lo, hi = ci(dt, "esm_hbm", m, "coverage")
            row.append(f"{mean:.3f}")
        rows.append(row)
    L.append(table(rows, ["tau", "m=1 coverage", "m=5 coverage",
                          "m=10 coverage"]))
    L.append("")

    L.append("### Small-scale validation (50 splits; normal vs MC)")
    L.append("")
    val = pd.read_csv(FILES["val"], encoding="utf-8-sig")
    L.append(val.to_string(index=False))
    L.append("")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print("[written]", OUT)


if __name__ == "__main__":
    main()
