#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Legacy/exploratory external calibration-budget experiment for HAC-Net.

Status: legacy/exploratory.  This early script uses the normal-approximation
coverage helper and is NOT part of the final submitted results.  Final
calibration-budget results come from ``w4_calib_budget_ci.py`` and
``w4_calib_budget_baselines.py`` with ``--coverage mc`` (study-level Monte
Carlo intervals, inverted-CDF quantiles).

For each external study with at least --min-n peptides, randomly split into a
50/50 calibration pool and evaluation set.  Given m calibration peptides, fit a
Gaussian-prior study intercept b_s (prior N(0, tau^2)) on the model fixed part
and evaluate the remaining peptides.  m=0 is the uncalibrated p_pop baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from w4_quant_calib_budget import coverage_normal, ece_rows, fit_b_hbm, gh_expit  # noqa: E402

PRED = os.path.join(ROOT, "methods_results", "w4_hacnet_cohort_external",
                    "predictions.csv")
OUT = os.path.join(ROOT, "methods_results", "w4_hacnet_calib_budget_external")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=PRED)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-n", type=int, default=20)
    ap.add_argument("--ms", default="0,1,2,5,10")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--tau-full", type=float, default=1.44)
    ap.add_argument("--tau-esm", type=float, default=1.45)
    ap.add_argument("--seed", type=int, default=917)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    d = pd.read_csv(args.predictions, encoding="utf-8-sig")
    counts = d.groupby("study").size()
    keep = counts[counts >= args.min_n].index.tolist()
    d = d[d.study.isin(keep)].reset_index(drop=True)
    ms = [int(x) for x in args.ms.split(",")]
    print(f"studies={len(keep)} rows={len(d)} ms={ms}", flush=True)

    rng = np.random.default_rng(args.seed)
    models = {
        "full": {"p": "full_ens", "z0": "full_z0_ens", "tau": args.tau_full},
        "esm_hbm": {"p": "esm_hbm_ens", "z0": "esm_hbm_z0_ens", "tau": args.tau_esm},
    }
    stat_names = ["brier_row", "ece_row", "study_macro_brier", "study_macro_abs_bias",
                  "coverage"]
    res = {name: {m: {k: [] for k in stat_names} for m in ms} for name in models}
    splits = []
    for _ in range(args.splits):
        sp = {}
        for s, g in d.groupby("study"):
            idx = g.index.values.copy()
            rng.shuffle(idx)
            half = len(idx) // 2
            sp[s] = {"eval": idx[:half], "pool": idx[half:]}
        splits.append(sp)

    for rep, sp in enumerate(splits):
        for name, cfg in models.items():
            eta = d[cfg["z0"]].values
            y = d.y.values.astype(float)
            tau = cfg["tau"]
            for m in ms:
                p = np.full(len(d), np.nan)
                covs = []
                for s, g in d.groupby("study"):
                    ev = sp[s]["eval"]
                    pool = sp[s]["pool"]
                    cal = (rng.choice(pool, size=min(m, len(pool)), replace=False)
                           if m > 0 else np.array([], dtype=int))
                    if len(cal) == 0:
                        bmean, bvar = 0.0, tau ** 2
                    else:
                        bmean, bvar = fit_b_hbm(eta[cal], y[cal], np.ones(len(cal)), tau)
                    p[ev] = gh_expit(eta[ev], bmean, bvar)
                    covs.append(coverage_normal(eta[ev], y[ev], np.ones(len(ev)),
                                                bmean, bvar, draws=500, rng=rng))
                pe = p[[i for s in sp for i in sp[s]["eval"]]]
                ye = y[[i for s in sp for i in sp[s]["eval"]]]
                brier = float(np.mean((pe - ye) ** 2))
                ece = ece_rows(pe, ye, np.ones(len(pe)))
                b_s, bias_s = [], []
                for s, g in d.groupby("study"):
                    ev = sp[s]["eval"]
                    ps = p[ev]
                    ys = y[ev]
                    b_s.append(float(np.mean((ps - ys) ** 2)))
                    bias_s.append(abs(ys.mean() - ps.mean()))
                r = res[name][m]
                r["brier_row"].append(brier)
                r["ece_row"].append(ece)
                r["study_macro_brier"].append(float(np.mean(b_s)))
                r["study_macro_abs_bias"].append(float(np.mean(bias_s)))
                r["coverage"].append(float(np.mean(covs)))
        print(f"split {rep+1}/{args.splits} done", flush=True)

    out = {"n_studies": len(keep), "n_rows_kept": int(len(d)), "min_n": args.min_n,
           "ms": ms, "n_splits": args.splits, "results": {}}
    for m in ms:
        out["results"][str(m)] = {}
        for name in models:
            out["results"][str(m)][name] = {}
            for k, vals in res[name][m].items():
                a = np.array(vals, dtype=float)
                out["results"][str(m)][name][k] = {
                    "mean": float(np.nanmean(a)),
                    "sd": float(np.nanstd(a, ddof=1)) if len(a) > 1 else 0.0,
                }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for m in ms:
        print(f"m={m}", flush=True)
        for name in models:
            r = out["results"][str(m)][name]
            print(name, " ".join(f"{k}={r[k]['mean']:.4f}" for k in stat_names), flush=True)
    print("[done]", args.out, flush=True)


if __name__ == "__main__":
    main()
