#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Controlled simulation for the calibration-budget mechanism.

Generates peptides in many studies from
    s_ij ~ N(0, sigma_s^2),  b_s ~ N(0, tau^2),
    y_ij ~ Bernoulli(sigmoid(s_ij + b_s)),
and evaluates the same calibration-budget estimators as the real-data scripts
(p_pop / hierarchical prior / unpenalised study MLE / global Platt) for
m = 0,1,2,5,10 calibration peptides per study.

The fixed part s_ij is treated as known, so this is a controlled study of the
calibration layer, not of the peptide encoder.  It illustrates the
identifiability/coverage behaviour under study shift and the bias-variance
trade-off of the study-level prior.

Outputs: methods_results/w4_calib_simulation/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from w4_calib_budget_baselines import fit_platt, logit, nll_rows  # noqa: E402
from w4_quant_calib_budget import (  # noqa: E402
    ece_rows, fit_a_std, fit_b_hbm, gh_expit, study_interval)
from w4_run_metadata import run_metadata  # noqa: E402

OUT = os.path.join(ROOT, "methods_results", "w4_calib_simulation_mc")
STATS = ("brier_row", "nll_row", "ece_row", "study_macro_abs_bias",
         "coverage", "interval_width")
METHODS = ("pop", "hier", "mle", "mle_post", "global_platt")


def one_replicate(rng, n_studies, n_peptides, sigma_s, tau_true, ms):
    s = rng.normal(0.0, sigma_s, size=(n_studies, n_peptides))
    b = rng.normal(0.0, tau_true, size=n_studies)
    p = expit(s + b[:, None])
    y = (rng.random((n_studies, n_peptides)) < p).astype(float)
    eval_blocks, cal_blocks = [], []
    for i in range(n_studies):
        idx = rng.permutation(n_peptides)
        half = n_peptides // 2
        ev = np.sort(idx[:half])
        pool = idx[half:]
        eval_blocks.append(ev)
        cal_blocks.append({m: rng.permutation(pool)[:min(m, len(pool))]
                           for m in ms if m > 0})
    return s, y, eval_blocks, cal_blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--studies", type=int, default=60)
    ap.add_argument("--peptides", type=int, default=50)
    ap.add_argument("--sigma-s", type=float, default=1.5)
    ap.add_argument("--taus", default="0.5,1.5,3.0")
    ap.add_argument("--tau-prior", type=float, default=None,
                    help="prior tau used by the model; default = each tau_true")
    ap.add_argument("--ms", default="0,1,2,5,10")
    ap.add_argument("--seed", type=int, default=917)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--coverage", choices=("mc", "normal"), default="mc",
                    help="study-level interval coverage: Monte Carlo (new "
                         "primary, matches main table) or legacy normal "
                         "approximation")
    ap.add_argument("--n-draw", type=int, default=2000,
                    help="Monte Carlo draws per study (only for --coverage mc)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    ms = [int(x) for x in args.ms.split(",")]
    taus = [float(x) for x in args.taus.split(",")]
    rng = np.random.default_rng(args.seed)

    rows = []
    for tau_true in taus:
        tau_prior = tau_true if args.tau_prior is None else float(args.tau_prior)
        metrics = {meth: {m: {s: [] for s in STATS} for m in ms}
                   for meth in METHODS}
        for rep in range(args.reps):
            s, y, eval_blocks, cal_blocks = one_replicate(
                rng, args.studies, args.peptides, args.sigma_s, tau_true, ms)
            n_studies = args.studies
            for m in ms:
                if m == 0:
                    # population-average baseline, identical for all methods
                    ps, ys, covs, widths, macro_bias = [], [], [], [], []
                    cov_rng = np.random.default_rng(
                        args.seed + 1000003 * rep + 10007 * ms.index(m))
                    for i in range(n_studies):
                        ev = eval_blocks[i]
                        pe = gh_expit(s[i, ev], 0.0, tau_prior ** 2)
                        ps.append(pe); ys.append(y[i, ev])
                        cov, width, _, _ = study_interval(
                            s[i, ev], y[i, ev], np.ones(len(ev)), 0.0,
                            tau_prior ** 2, method=args.coverage,
                            n_draw=args.n_draw, rng=cov_rng)
                        covs.append(cov)
                        widths.append(width)
                        macro_bias.append(abs(y[i, ev].mean() - pe.mean()))
                    p_all = np.concatenate(ps)
                    y_all = np.concatenate(ys)
                    for meth in METHODS:
                        r = metrics[meth][m]
                        r["brier_row"].append(float(np.mean((p_all - y_all) ** 2)))
                        r["nll_row"].append(nll_rows(p_all, y_all))
                        r["ece_row"].append(float(ece_rows(
                            p_all, y_all, np.ones(len(p_all)))))
                        r["study_macro_abs_bias"].append(float(np.mean(macro_bias)))
                        r["coverage"].append(float(np.mean(covs)))
                        r["interval_width"].append(float(np.mean(widths)))
                    continue
                for mi_meth, meth in enumerate(METHODS):
                    cov_rng = np.random.default_rng(
                        args.seed + 2000003 * rep + 20011 * ms.index(m)
                        + 211 * mi_meth)
                    ps, ys, covs, widths, macro_bias = [], [], [], [], []
                    if meth == "global_platt":
                        zcal, ycal = [], []
                        for i in range(n_studies):
                            cal = cal_blocks[i][m]
                            zcal.append(logit(gh_expit(s[i, cal], 0,
                                                       tau_prior ** 2)))
                            ycal.append(y[i, cal])
                        a, b = fit_platt(np.concatenate(zcal),
                                         np.concatenate(ycal))
                        for i in range(n_studies):
                            ev = eval_blocks[i]
                            ng = a + b * logit(gh_expit(s[i, ev], 0,
                                                        tau_prior ** 2))
                            pg = expit(ng)
                            ps.append(pg); ys.append(y[i, ev])
                            cov, width, _, _ = study_interval(
                                ng, y[i, ev], np.ones(len(ev)), 0.0, 0.0,
                                method=args.coverage, n_draw=args.n_draw,
                                rng=cov_rng)
                            covs.append(cov)
                            widths.append(width)
                            macro_bias.append(abs(y[i, ev].mean() - pg.mean()))
                    else:
                        for i in range(n_studies):
                            ev = eval_blocks[i]
                            if meth == "pop":
                                bm, bv = 0.0, tau_prior ** 2
                                pe = gh_expit(s[i, ev], bm, bv)
                                cov, width, _, _ = study_interval(
                                    s[i, ev], y[i, ev], np.ones(len(ev)),
                                    bm, bv, method=args.coverage,
                                    n_draw=args.n_draw, rng=cov_rng)
                            elif meth == "hier":
                                cal = cal_blocks[i][m]
                                bm, bv = fit_b_hbm(s[i, cal], y[i, cal],
                                                   np.ones(len(cal)), tau_prior)
                                pe = gh_expit(s[i, ev], bm, bv)
                                cov, width, _, _ = study_interval(
                                    s[i, ev], y[i, ev], np.ones(len(ev)),
                                    bm, bv, method=args.coverage,
                                    n_draw=args.n_draw, rng=cov_rng)
                            elif meth in ("mle", "mle_post"):
                                cal = cal_blocks[i][m]
                                am, av = fit_a_std(s[i, cal], y[i, cal],
                                                   np.ones(len(cal)))
                                if meth == "mle":
                                    pe = expit(s[i, ev] + am)
                                else:
                                    pe = gh_expit(s[i, ev], am, av)
                                cov, width, _, _ = study_interval(
                                    s[i, ev], y[i, ev], np.ones(len(ev)),
                                    am, av, method=args.coverage,
                                    n_draw=args.n_draw, rng=cov_rng)
                            ps.append(pe); ys.append(y[i, ev])
                            covs.append(cov)
                            widths.append(width)
                            macro_bias.append(abs(y[i, ev].mean() - pe.mean()))
                    p_all = np.concatenate(ps)
                    y_all = np.concatenate(ys)
                    r = metrics[meth][m]
                    r["brier_row"].append(float(np.mean((p_all - y_all) ** 2)))
                    r["nll_row"].append(nll_rows(p_all, y_all))
                    r["ece_row"].append(float(ece_rows(p_all, y_all,
                                                       np.ones(len(p_all)))))
                    r["study_macro_abs_bias"].append(float(np.mean(macro_bias)))
                    r["coverage"].append(float(np.mean(covs)))
                    r["interval_width"].append(float(np.mean(widths)))
            if (rep + 1) % 10 == 0:
                print(f"tau={tau_true} rep {rep+1}/{args.reps} "
                      f"({time.time()-t0:.0f}s)", flush=True)

        for meth in METHODS:
            for m in ms:
                for s in STATS:
                    a = np.array(metrics[meth][m][s], dtype=float)
                    rows.append({
                        "tau_true": tau_true, "tau_prior": tau_prior,
                        "method": meth, "m": m,
                        "metric": s,
                        "mean": float(np.nanmean(a)),
                        "sd": float(np.nanstd(a, ddof=1)) if len(a) > 1 else 0.0,
                        "lo": float(np.nanpercentile(a, 2.5)),
                        "hi": float(np.nanpercentile(a, 97.5)),
                    })

    out = {"reps": args.reps, "studies": args.studies,
           "peptides": args.peptides, "sigma_s": args.sigma_s,
           "taus": taus, "tau_prior_arg": args.tau_prior,
           "coverage_method": args.coverage, "n_draw": args.n_draw,
           "quantile_method": "inverted_cdf",
           "ms": ms, "methods": list(METHODS)}
    out.update(run_metadata(
        ROOT, __file__, coverage_method=args.coverage,
        quantile_method="inverted_cdf", n_draw=args.n_draw,
        reps=args.reps, studies=args.studies, peptides=args.peptides,
        sigma_s=args.sigma_s, taus=taus, tau_prior_arg=args.tau_prior,
        ms=ms, seed=args.seed))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "curve.csv"), index=False,
              encoding="utf-8-sig")
    with open(os.path.join(args.out, "metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    pd.set_option("display.max_rows", 200)
    print(df.to_string(index=False))
    print("[done]", args.out, f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
