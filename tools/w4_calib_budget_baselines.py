#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Calibration-budget baselines on the external IEDB cohort.

Compares three ways of using m calibration peptides per study:

  hier         : study intercept with Gaussian prior N(0,tau^2) (our layer)
  mle          : unpenalised study intercept (no prior), plug-in point
                 prediction expit(eta + a_hat) -- the main MLE baseline
  mle_post     : asymptotic-normal integrated MLE sensitivity: the same
                 unpenalised MLE, but the point prediction is integrated over
                 the asymptotic-normal sampling distribution N(a_hat, v_hat),
                 E_{a~N(a_hat, v_hat)}[expit(eta + a)].  This is not a
                 Bayesian posterior; the main MLE baseline remains plug-in.
  global_platt : one global Platt calibrator (intercept + slope) fitted on all
                 calibration peptides across studies (no study-specific
                 adaptation), applied to logit(p_pop)

For m=0 all methods equal the uncalibrated p_pop baseline.  Evaluation is the
same disjoint calibration/evaluation split as w4_calib_budget_ci.py (200 random
splits, nested m=1/2/5/10).  Uncertainty is a study-cluster bootstrap (B=1000);
global Platt is refitted inside every bootstrap replicate on the resampled
studies' calibration peptides.

Outputs (methods_results/w4_calib_budget_baselines/):
  metrics.json, curve.csv, main_table.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from w4_quant_calib_budget import (  # noqa: E402
    ece_rows, fit_a_std, fit_b_hbm, gh_expit, study_interval)
from w4_run_metadata import run_metadata, file_sha256  # noqa: E402

PRED = os.path.join(ROOT, "methods_results", "w4_hacnet_cohort_external",
                    "predictions.csv")
OUT = os.path.join(ROOT, "methods_results", "w4_calib_budget_baselines_mc")
STATS = ("brier_row", "nll_row", "ece_row", "study_macro_brier",
         "study_macro_abs_bias", "coverage", "interval_width")
METHODS = ("hier", "mle", "mle_post", "global_platt")
POINT_METHODS = ("hier", "mle", "mle_post")


def finite_sample_p(a):
    """Two-sided paired-bootstrap p value with a (k+1)/(B+1) correction."""
    a = np.asarray(a, dtype=float)
    b = len(a)
    if b == 0:
        return float("nan")
    k = min(int((a <= 0).sum()), int((a >= 0).sum()))
    return float(min(1.0, 2.0 * (k + 1) / (b + 1)))


def nll_rows(p, y):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(z, y):
    """Global logistic recalibration y ~ a + b*z with a small ridge."""
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def obj(th):
        eta = th[0] + th[1] * z
        return float(np.mean(np.logaddexp(0, eta) - y * eta)
                     + 1e-6 * (th[0] ** 2 + (th[1] - 1) ** 2))

    def grad(th):
        p = expit(th[0] + th[1] * z)
        r = p - y
        return np.array([np.mean(r) + 2e-6 * th[0],
                         np.mean(r * z) + 2e-6 * (th[1] - 1)])

    r = minimize(obj, [0.0, 1.0], jac=grad, method="L-BFGS-B",
                 bounds=[(-10.0, 10.0), (0.0, 10.0)],
                 options={"maxiter": 200})
    return float(r.x[0]), float(r.x[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=PRED)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-n", type=int, default=20)
    ap.add_argument("--ms", default="0,1,2,5,10")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=917)
    ap.add_argument("--tau-full", type=float, default=1.44)
    ap.add_argument("--tau-esm", type=float, default=1.45)
    ap.add_argument("--models", default="full,esm_hbm",
                    help="comma-separated subset of full,esm_hbm")
    ap.add_argument("--subset-col", default=None,
                    help="optional boolean column to filter rows, e.g. clean_study_family")
    ap.add_argument("--coverage", choices=("mc", "normal"), default="mc",
                    help="study-level interval coverage: Monte Carlo (new "
                         "primary, matches main table) or legacy normal "
                         "approximation")
    ap.add_argument("--n-draw", type=int, default=2000,
                    help="Monte Carlo draws per study (only for --coverage mc)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    d = pd.read_csv(args.predictions, encoding="utf-8-sig")
    if args.subset_col:
        d = d[d[args.subset_col].astype(bool)].reset_index(drop=True)
    counts = d.groupby("study").size()
    keep = counts[counts >= args.min_n].index.tolist()
    d = d[d.study.isin(keep)].reset_index(drop=True)
    ms = [int(x) for x in args.ms.split(",")]
    n_ms = len(ms)
    all_models = {
        "full": {"z0": "full_z0_ens", "tau": args.tau_full},
        "esm_hbm": {"z0": "esm_hbm_z0_ens", "tau": args.tau_esm},
    }
    model_names = [x.strip() for x in args.models.split(",")
                   if x.strip() in all_models]
    if not model_names:
        raise SystemExit("no valid models in --models")
    models = {k: all_models[k] for k in model_names}
    studies = sorted(d.study.unique())
    sid = {s: i for i, s in enumerate(studies)}
    n_studies = len(studies)
    y_all = d.y.values.astype(np.float64)
    eta = {name: d[cfg["z0"]].values.astype(np.float64)
           for name, cfg in models.items()}
    tau = {name: float(cfg["tau"]) for name, cfg in models.items()}
    # score for global Platt: logit of the population-average probability
    zp = {}
    for name in model_names:
        p0 = gh_expit(eta[name], 0.0, tau[name] ** 2)
        zp[name] = logit(p0)
    print(f"studies={n_studies} rows={len(d)} ms={ms} "
          f"splits={args.splits} boot={args.boot}", flush=True)

    rng = np.random.default_rng(args.seed)
    study_rows = {s: np.where(d.study.values == s)[0] for s in studies}

    eval_idx = np.empty((args.splits, n_studies), dtype=object)
    pool_perm = np.empty((args.splits, n_studies), dtype=object)
    # hier / mle / mle_post row-level predictions (global Platt is recomputed
    # in the bootstrap)
    P = {m: {name: {mm: np.full((args.splits, len(d)), np.nan, np.float32)
                    for mm in ms} for name in model_names}
         for m in POINT_METHODS}
    # per-study sufficient metrics for hier / mle / mle_post
    s_brier = {m: np.zeros((args.splits, len(model_names), n_ms, n_studies))
               for m in POINT_METHODS}
    s_bias = {m: np.zeros((args.splits, len(model_names), n_ms, n_studies))
              for m in POINT_METHODS}
    s_cov = {m: np.zeros((args.splits, len(model_names), n_ms, n_studies))
             for m in POINT_METHODS}
    s_width = {m: np.zeros((args.splits, len(model_names), n_ms, n_studies))
               for m in POINT_METHODS}
    # MLE numerical diagnostics per (split, model, m, study)
    s_diag = {key: np.zeros((args.splits, len(model_names), n_ms, n_studies))
              for key in ("mle_a_at_bound", "mle_var_capped",
                          "mle_all_same")}
    split_metrics = {m: {name: {mm: {s: [] for s in STATS} for mm in ms}
                         for name in model_names} for m in METHODS}

    # Precompute splits and per-study calibration fits.
    for r in range(args.splits):
        for s in studies:
            idx = study_rows[s].copy()
            rng.shuffle(idx)
            half = len(idx) // 2
            eval_idx[r, sid[s]] = np.sort(idx[:half])
            pool_perm[r, sid[s]] = rng.permutation(idx[half:])
        ev_blocks = [eval_idx[r, i] for i in range(n_studies)]
        ev_all = np.concatenate(ev_blocks)
        y_ev = y_all[ev_all]
        for mi, name in enumerate(model_names):
            eta_m = eta[name]
            tau_m = tau[name]
            for j, m in enumerate(ms):
                p_h = np.full(len(d), np.nan)
                p_mle = np.full(len(d), np.nan)
                p_post = np.full(len(d), np.nan)
                cov_h = np.zeros(n_studies)
                cov_mle = np.zeros(n_studies)
                width_h = np.zeros(n_studies)
                width_mle = np.zeros(n_studies)
                cov_rng = np.random.default_rng(
                    args.seed + 1000003 * r + 10007 * mi + 101 * j)
                for si in range(n_studies):
                    ev = eval_idx[r, si]
                    y_ev_s = y_all[ev]
                    eta_ev = eta_m[ev]
                    if m == 0:
                        bmean, bvar = 0.0, tau_m ** 2
                        p_ev = gh_expit(eta_ev, bmean, bvar)
                        amean, avar = 0.0, tau_m ** 2
                        p_ev_m = p_ev
                        all_same = 0.0
                    else:
                        cal = pool_perm[r, si][:m]
                        e_c = eta_m[cal]
                        y_c = y_all[cal]
                        bmean, bvar = fit_b_hbm(e_c, y_c, np.ones(len(cal)), tau_m)
                        p_ev = gh_expit(eta_ev, bmean, bvar)
                        amean, avar = fit_a_std(e_c, y_c, np.ones(len(cal)))
                        p_ev_m = expit(eta_ev + amean)
                        all_same = float(y_c.sum() == 0 or y_c.sum() == len(y_c))
                    # Asymptotic-normal integrated MLE sensitivity: point
                    # prediction integrated over N(a_hat, v_hat); not a
                    # Bayesian posterior.
                    p_ev_post = gh_expit(eta_ev, amean, avar)
                    cov, width, _, _ = study_interval(
                        eta_ev, y_ev_s, np.ones(len(ev)), bmean, bvar,
                        method=args.coverage, n_draw=args.n_draw, rng=cov_rng)
                    cov_h[si] = float(cov)
                    width_h[si] = width
                    if m == 0:
                        # Same p_pop interval for the MLE baseline at m=0;
                        # avoid giving it a different Monte Carlo draw.
                        cov_mle[si] = cov_h[si]
                        width_mle[si] = width_h[si]
                    else:
                        cov, width, _, _ = study_interval(
                            eta_ev, y_ev_s, np.ones(len(ev)), amean, avar,
                            method=args.coverage, n_draw=args.n_draw,
                            rng=cov_rng)
                        cov_mle[si] = float(cov)
                        width_mle[si] = width
                    if m > 0:
                        s_diag["mle_a_at_bound"][r, mi, j, si] = float(
                            abs(amean) >= 9.9)
                        s_diag["mle_var_capped"][r, mi, j, si] = float(
                            avar >= 99.99)
                        s_diag["mle_all_same"][r, mi, j, si] = all_same
                    p_h[ev] = p_ev
                    p_mle[ev] = p_ev_m
                    p_post[ev] = p_ev_post
                    s_brier["hier"][r, mi, j, si] = float(np.mean((p_ev - y_ev_s) ** 2))
                    s_bias["hier"][r, mi, j, si] = float(abs(y_ev_s.mean() - p_ev.mean()))
                    s_brier["mle"][r, mi, j, si] = float(np.mean((p_ev_m - y_ev_s) ** 2))
                    s_bias["mle"][r, mi, j, si] = float(abs(y_ev_s.mean() - p_ev_m.mean()))
                    s_brier["mle_post"][r, mi, j, si] = float(
                        np.mean((p_ev_post - y_ev_s) ** 2))
                    s_bias["mle_post"][r, mi, j, si] = float(
                        abs(y_ev_s.mean() - p_ev_post.mean()))
                s_cov["hier"][r, mi, j] = cov_h
                s_width["hier"][r, mi, j] = width_h
                s_cov["mle"][r, mi, j] = cov_mle
                s_cov["mle_post"][r, mi, j] = cov_mle
                s_width["mle"][r, mi, j] = width_mle
                s_width["mle_post"][r, mi, j] = width_mle
                P["hier"][name][m][r] = p_h.astype(np.float32)
                P["mle"][name][m][r] = p_mle.astype(np.float32)
                P["mle_post"][name][m][r] = p_post.astype(np.float32)
                # hier / mle / mle_post split-level metrics
                for meth, pp in (("hier", p_h), ("mle", p_mle),
                                 ("mle_post", p_post)):
                    pe = pp[ev_all]
                    sm = split_metrics[meth][name][m]
                    sm["brier_row"].append(float(np.mean((pe - y_ev) ** 2)))
                    sm["nll_row"].append(nll_rows(pe, y_ev))
                    sm["ece_row"].append(float(ece_rows(pe, y_ev, np.ones(len(ev_all)))))
                    sm["study_macro_brier"].append(
                        float(s_brier[meth][r, mi, j].mean()))
                    sm["study_macro_abs_bias"].append(
                        float(s_bias[meth][r, mi, j].mean()))
                    sm["coverage"].append(float(s_cov[meth][r, mi, j].mean()))
                    sm["interval_width"].append(
                        float(s_width[meth][r, mi, j].mean()))
                # global Platt
                if m == 0:
                    pe_g = gh_expit(eta_m[ev_all], 0.0, tau_m ** 2)
                    # p_pop point/interval is the same as hier m=0
                    g_brier = float(np.mean((pe_g - y_ev) ** 2))
                    g_nll = nll_rows(pe_g, y_ev)
                    g_ece = float(ece_rows(pe_g, y_ev, np.ones(len(ev_all))))
                    g_macro_b = float(s_brier["hier"][r, mi, j].mean())
                    g_macro_bias = float(s_bias["hier"][r, mi, j].mean())
                    g_cov = float(s_cov["hier"][r, mi, j].mean())
                    g_width = float(s_width["hier"][r, mi, j].mean())
                else:
                    cal_all = np.concatenate([pool_perm[r, si][:m]
                                              for si in range(n_studies)])
                    a_p, b_p = fit_platt(zp[name][cal_all], y_all[cal_all])
                    pe_g = np.full(len(d), np.nan)
                    cov_gs = np.zeros(n_studies)
                    width_gs = np.zeros(n_studies)
                    brier_s = np.zeros(n_studies)
                    bias_s = np.zeros(n_studies)
                    cov_rng_g = np.random.default_rng(
                        args.seed + 2000003 * r + 20011 * mi + 211 * j)
                    for si in range(n_studies):
                        ev = eval_idx[r, si]
                        p_g = expit(a_p + b_p * zp[name][ev])
                        pe_g[ev] = p_g
                        brier_s[si] = float(np.mean((p_g - y_all[ev]) ** 2))
                        bias_s[si] = float(abs(y_all[ev].mean() - p_g.mean()))
                        cov_g, width_g, _, _ = study_interval(
                            a_p + b_p * zp[name][ev], y_all[ev],
                            np.ones(len(ev)), 0.0, 0.0,
                            method=args.coverage, n_draw=args.n_draw,
                            rng=cov_rng_g)
                        cov_gs[si] = float(cov_g)
                        width_gs[si] = width_g
                    pe_g = pe_g[ev_all]
                    g_brier = float(np.mean((pe_g - y_ev) ** 2))
                    g_nll = nll_rows(pe_g, y_ev)
                    g_ece = float(ece_rows(pe_g, y_ev, np.ones(len(ev_all))))
                    g_macro_b = float(brier_s.mean())
                    g_macro_bias = float(bias_s.mean())
                    g_cov = float(cov_gs.mean())
                    g_width = float(width_gs.mean())
                sm = split_metrics["global_platt"][name][m]
                sm["brier_row"].append(g_brier)
                sm["nll_row"].append(g_nll)
                sm["ece_row"].append(g_ece)
                sm["study_macro_brier"].append(g_macro_b)
                sm["study_macro_abs_bias"].append(g_macro_bias)
                sm["coverage"].append(g_cov)
                sm["interval_width"].append(g_width)
        if (r + 1) % 10 == 0:
            print(f"split {r+1}/{args.splits} ({time.time()-t0:.0f}s)", flush=True)

    # split-level summaries
    split_summary = {
        meth: {name: {m: {s: {} for s in STATS} for m in ms}
               for name in model_names}
        for meth in METHODS}
    for meth in METHODS:
        for name in model_names:
            for m in ms:
                for s in STATS:
                    a = np.array(split_metrics[meth][name][m][s], dtype=float)
                    split_summary[meth][name][m][s] = {
                        "mean": float(a.mean()),
                        "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                        "lo": float(np.percentile(a, 2.5)),
                        "hi": float(np.percentile(a, 97.5)),
                    }

    # ---- study-cluster bootstrap -----------------------------------------
    print("bootstrap", flush=True)
    boot = {meth: {name: {m: {s: [] for s in STATS} for m in ms}
                   for name in model_names} for meth in METHODS}
    for b in range(args.boot):
        pick = rng.integers(0, n_studies, size=n_studies)
        sp_pick = rng.integers(0, args.splits, size=n_studies)
        ev_blocks = [eval_idx[sp_pick[j], pick[j]] for j in range(n_studies)]
        yb = np.concatenate([y_all[ix] for ix in ev_blocks])
        for mi, name in enumerate(model_names):
            for j, m in enumerate(ms):
                # hier / mle / mle_post: reuse precomputed per-split
                # predictions and stats
                for meth in POINT_METHODS:
                    p_parts = [P[meth][name][m][sp_pick[j], ev_blocks[j]]
                               for j in range(n_studies)]
                    pb = np.concatenate(p_parts).astype(np.float64)
                    r = boot[meth][name][m]
                    r["brier_row"].append(float(np.mean((pb - yb) ** 2)))
                    r["nll_row"].append(nll_rows(pb, yb))
                    r["ece_row"].append(float(ece_rows(pb, yb, np.ones(len(pb)))))
                    r["study_macro_brier"].append(float(
                        s_brier[meth][sp_pick, mi, j, pick].mean()))
                    r["study_macro_abs_bias"].append(float(
                        s_bias[meth][sp_pick, mi, j, pick].mean()))
                    r["coverage"].append(float(
                        s_cov[meth][sp_pick, mi, j, pick].mean()))
                    r["interval_width"].append(float(
                        s_width[meth][sp_pick, mi, j, pick].mean()))
                # global Platt: refit on the resampled studies
                if m == 0:
                    # same p_pop baseline as hier/mle m=0
                    for s in STATS:
                        boot["global_platt"][name][m][s].append(
                            boot["hier"][name][m][s][-1])
                    continue
                cal_parts = [pool_perm[sp_pick[j], pick[j]][:m]
                             for j in range(n_studies)]
                cal_idx = np.concatenate(cal_parts)
                a_p, b_p = fit_platt(zp[name][cal_idx], y_all[cal_idx])
                p_blocks, brier_blocks, bias_blocks = [], [], []
                cov_blocks, width_blocks = [], []
                cov_rng_g = np.random.default_rng(
                    args.seed + 3000001 * b + 30011 * mi + 311 * j)
                for j in range(n_studies):
                    ev = ev_blocks[j]
                    p_g = expit(a_p + b_p * zp[name][ev])
                    p_blocks.append(p_g)
                    yj = y_all[ev]
                    brier_blocks.append(float(np.mean((p_g - yj) ** 2)))
                    bias_blocks.append(float(abs(yj.mean() - p_g.mean())))
                    cov_g, width_g, _, _ = study_interval(
                        a_p + b_p * zp[name][ev], yj, np.ones(len(ev)),
                        0.0, 0.0, method=args.coverage,
                        n_draw=args.n_draw, rng=cov_rng_g)
                    cov_blocks.append(float(cov_g))
                    width_blocks.append(width_g)
                pb = np.concatenate(p_blocks)
                r = boot["global_platt"][name][m]
                r["brier_row"].append(float(np.mean((pb - yb) ** 2)))
                r["nll_row"].append(nll_rows(pb, yb))
                r["ece_row"].append(float(ece_rows(pb, yb, np.ones(len(pb)))))
                r["study_macro_brier"].append(float(np.mean(brier_blocks)))
                r["study_macro_abs_bias"].append(float(np.mean(bias_blocks)))
                r["coverage"].append(float(np.mean(cov_blocks)))
                r["interval_width"].append(float(np.mean(width_blocks)))
        if (b + 1) % 100 == 0:
            print(f"boot {b+1}/{args.boot} ({time.time()-t0:.0f}s)", flush=True)

    # MLE numerical diagnostics (separation / variance cap / all-same labels)
    diagnostics = {}
    for mi, name in enumerate(model_names):
        diagnostics[name] = {}
        for j, m in enumerate(ms):
            if m == 0:
                continue
            diagnostics[name][str(m)] = {
                "n_study_splits": int(args.splits * n_studies),
                "a_at_bound_rate": float(
                    s_diag["mle_a_at_bound"][:, mi, j, :].mean()),
                "var_capped_rate": float(
                    s_diag["mle_var_capped"][:, mi, j, :].mean()),
                "all_same_labels_rate": float(
                    s_diag["mle_all_same"][:, mi, j, :].mean()),
            }

    out = {
        "n_studies": n_studies, "n_rows_kept": int(len(d)),
        "min_n": args.min_n, "ms": ms, "n_splits": args.splits,
        "n_boot": args.boot, "seed": args.seed, "tau": tau,
        "coverage_method": args.coverage, "n_draw": args.n_draw,
        "quantile_method": "inverted_cdf",
        "predictions": os.path.relpath(args.predictions, ROOT),
        "predictions_sha256": file_sha256(args.predictions),
        "methods": list(METHODS),
        "integrated_mle_note": (
            "mle_post integrates the point prediction over the asymptotic-normal "
            "sampling distribution N(a_hat, v_hat); it is not a Bayesian posterior."),
        "diagnostics": diagnostics,
        "split_summary": {
            meth: {name: {str(m): split_summary[meth][name][m] for m in ms}
                   for name in model_names}
            for meth in METHODS},
        "bootstrap": {},
    }
    out.update(run_metadata(
        ROOT, __file__, coverage_method=args.coverage,
        quantile_method="inverted_cdf", n_draw=args.n_draw,
        n_splits=args.splits, n_boot=args.boot, seed=args.seed,
        min_n=args.min_n, ms=ms, models=model_names,
        tau=tau, subset_col=args.subset_col))
    for meth in METHODS:
        out["bootstrap"][meth] = {}
        for name in model_names:
            out["bootstrap"][meth][name] = {}
            for m in ms:
                out["bootstrap"][meth][name][str(m)] = {}
                for s in STATS:
                    a = np.array(boot[meth][name][m][s], dtype=float)
                    out["bootstrap"][meth][name][str(m)][s] = {
                        "mean": float(np.nanmean(a)),
                        "lo": float(np.nanpercentile(a, 2.5)),
                        "hi": float(np.nanpercentile(a, 97.5)),
                    }

    # Paired differences (same study cluster and same split within a replicate).
    def diff_summary(a_list, b_list, split_a, split_b):
        a = np.array(a_list, dtype=float) - np.array(b_list, dtype=float)
        sd = np.array(split_a, dtype=float) - np.array(split_b, dtype=float)
        return {
            "point": float(np.nanmean(sd)),
            "mean": float(np.nanmean(a)),
            "lo": float(np.nanpercentile(a, 2.5)),
            "hi": float(np.nanpercentile(a, 97.5)),
            "split_sd": float(np.nanstd(sd, ddof=1)) if len(sd) > 1 else 0.0,
            "p_two_sided": finite_sample_p(a),
        }

    paired = {"vs_m0": {}, "method_diff": {}}
    for meth in METHODS:
        paired["vs_m0"][meth] = {}
        for name in model_names:
            paired["vs_m0"][meth][name] = {}
            for m in ms:
                paired["vs_m0"][meth][name][str(m)] = {}
                for s in STATS:
                    paired["vs_m0"][meth][name][str(m)][s] = diff_summary(
                        boot[meth][name][m][s], boot[meth][name][0][s],
                        split_metrics[meth][name][m][s],
                        split_metrics[meth][name][0][s])
    for a_meth, b_meth in (("hier", "mle"),
                           ("hier", "mle_post"),
                           ("mle", "mle_post"),
                           ("hier", "global_platt"),
                           ("mle", "global_platt"),
                           ("mle_post", "global_platt")):
        key = f"{a_meth}_minus_{b_meth}"
        paired["method_diff"][key] = {}
        for name in model_names:
            paired["method_diff"][key][name] = {}
            for m in ms:
                paired["method_diff"][key][name][str(m)] = {}
                for s in STATS:
                    paired["method_diff"][key][name][str(m)][s] = diff_summary(
                        boot[a_meth][name][m][s], boot[b_meth][name][m][s],
                        split_metrics[a_meth][name][m][s],
                        split_metrics[b_meth][name][m][s])
    out["paired_diff"] = paired

    rows = []
    for meth in METHODS:
        for name in model_names:
            for m in ms:
                for s in STATS:
                    ss = split_summary[meth][name][m][s]
                    bs = out["bootstrap"][meth][name][str(m)][s]
                    rows.append({
                        "method": meth, "model": name, "m": m, "metric": s,
                        "split_mean": ss["mean"], "split_sd": ss["sd"],
                        "split_lo": ss["lo"], "split_hi": ss["hi"],
                        "boot_mean": bs["mean"], "boot_lo": bs["lo"],
                        "boot_hi": bs["hi"],
                    })
    curve = pd.DataFrame(rows)
    curve.to_csv(os.path.join(args.out, "curve.csv"), index=False,
                 encoding="utf-8-sig")
    with open(os.path.join(args.out, "metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    table = []
    for meth in METHODS:
        for name in model_names:
            for m in ms:
                row = {"method": meth, "model": name, "m": m}
                for s in ("brier_row", "nll_row", "ece_row",
                          "study_macro_abs_bias", "coverage",
                          "interval_width"):
                    ss = split_summary[meth][name][m][s]
                    bs = out["bootstrap"][meth][name][str(m)][s]
                    row[f"{s}_mean"] = ss["mean"]
                    row[f"{s}_split_sd"] = ss["sd"]
                    row[f"{s}_boot_lo"] = bs["lo"]
                    row[f"{s}_boot_hi"] = bs["hi"]
                table.append(row)
    pd.DataFrame(table).to_csv(os.path.join(args.out, "main_table.csv"),
                               index=False, encoding="utf-8-sig")
    print(curve.to_string(index=False))
    print("[done]", args.out, f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
