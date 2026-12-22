#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared calibration-budget functions and a legacy exploratory experiment.

The interval/estimator functions in this module are used by the final
calibration-budget scripts.  The ``main()`` experiment at the bottom is a
legacy/exploratory quantitative-budget run (10 splits, normal and Monte Carlo
coverage as requested) and is NOT part of the final submitted results.  Its
default output directory is therefore named ``w4_quant_calib_budget_legacy``
to avoid mixing it with the final ``*_mc`` result directories.

For the final analysis, coverage is the study-level Monte Carlo predictive
interval: draw b_s ~ N(mu, var), draw Bernoulli peptide outcomes, sum to the
study positive count, and take the 2.5th/97.5th empirical quantiles using the
inverted CDF (so endpoints lie on the discrete count support).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "methods_results", "w4_quant_calib_budget_legacy")


def gh_expit(eta, mu, var, nodes=7):
    """E_{b~N(mu,var)} sigmoid(eta+b), elementwise over eta."""
    x, w = np.polynomial.hermite.hermgauss(nodes)
    b = np.sqrt(2.0 * np.maximum(var, 0.0)) * x + mu
    w = w / np.sqrt(np.pi)
    out = np.zeros(len(eta), dtype=np.float64)
    for bb, ww in zip(b, w):
        out += ww * expit(eta + bb)
    return out


def fit_b_hbm(eta, k, n, tau, b0=0.0, steps=30):
    b = float(b0)
    for _ in range(steps):
        p = expit(eta + b)
        g = np.sum(n * p - k) + b / (tau ** 2)
        h = np.sum(n * p * (1 - p)) + 1.0 / (tau ** 2)
        step = g / max(h, 1e-9)
        b -= np.clip(step, -5.0, 5.0)
        if abs(step) < 1e-8:
            break
    p = expit(eta + b)
    v = 1.0 / (np.sum(n * p * (1 - p)) + 1.0 / (tau ** 2))
    return float(np.clip(b, -10, 10)), float(v)


def fit_a_std(eta, k, n, a0=0.0, steps=50):
    a = float(a0)
    for _ in range(steps):
        p = expit(eta + a)
        g = np.sum(n * p - k)
        h = np.sum(n * p * (1 - p))
        if h < 1e-9:
            a = np.clip(a - np.sign(g) * 0.1, -10, 10)
            continue
        step = g / h
        a -= np.clip(step, -5.0, 5.0)
        if abs(step) < 1e-8:
            break
    p = expit(eta + a)
    h = np.sum(n * p * (1 - p))
    v = 1.0 / max(h, 1e-6)
    return float(np.clip(a, -10, 10)), float(min(v, 100.0))


def ece_rows(p, k, n, bins=10):
    o = np.argsort(p)
    ps, ks, ns = p[o], k[o], n[o]
    e = 0.0
    for sl in np.array_split(np.arange(len(ps)), bins):
        if len(sl) == 0:
            continue
        nn = ns[sl].sum()
        e += nn / ns.sum() * abs(ks[sl].sum() / nn - (ns[sl] * ps[sl]).sum() / nn)
    return float(e)


def predictive_interval_normal(eta, k, n, mu, var):
    """Normal-approximation study-level predictive interval, integrating over
    b~N(mu,var) with Gauss-Hermite nodes (fast, deterministic)."""
    x, w = np.polynomial.hermite.hermgauss(15)
    w = w / np.sqrt(np.pi)
    b_nodes = mu + np.sqrt(2.0 * max(var, 0.0)) * x
    mus = np.zeros(len(b_nodes)); vs = np.zeros(len(b_nodes))
    for j, b in enumerate(b_nodes):
        for st in range(0, len(eta), 5000):
            sl = slice(st, st + 5000)
            p = expit(eta[sl] + b)
            mus[j] += (n[sl] * p).sum()
            vs[j] += (n[sl] * p * (1 - p)).sum()
    mean = float(np.sum(w * mus))
    var_mu = float(np.sum(w * mus ** 2) - mean ** 2)
    sd = float(np.sqrt(max(np.sum(w * vs) + var_mu, 1e-9)))
    return mean - 1.96 * sd, mean + 1.96 * sd


def coverage_normal(eta, k, n, mu, var, draws=1000, rng=None):
    """Legacy normal-approximation coverage (kept as a control)."""
    lo, hi = predictive_interval_normal(eta, k, n, mu, var)
    obs = k.sum()
    return bool(lo <= obs <= hi)


def count_interval(counts):
    """Central 95% empirical interval of a discrete positive-count sample.

    Uses the inverted CDF quantile so that the endpoints are values actually
    attained by the discrete count distribution (no linear interpolation).
    """
    counts = np.asarray(counts)
    lo, hi = np.quantile(counts, [0.025, 0.975], method="inverted_cdf")
    return float(lo), float(hi)


def predictive_interval_mc(eta, k, n, mu, var, n_draw=2000, rng=None):
    """Monte Carlo study-level predictive interval matching the main table.

    Draw b ~ N(mu, var), then Bernoulli(n_i, sigmoid(eta_i + b)) for each
    peptide, and take the central 95% interval of the simulated counts.
    """
    if rng is None:
        rng = np.random.default_rng(917)
    b = rng.normal(mu, np.sqrt(max(var, 1e-9)), size=n_draw)
    p = expit(eta[None, :] + b[:, None])
    if var <= 0:
        # Fixed-p / no-study-variance interval, matching the main-table
        # mode="fixed" Monte Carlo.
        counts = rng.binomial(1, p, size=p.shape).sum(1)
    elif np.all(n == 1):
        counts = (rng.random(p.shape) < p).sum(1)
    else:
        counts = rng.binomial(n.astype(int)[None, :], p).sum(1)
    lo, hi = count_interval(counts)
    return lo, hi


def coverage_mc(eta, k, n, mu, var, n_draw=2000, rng=None):
    lo, hi = predictive_interval_mc(eta, k, n, mu, var,
                                    n_draw=n_draw, rng=rng)
    obs = k.sum()
    return bool(lo <= obs <= hi)


def study_interval(eta, k, n, mu, var, method="mc", n_draw=2000, rng=None):
    """Return (covered, width_per_peptide, lo, hi) for one study."""
    if method == "mc":
        lo, hi = predictive_interval_mc(eta, k, n, mu, var,
                                        n_draw=n_draw, rng=rng)
    elif method == "normal":
        lo, hi = predictive_interval_normal(eta, k, n, mu, var)
    else:
        raise ValueError(f"unknown coverage method: {method}")
    covered = bool(lo <= k.sum() <= hi)
    width = float((hi - lo) / max(float(np.sum(n)), 1.0))
    return covered, width, lo, hi


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--min-rows", type=int, default=20)
    ap.add_argument("--ms", default="0,1,2,5,10")
    ap.add_argument("--tau-override", type=float, default=None)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    d = pd.read_csv(os.path.join(ROOT, "methods_results", "w4_quant_hbm", "oof_quant_hbm.csv"),
                    encoding="utf-8-sig")
    meta = json.load(open(os.path.join(ROOT, "methods_results", "w4_quant_hbm", "metrics.json"),
                          encoding="utf-8"))
    tau_folds = {int(k): float(v) for k, v in meta["tau_folds"].items()}
    counts = d.groupby("study").size()
    keep_studies = counts[counts >= args.min_rows].index.tolist()
    d = d[d.study.isin(keep_studies)].reset_index(drop=True)
    ms = [int(x) for x in args.ms.split(",")]
    print(f"studies={len(keep_studies)} rows={len(d)} ms={ms}", flush=True)
    rng = np.random.default_rng(917)
    model_names = ("hbm", "std_calib")
    stat_names = ("brier_subject", "brier_row", "ece_subject",
                  "study_macro_brier", "study_macro_abs_bias",
                  "coverage")
    results = {name: {m: {k: [] for k in stat_names} for m in ms}
               for name in model_names}
    # Precompute study splits
    splits = []
    for rep in range(args.splits):
        sp = {}
        for s, g in d.groupby("study"):
            idx = g.index.values.copy()
            rng.shuffle(idx)
            half = len(idx) // 2
            sp[s] = {"eval": idx[:half], "pool": idx[half:]}
        splits.append(sp)
    for rep, sp in enumerate(splits):
        eval_idx = np.concatenate([sp[s]["eval"] for s in sp])
        y = d.loc[eval_idx]
        k = y.k.values.astype(np.float64)
        n = y.n.values.astype(np.float64)
        for m in ms:
            # Build predictions for this split and calibration budget m
            p_h = np.full(len(d), np.nan)
            p_s = np.full(len(d), np.nan)
            cov_h, cov_s = [], []
            for s, g in d.groupby("study"):
                ev = sp[s]["eval"]
                pool = sp[s]["pool"]
                if m == 0:
                    cal = np.array([], dtype=int)
                else:
                    mm = min(m, len(pool))
                    cal = rng.choice(pool, size=mm, replace=False)
                tau = args.tau_override if args.tau_override is not None else tau_folds[int(g.fold_study.iloc[0])]
                # HBM with Gaussian prior
                if len(cal) == 0:
                    bmean, bvar = 0.0, tau ** 2
                else:
                    e_c = d.loc[cal, "eta_hbm"].values
                    k_c = d.loc[cal, "k"].values
                    n_c = d.loc[cal, "n"].values
                    bmean, bvar = fit_b_hbm(e_c, k_c, n_c, tau)
                p_h[ev] = gh_expit(d.loc[ev, "eta_hbm"].values, bmean, bvar)
                # Standard MLP + unpenalised study intercept
                if len(cal) == 0:
                    amean, avar = 0.0, 0.0
                else:
                    e_c = d.loc[cal, "eta_std"].values
                    k_c = d.loc[cal, "k"].values
                    n_c = d.loc[cal, "n"].values
                    amean, avar = fit_a_std(e_c, k_c, n_c)
                p_s[ev] = expit(d.loc[ev, "eta_std"].values + amean)
                # study-level coverage: legacy exploratory run uses the same
                # Monte Carlo / inverted-CDF definition as the final analysis.
                e_ev = d.loc[ev, "eta_hbm"].values
                cov_h.append(study_interval(
                    e_ev, d.loc[ev, "k"].values, d.loc[ev, "n"].values,
                    bmean, bvar, method="mc", n_draw=500, rng=rng)[0])
                e_ev_s = d.loc[ev, "eta_std"].values
                cov_s.append(study_interval(
                    e_ev_s, d.loc[ev, "k"].values, d.loc[ev, "n"].values,
                    amean, avar, method="mc", n_draw=500, rng=rng)[0])
            for name, pp in (("hbm", p_h), ("std_calib", p_s)):
                pe = pp[eval_idx]
                bs = float(np.sum(n * (pe * (1 - pe) + (pe - k / n) ** 2)) / np.sum(n))
                br = float(np.mean((pe - k / n) ** 2))
                ec = ece_rows(pe, k, n)
                brier_s, bias_s = [], []
                for s, g in d.groupby("study"):
                    ev = sp[s]["eval"]
                    pp_s = pp[ev]
                    kk = g.loc[ev, "k"].values
                    nn = g.loc[ev, "n"].values
                    brier_s.append(float(np.sum(nn * (pp_s * (1 - pp_s) + (pp_s - kk / nn) ** 2)) / nn.sum()))
                    bias_s.append(abs(kk.sum() / nn.sum() - (nn * pp_s).sum() / nn.sum()))
                res = results[name][m]
                res["brier_subject"].append(bs)
                res["brier_row"].append(br)
                res["ece_subject"].append(ec)
                res["study_macro_brier"].append(float(np.mean(brier_s)))
                res["study_macro_abs_bias"].append(float(np.mean(bias_s)))
                res["coverage"].append(float(np.mean(cov_h if name == "hbm" else cov_s)))
        print(f"split {rep+1}/{args.splits} done ({time.time()-t0:.0f}s)", flush=True)
    out = {"n_studies": len(keep_studies), "n_eval_rows": int(len(eval_idx)),
           "n_splits": args.splits, "ms": ms,
           "coverage_method": "mc", "n_draw": 500,
           "quantile_method": "inverted_cdf",
           "status": "legacy_exploratory_not_final",
           "results": {}}
    for m in ms:
        out["results"][str(m)] = {}
        for name in model_names:
            out["results"][str(m)][name] = {}
            for k, vals in results[name][m].items():
                a = np.array(vals, dtype=float)
                out["results"][str(m)][name][k] = {
                    "mean": float(np.nanmean(a)),
                    "sd": float(np.nanstd(a, ddof=1)) if len(a) > 1 else 0.0,
                }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)
    print("[done]", args.out)


if __name__ == "__main__":
    main()
