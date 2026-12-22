#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Small-scale validation of the Monte Carlo calibration-budget coverage.

Compares the legacy normal-approximation coverage (`coverage_normal`) with the
new Monte Carlo coverage (`study_interval(method="mc")`, n_draw=2000 unless
specified) on the same calibration-budget splits.  Also checks:
  * the new MC interval implementation against the main-table
    `w4_hacnet_cohort_external.coverage_groups`;
  * the legacy normal function against an inline copy of the old formula;
  * MC stability over n_draw and seed.

Outputs: methods_results/w4_calib_coverage_validation/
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
from w4_quant_calib_budget import (  # noqa: E402
    coverage_normal, fit_b_hbm, gh_expit, study_interval)
from w4_hacnet_cohort_external import coverage_groups  # noqa: E402

PRED = os.path.join(ROOT, "methods_results", "w4_hacnet_cohort_external",
                    "predictions.csv")
OUT = os.path.join(ROOT, "methods_results", "w4_calib_coverage_validation")
MODELS = {
    "full": {"z0": "full_z0_ens", "tau": 1.44},
    "esm_hbm": {"z0": "esm_hbm_z0_ens", "tau": 1.45},
}


def old_normal_reference(eta, k, n, mu, var):
    """Inline copy of the pre-2026-12-20 coverage_normal implementation."""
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
    obs = k.sum()
    return (mean - 1.96 * sd) <= obs <= (mean + 1.96 * sd)


def self_checks():
    """Check the legacy and MC interval implementations independently."""
    rng = np.random.default_rng(123)
    eta = rng.normal(0.0, 1.5, size=30)
    y = (rng.random(30) < 0.5).astype(float)
    n = np.ones(30)
    for mu, var in ((0.0, 2.1), (0.5, 0.4), (0.0, 0.0)):
        a = bool(coverage_normal(eta, y, n, mu, var))
        b = bool(old_normal_reference(eta, y, n, mu, var))
        assert a == b, (a, b)

    # One study, exact match to the main-table MC implementation.
    n_draw = 2000
    seed = 917
    df = pd.DataFrame({"study": ["s"] * 30, "y": y, "z0": eta})
    out, _ = coverage_groups(df, None, eta, 2.1,
                             n_draw=n_draw, seed=seed)
    lo_ref = float(out.iloc[0]["lo"])
    hi_ref = float(out.iloc[0]["hi"])
    lo, hi = study_interval(eta, y, n, 0.0, 2.1, method="mc",
                            n_draw=n_draw, rng=np.random.default_rng(seed))[2:]
    assert abs(lo - lo_ref) < 1e-9 and abs(hi - hi_ref) < 1e-9, (
        lo, hi, lo_ref, hi_ref)
    print("[self-check] normal/MC implementations OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=PRED)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-n", type=int, default=20)
    ap.add_argument("--splits", type=int, default=50)
    ap.add_argument("--stability-splits", type=int, default=10)
    ap.add_argument("--ms", default="0,1,5,10")
    ap.add_argument("--seed", type=int, default=917)
    ap.add_argument("--n-draw", type=int, default=2000)
    ap.add_argument("--stability-draws", default="1000,2000,5000")
    ap.add_argument("--stability-seeds", default="917,1234")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    self_checks()
    t0 = time.time()

    d = pd.read_csv(args.predictions, encoding="utf-8-sig")
    counts = d.groupby("study").size()
    keep = counts[counts >= args.min_n].index.tolist()
    d = d[d.study.isin(keep)].reset_index(drop=True)
    studies = sorted(d.study.unique())
    n_studies = len(studies)
    y_all = d.y.values.astype(float)
    ms = [int(x) for x in args.ms.split(",")]
    model_names = list(MODELS.keys())
    print(f"studies={n_studies} rows={len(d)} splits={args.splits} "
          f"ms={ms} models={model_names}", flush=True)
    rng = np.random.default_rng(args.seed)
    study_rows = {s: np.where(d.study.values == s)[0] for s in studies}

    # Primary comparison: same splits for the legacy normal and new MC.
    res = {name: {m: {alg: {"cov": [], "width": []}
                      for alg in ("normal", "mc")}
                  for m in ms} for name in model_names}
    # MC stability on a smaller set of splits.
    stab_draws = [int(x) for x in args.stability_draws.split(",")]
    stab_seeds = [int(x) for x in args.stability_seeds.split(",")]
    stab = {name: {m: {f"draw{d_}_seed{s}": {"cov": [], "width": []}
                       for d_ in stab_draws for s in stab_seeds}
                   for m in ms} for name in model_names}

    for r in range(args.splits):
        eval_idx = {}
        cal_sets = {}
        for s in studies:
            idx = study_rows[s].copy()
            rng.shuffle(idx)
            half = len(idx) // 2
            ev = np.sort(idx[:half])
            pool = idx[half:]
            perm = rng.permutation(pool)
            eval_idx[s] = ev
            cal_sets[s] = {m: perm[:min(m, len(perm))] for m in ms if m > 0}
        for mi, name in enumerate(model_names):
            eta = d[MODELS[name]["z0"]].values.astype(float)
            tau = MODELS[name]["tau"]
            for j, m in enumerate(ms):
                cov_n, cov_m, wid_n, wid_m = [], [], [], []
                cov_rng = np.random.default_rng(
                    args.seed + 1000003 * r + 10007 * mi + 101 * j)
                for s in studies:
                    ev = eval_idx[s]
                    cal = cal_sets[s].get(m, np.array([], dtype=int))
                    if len(cal) == 0:
                        bmean, bvar = 0.0, tau ** 2
                    else:
                        bmean, bvar = fit_b_hbm(
                            eta[cal], y_all[cal], np.ones(len(cal)), tau)
                    cn, wn, _, _ = study_interval(
                        eta[ev], y_all[ev], np.ones(len(ev)), bmean, bvar,
                        method="normal")
                    cm, wm, _, _ = study_interval(
                        eta[ev], y_all[ev], np.ones(len(ev)), bmean, bvar,
                        method="mc", n_draw=args.n_draw, rng=cov_rng)
                    cov_n.append(float(cn)); cov_m.append(float(cm))
                    wid_n.append(wn); wid_m.append(wm)
                res[name][m]["normal"]["cov"].append(float(np.mean(cov_n)))
                res[name][m]["normal"]["width"].append(float(np.mean(wid_n)))
                res[name][m]["mc"]["cov"].append(float(np.mean(cov_m)))
                res[name][m]["mc"]["width"].append(float(np.mean(wid_m)))
        # Stability: rerun the same splits with different MC settings.
        if r < args.stability_splits:
            for mi, name in enumerate(model_names):
                eta = d[MODELS[name]["z0"]].values.astype(float)
                tau = MODELS[name]["tau"]
                for j, m in enumerate(ms):
                    for d_ in stab_draws:
                        for ss in stab_seeds:
                            key = f"draw{d_}_seed{ss}"
                            covs, widths = [], []
                            cov_rng = np.random.default_rng(
                                ss + 1000003 * r + 10007 * mi + 101 * j)
                            for s in studies:
                                ev = eval_idx[s]
                                cal = cal_sets[s].get(m, np.array([], dtype=int))
                                if len(cal) == 0:
                                    bmean, bvar = 0.0, tau ** 2
                                else:
                                    bmean, bvar = fit_b_hbm(
                                        eta[cal], y_all[cal],
                                        np.ones(len(cal)), tau)
                                cov, width, _, _ = study_interval(
                                    eta[ev], y_all[ev], np.ones(len(ev)),
                                    bmean, bvar, method="mc", n_draw=d_,
                                    rng=cov_rng)
                                covs.append(float(cov)); widths.append(width)
                            stab[name][m][key]["cov"].append(float(np.mean(covs)))
                            stab[name][m][key]["width"].append(
                                float(np.mean(widths)))
        if (r + 1) % 10 == 0:
            print(f"split {r+1}/{args.splits} ({time.time()-t0:.0f}s)",
                  flush=True)

    rows = []
    for name in model_names:
        for m in ms:
            for alg in ("normal", "mc"):
                a = np.array(res[name][m][alg]["cov"], dtype=float)
                w = np.array(res[name][m][alg]["width"], dtype=float)
                rows.append({
                    "model": name, "m": m, "algorithm": alg,
                    "n_splits": args.splits,
                    "coverage_mean": float(a.mean()),
                    "coverage_sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                    "width_mean": float(w.mean()),
                    "width_sd": float(w.std(ddof=1)) if len(w) > 1 else 0.0,
                })
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False,
                   encoding="utf-8-sig")

    stab_rows = []
    for name in model_names:
        for m in ms:
            for key, v in stab[name][m].items():
                a = np.array(v["cov"], dtype=float)
                w = np.array(v["width"], dtype=float)
                stab_rows.append({
                    "model": name, "m": m, "setting": key,
                    "n_splits": args.stability_splits,
                    "coverage_mean": float(a.mean()) if len(a) else np.nan,
                    "coverage_sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                    "width_mean": float(w.mean()) if len(w) else np.nan,
                    "width_sd": float(w.std(ddof=1)) if len(w) > 1 else 0.0,
                })
    stability = pd.DataFrame(stab_rows)
    stability.to_csv(os.path.join(args.out, "stability.csv"), index=False,
                     encoding="utf-8-sig")

    meta = {
        "n_studies": n_studies, "n_rows": int(len(d)),
        "splits": args.splits, "stability_splits": args.stability_splits,
        "ms": ms, "models": model_names, "seed": args.seed,
        "n_draw": args.n_draw, "stability_draws": stab_draws,
        "stability_seeds": stab_seeds,
        "coverage_method": "mc", "quantile_method": "inverted_cdf",
        "note": "coverage is study-level predictive-interval coverage; "
                "width = (hi-lo)/n_peptides, averaged over studies and splits",
    }
    with open(os.path.join(args.out, "metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(summary.to_string(index=False))
    print(stability.to_string(index=False))
    print("[done]", args.out, f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
