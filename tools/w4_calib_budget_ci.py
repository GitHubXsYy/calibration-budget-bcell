#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Calibration-budget stability and study-cluster bootstrap CI.

Extends the external calibration-budget experiment (PROGRESS.md 9.28) from
10 x 50/50 splits of 45 studies (n>=20) to:

  * many random splits (default 200) -> mean, split SD and split 2.5/97.5 range;
  * study-cluster bootstrap (default 1000) -> 95% CI that reflects between-study
    heterogeneity, with a random split drawn for each study in every replicate;
  * nested calibration budgets (m=1,2,5,10 are prefixes of one random ordering
    of the calibration pool) and the same calibration peptides for both
    backbones, so the backbone comparison is paired.

Models: full HAC-Net and ESM-mean HBM.  For each study the evaluation half and
calibration pool are disjoint; m=0 is the uncalibrated p_pop baseline.

Outputs (methods_results/w4_calib_budget_ci/):
  curve.csv       long table: m x model x metric with mean/sd/split range/boot CI
  metrics.json    full nested result
  main_table.csv  compact table used in the report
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
    ece_rows, fit_b_hbm, gh_expit, study_interval)
from w4_run_metadata import run_metadata, file_sha256  # noqa: E402

PRED = os.path.join(ROOT, "methods_results", "w4_hacnet_cohort_external",
                    "predictions.csv")
OUT = os.path.join(ROOT, "methods_results", "w4_calib_budget_ci_mc")
STATS = ("brier_row", "ece_row", "study_macro_brier", "study_macro_abs_bias",
         "coverage", "interval_width")


def finite_sample_p(a):
    """Two-sided paired-bootstrap p value with a (k+1)/(B+1) correction.

    Returns a value bounded away from zero; no p=0.000 is ever reported.
    """
    a = np.asarray(a, dtype=float)
    b = len(a)
    if b == 0:
        return float("nan")
    k = min(int((a <= 0).sum()), int((a >= 0).sum()))
    return float(min(1.0, 2.0 * (k + 1) / (b + 1)))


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
    all_models = {
        "full": {"p": "full_ens", "z0": "full_z0_ens", "tau": args.tau_full},
        "esm_hbm": {"p": "esm_hbm_ens", "z0": "esm_hbm_z0_ens",
                    "tau": args.tau_esm},
    }
    model_names = [x.strip() for x in args.models.split(",")
                   if x.strip() in all_models]
    if not model_names:
        raise SystemExit("no valid models in --models")
    models = {k: all_models[k] for k in model_names}
    n_models, n_ms = len(model_names), len(ms)
    studies = sorted(d.study.unique())
    sid = {s: i for i, s in enumerate(studies)}
    n_studies = len(studies)
    y_all = d.y.values.astype(np.float64)
    eta = {name: d[cfg["z0"]].values.astype(np.float64)
           for name, cfg in models.items()}
    tau = {name: float(cfg["tau"]) for name, cfg in models.items()}
    print(f"studies={n_studies} rows={len(d)} ms={ms} "
          f"splits={args.splits} boot={args.boot}", flush=True)

    rng = np.random.default_rng(args.seed)
    study_rows = {s: np.where(d.study.values == s)[0] for s in studies}

    # ---- precompute every split -----------------------------------------
    # P[split] has shape (n_rows, n_models x n_ms); NaN outside eval halves.
    P = np.full((args.splits, len(d), n_models * n_ms), np.nan,
                dtype=np.float32)
    eval_idx = np.empty((args.splits, n_studies), dtype=object)
    # per split x model x m x study
    s_brier = np.zeros((args.splits, n_models, n_ms, n_studies))
    s_bias = np.zeros((args.splits, n_models, n_ms, n_studies))
    s_cov = np.zeros((args.splits, n_models, n_ms, n_studies))
    s_width = np.zeros((args.splits, n_models, n_ms, n_studies))

    split_metrics = {name: {m: {s: [] for s in STATS} for m in ms}
                     for name in model_names}
    for r in range(args.splits):
        # nested calibration sets: one random order of the pool per study
        cal_sets = {}
        for s in studies:
            idx = study_rows[s].copy()
            rng.shuffle(idx)
            half = len(idx) // 2
            ev = np.sort(idx[:half])
            pool = idx[half:]
            perm = rng.permutation(pool)
            eval_idx[r, sid[s]] = ev
            cal_sets[s] = {m: perm[:min(m, len(perm))]
                           for m in ms if m > 0}
        for mi, name in enumerate(model_names):
            for m in ms:
                col = mi * n_ms + ms.index(m)
                p_all = np.full(len(d), np.nan)
                # Separate RNG for coverage draws so split/calibration
                # RNG streams stay identical to the legacy normal runs.
                cov_rng = np.random.default_rng(
                    args.seed + 1000003 * r + 10007 * mi + 101 * ms.index(m))
                for s in studies:
                    ev = eval_idx[r, sid[s]]
                    cal = cal_sets[s].get(m, np.array([], dtype=int))
                    if len(cal) == 0:
                        bmean, bvar = 0.0, tau[name] ** 2
                    else:
                        bmean, bvar = fit_b_hbm(
                            eta[name][cal], y_all[cal],
                            np.ones(len(cal)), tau[name])
                    pe = gh_expit(eta[name][ev], bmean, bvar)
                    p_all[ev] = pe
                    s_brier[r, mi, ms.index(m), sid[s]] = float(
                        np.mean((pe - y_all[ev]) ** 2))
                    s_bias[r, mi, ms.index(m), sid[s]] = float(
                        abs(y_all[ev].mean() - pe.mean()))
                    cov, width, _, _ = study_interval(
                        eta[name][ev], y_all[ev], np.ones(len(ev)),
                        bmean, bvar, method=args.coverage,
                        n_draw=args.n_draw, rng=cov_rng)
                    s_cov[r, mi, ms.index(m), sid[s]] = float(cov)
                    s_width[r, mi, ms.index(m), sid[s]] = width
                    P[r, ev, col] = pe.astype(np.float32)
                ev_all = np.concatenate([eval_idx[r, sid[s]] for s in studies])
                pe_all = p_all[ev_all]
                ye_all = y_all[ev_all]
                sm = split_metrics[name][m]
                sm["brier_row"].append(float(np.mean((pe_all - ye_all) ** 2)))
                sm["ece_row"].append(float(ece_rows(pe_all, ye_all,
                                                    np.ones(len(pe_all)))))
                sm["study_macro_brier"].append(float(
                    s_brier[r, mi, ms.index(m)].mean()))
                sm["study_macro_abs_bias"].append(float(
                    s_bias[r, mi, ms.index(m)].mean()))
                sm["coverage"].append(float(s_cov[r, mi, ms.index(m)].mean()))
                sm["interval_width"].append(float(
                    s_width[r, mi, ms.index(m)].mean()))
        if (r + 1) % 10 == 0:
            print(f"split {r+1}/{args.splits} ({time.time()-t0:.0f}s)",
                  flush=True)

    # split-level summary
    split_summary = {name: {m: {} for m in ms} for name in model_names}
    for name in model_names:
        for m in ms:
            for s in STATS:
                a = np.array(split_metrics[name][m][s], dtype=float)
                split_summary[name][m][s] = {
                    "mean": float(a.mean()),
                    "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                    "lo": float(np.percentile(a, 2.5)),
                    "hi": float(np.percentile(a, 97.5)),
                }

    # ---- study-cluster bootstrap ----------------------------------------
    print("bootstrap", flush=True)
    boot = {name: {m: {s: [] for s in STATS} for m in ms}
            for name in model_names}
    for b in range(args.boot):
        pick = rng.integers(0, n_studies, size=n_studies)
        sp_pick = rng.integers(0, args.splits, size=n_studies)
        # row-level evaluation set for this bootstrap replicate
        idx_parts = [eval_idx[sp_pick[j], pick[j]] for j in range(n_studies)]
        y_parts = [y_all[ix] for ix in idx_parts]
        yb = np.concatenate(y_parts)
        for mi, name in enumerate(model_names):
            for m in ms:
                col = mi * n_ms + ms.index(m)
                p_parts = [P[sp_pick[j], eval_idx[sp_pick[j], pick[j]], col]
                           for j in range(n_studies)]
                pb = np.concatenate(p_parts).astype(np.float64)
                r = boot[name][m]
                r["brier_row"].append(float(np.mean((pb - yb) ** 2)))
                r["ece_row"].append(float(ece_rows(pb, yb, np.ones(len(pb)))))
                jidx = ms.index(m)
                r["study_macro_brier"].append(float(
                    s_brier[sp_pick, mi, jidx, pick].mean()))
                r["study_macro_abs_bias"].append(float(
                    s_bias[sp_pick, mi, jidx, pick].mean()))
                r["coverage"].append(float(
                    s_cov[sp_pick, mi, jidx, pick].mean()))
                r["interval_width"].append(float(
                    s_width[sp_pick, mi, jidx, pick].mean()))
        if (b + 1) % 100 == 0:
            print(f"boot {b+1}/{args.boot} ({time.time()-t0:.0f}s)", flush=True)

    out = {
        "n_studies": n_studies, "n_rows_kept": int(len(d)),
        "min_n": args.min_n, "ms": ms, "n_splits": args.splits,
        "n_boot": args.boot, "seed": args.seed,
        "tau": tau, "studies": studies,
        "coverage_method": args.coverage, "n_draw": args.n_draw,
        "quantile_method": "inverted_cdf",
        "predictions": os.path.relpath(args.predictions, ROOT),
        "predictions_sha256": file_sha256(args.predictions),
        "split_summary": split_summary, "bootstrap": {},
    }
    out.update(run_metadata(
        ROOT, __file__, coverage_method=args.coverage,
        quantile_method="inverted_cdf", n_draw=args.n_draw,
        n_splits=args.splits, n_boot=args.boot, seed=args.seed,
        min_n=args.min_n, ms=ms, models=model_names,
        tau=tau, subset_col=args.subset_col))
    for name in model_names:
        out["bootstrap"][name] = {}
        for m in ms:
            out["bootstrap"][name][str(m)] = {}
            for s in STATS:
                a = np.array(boot[name][m][s], dtype=float)
                out["bootstrap"][name][str(m)][s] = {
                    "mean": float(np.nanmean(a)),
                    "lo": float(np.nanpercentile(a, 2.5)),
                    "hi": float(np.nanpercentile(a, 97.5)),
                }

    # Paired bootstrap differences (same study cluster and same split across m /
    # across models within a replicate).
    paired = {"vs_m0": {}, "esm_minus_full": {}}
    for name in model_names:
        paired["vs_m0"][name] = {}
        for m in ms:
            paired["vs_m0"][name][str(m)] = {}
            for s in STATS:
                a = np.array(boot[name][m][s], dtype=float) - np.array(
                    boot[name][0][s], dtype=float)
                ad = np.array(split_metrics[name][m][s], dtype=float) - np.array(
                    split_metrics[name][0][s], dtype=float)
                paired["vs_m0"][name][str(m)][s] = {
                    "point": float(ad.mean()), "mean": float(np.nanmean(a)),
                    "lo": float(np.nanpercentile(a, 2.5)),
                    "hi": float(np.nanpercentile(a, 97.5)),
                    "split_mean": float(ad.mean()),
                    "split_sd": float(ad.std(ddof=1)) if len(ad) > 1 else 0.0,
                    "p_two_sided": finite_sample_p(a),
                }
    if "esm_hbm" in model_names and "full" in model_names:
        for m in ms:
            paired["esm_minus_full"][str(m)] = {}
            for s in STATS:
                a = np.array(boot["esm_hbm"][m][s], dtype=float) - np.array(
                    boot["full"][m][s], dtype=float)
                ad = np.array(split_metrics["esm_hbm"][m][s], dtype=float) - np.array(
                    split_metrics["full"][m][s], dtype=float)
                paired["esm_minus_full"][str(m)][s] = {
                    "point": float(ad.mean()), "mean": float(np.nanmean(a)),
                    "lo": float(np.nanpercentile(a, 2.5)),
                    "hi": float(np.nanpercentile(a, 97.5)),
                    "split_mean": float(ad.mean()),
                    "split_sd": float(ad.std(ddof=1)) if len(ad) > 1 else 0.0,
                    "p_two_sided": finite_sample_p(a),
                }
    out["paired_diff"] = paired

    rows = []
    for name in model_names:
        for m in ms:
            for s in STATS:
                ss = split_summary[name][m][s]
                bs = out["bootstrap"][name][str(m)][s]
                rows.append({
                    "model": name, "m": m, "metric": s,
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

    # compact table
    table = []
    for name in model_names:
        for m in ms:
            row = {"model": name, "m": m}
            for s in ("brier_row", "ece_row", "study_macro_abs_bias",
                      "coverage", "interval_width"):
                ss = split_summary[name][m][s]
                bs = out["bootstrap"][name][str(m)][s]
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
