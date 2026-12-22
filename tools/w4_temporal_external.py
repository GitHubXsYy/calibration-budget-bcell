#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Temporal external validation for the ESM-mean HBM.

Train on IEDB studies published on or before ``--cutoff`` and evaluate on the
existing clean external studies published after the cutoff.  The current external
cohort is already filtered to unseen studies/families relative to the full training
set, so the future cohort is unseen by construction.

Outputs (default methods_results/w4_temporal_external/):
  predictions.csv, metrics.json, coverage.csv, metrics_strict.json,
  metrics_full_trained_on_same_subset.json
Also writes derived cohorts under data/w4_pep_temporal/.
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
import w4_hier_bootstrap as HB  # noqa: E402
from w4_hacnet_cohort_external import coverage_groups  # noqa: E402
from w4_hier_model import (  # noqa: E402
    build_meta, estimate_tau, train_additive)

D = os.path.join(ROOT, "data", "w4_pep")
EXT = os.path.join(ROOT, "data", "w4_pep_external")
OUT = os.path.join(ROOT, "methods_results", "w4_temporal_external")


def add_years(df, meta):
    ymap = dict(zip(meta["reference_id"].astype(str),
                    pd.to_numeric(meta["reference_date"].astype(str).str[:4],
                                  errors="coerce")))
    years = []
    for v in df["refs"].astype(str):
        ys = [ymap.get(x.strip()) for x in v.split("|")]
        ys = [y for y in ys if y is not None and not (isinstance(y, float) and np.isnan(y))]
        years.append(float(max(ys)) if ys else np.nan)
    return np.asarray(years, dtype=float)


def evaluate(df, model_col, z0_col, tau, n_boot=1000, seed=917, label=""):
    dmet = df.assign(esm_hbm=df[model_col].values).copy()
    bm = HB.bootstrap_metrics(dmet, ["esm_hbm"], n_boot=n_boot, seed=seed)
    point = dict(bm["point"]["esm_hbm"])
    point["within_study_auc"], point["n_within_study"] = HB.macro_auc(
        df.y.values, df[model_col].values, df.study.values, min_n=5)
    point["macro_family_auc"], point["n_macro_family"] = HB.macro_auc(
        df.y.values, df[model_col].values, df.family.values, min_n=5)
    dd = pd.DataFrame({"study": df.study.values,
                       "y": df.y.values.astype(int),
                       "z0": df[z0_col].values})
    cg, cov = coverage_groups(dd, df[model_col].values, dd.z0.values,
                              tau ** 2, n_draw=2000, seed=seed)
    print(f"[{label}] AUC {point['auc']:.4f} Brier {point['brier']:.4f} "
          f"NLL {point['nll']:.4f} ECE {point['ece']:.4f} "
          f"coverage {cov['coverage']:.4f}", flush=True)
    return point, cov, cg, bm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", type=int, default=2015)
    ap.add_argument("--seeds", default="917,1234,2026")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--data-out", default=os.path.join(ROOT, "data", "w4_pep_temporal"))
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.data_out, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",")]
    t0 = time.time()

    train = pd.read_csv(os.path.join(D, "peptides_dedup.csv"), encoding="utf-8-sig")
    ext = pd.read_csv(os.path.join(EXT, "peptides_clean.csv"), encoding="utf-8-sig")
    meta = pd.read_csv(os.path.join(ROOT, "data", "w4_reference_meta.csv"),
                       encoding="utf-8-sig")
    train["year"] = add_years(train, meta)
    ext["year"] = add_years(ext, meta)
    X = np.load(os.path.join(D, "esm2_650m_mean.npy")).astype(np.float32)
    Xe = np.load(os.path.join(EXT, "esm2_650m_tokens.npy"))
    Le = np.load(os.path.join(EXT, "esm2_650m_tokens_lengths.npy"))
    Xe32 = Xe.astype(np.float32)
    mask_len = (np.arange(Xe32.shape[1])[None, :] < Le[:, None])
    Xmean_ext = (Xe32 * mask_len[:, :, None]).sum(1) / Le[:, None]
    assert len(train) == len(X) and len(ext) == len(Xmean_ext)

    mtr = (train.year.values <= args.cutoff)
    mte = (ext.year.values > args.cutoff)
    train_old = train[mtr].reset_index(drop=True)
    Xtr = X[mtr]
    ext_new = ext[mte].reset_index(drop=True)
    Xte = Xmean_ext[mte].astype(np.float32)
    if args.max_train:
        train_old = train_old.iloc[:args.max_train].reset_index(drop=True)
        Xtr = Xtr[:args.max_train]
    if args.max_test:
        ext_new = ext_new.iloc[:args.max_test].reset_index(drop=True)
        Xte = Xte[:args.max_test]
    print(f"train <= {args.cutoff}: {len(train_old)} rows / {train_old.refs.nunique()} "
          f"studies; external > {args.cutoff}: {len(ext_new)} rows / "
          f"{ext_new.refs.nunique()} studies", flush=True)

    train_old[["seq", "refs", "y", "host", "method", "L", "family", "year"]].to_csv(
        os.path.join(args.data_out, f"train_leq{args.cutoff}.csv"), index=False,
        encoding="utf-8-sig")
    ext_new[["seq", "refs", "y", "host", "method", "L", "family", "year",
             "clean_study_family"]].to_csv(
        os.path.join(args.data_out, f"external_gt{args.cutoff}.csv"), index=False,
        encoding="utf-8-sig")
    with open(os.path.join(args.data_out, f"prep_stats_leq{args.cutoff}.json"), "w",
              encoding="utf-8") as f:
        json.dump({
            "cutoff": args.cutoff,
            "train": {"rows": int(len(train_old)),
                      "studies": int(train_old.refs.nunique()),
                      "pos_rate": float(train_old.y.mean())},
            "external": {"rows": int(len(ext_new)),
                         "studies": int(ext_new.refs.nunique()),
                         "pos_rate": float(ext_new.y.mean())},
            "year_definition": "max publication year over all references of a component",
        }, f, indent=2)

    Mtr = build_meta(train_old)
    Mte = build_meta(ext_new, ref_df=train_old)
    studies = sorted(set(train_old.refs.astype(str)))
    sid = {s: i for i, s in enumerate(studies)}
    str_tr = np.array([sid[s] for s in train_old.refs.astype(str)])
    str_te = np.zeros(len(ext_new), dtype=np.int64)
    comp_tr = train_old["component_P1"].astype(str).values
    ytr = train_old.y.values.astype(int)
    n_studies = len(studies)

    preds = {s: np.zeros(len(ext_new)) for s in seeds}
    z0s = {s: np.zeros(len(ext_new)) for s in seeds}
    taus = {}
    for seed in seeds:
        t0s = time.time()
        res0 = train_additive(Xtr, Mtr, ytr, str_tr, comp_tr, Xte, Mte, str_te,
                              n_studies, mode="random", seed=seed,
                              epochs=args.epochs, tau=2.0)
        tau1 = estimate_tau(res0, str_tr, n_studies, 2.0)
        res = train_additive(Xtr, Mtr, ytr, str_tr, comp_tr, Xte, Mte, str_te,
                             n_studies, mode="random", seed=seed,
                             epochs=args.epochs, tau=tau1)
        preds[seed] = res["p_pop"]
        z0s[seed] = res["z0"]
        taus[seed] = tau1
        print(f"[train] seed {seed} tau {tau1:.3f} ({time.time()-t0s:.0f}s)", flush=True)

    p_ens = np.vstack([preds[s] for s in seeds]).mean(0)
    z0_ens = np.vstack([z0s[s] for s in seeds]).mean(0)
    tau_mean = float(np.mean([taus[s] for s in seeds]))
    out = ext_new.copy()
    out["study"] = out["refs"].astype(str)
    out["esm_hbm_ens"] = p_ens
    out["esm_hbm_z0_ens"] = z0_ens
    for s in seeds:
        out[f"esm_hbm_seed{s}"] = preds[s]
    out.to_csv(os.path.join(args.out, "predictions.csv"), index=False,
               encoding="utf-8-sig")
    print(f"[ensemble] tau {tau_mean:.3f}", flush=True)

    point, cov, cg, bm = evaluate(out, "esm_hbm_ens", "esm_hbm_z0_ens", tau_mean,
                                  n_boot=args.bootstrap, label="temporal")
    cg.to_csv(os.path.join(args.out, "coverage.csv"), index=False,
              encoding="utf-8-sig")
    metrics = {
        "cutoff": args.cutoff, "seeds": seeds, "epochs": args.epochs,
        "tau": tau_mean, "n": int(len(out)),
        "n_studies": int(out.refs.nunique()),
        "pos_rate": float(out.y.mean()),
        "point": point, "coverage": cov,
        "bootstrap": bm["metrics"],
        "n_boot": bm["n_boot"],
        "coverage_method": "mc", "quantile_method": "inverted_cdf",
        "n_draw": 2000,
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # strict unseen-family subset
    strict = out[out["clean_study_family"].astype(bool)].reset_index(drop=True)
    if len(strict):
        p2, c2, cg2, bm2 = evaluate(strict, "esm_hbm_ens", "esm_hbm_z0_ens",
                                     tau_mean, n_boot=args.bootstrap,
                                     label="temporal-strict")
        cg2.to_csv(os.path.join(args.out, "coverage_strict.csv"), index=False,
                   encoding="utf-8-sig")
        with open(os.path.join(args.out, "metrics_strict.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"n": int(len(strict)),
                       "n_studies": int(strict.refs.nunique()),
                       "pos_rate": float(strict.y.mean()),
                       "point": p2, "coverage": c2,
                       "bootstrap": bm2["metrics"]}, f, ensure_ascii=False, indent=2)

    # descriptive comparison: full-trained model on the same temporal subset
    try:
        fullp = pd.read_csv(os.path.join(ROOT, "methods_results",
                                         "w4_hacnet_cohort_external",
                                         "predictions.csv"), encoding="utf-8-sig")
        fullp["year"] = add_years(fullp, meta)
        fsub = fullp[fullp.year > args.cutoff].reset_index(drop=True)
        fsub["study"] = fsub["refs"].astype(str)
        if len(fsub):
            p3, c3, cg3, bm3 = evaluate(fsub, "esm_hbm_ens", "esm_hbm_z0_ens",
                                        1.45, n_boot=args.bootstrap,
                                        label="full-trained-on-temporal")
            cg3.to_csv(os.path.join(args.out, "coverage_full_trained.csv"),
                       index=False, encoding="utf-8-sig")
            with open(os.path.join(args.out,
                                   "metrics_full_trained_on_same_subset.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"n": int(len(fsub)),
                           "n_studies": int(fsub.refs.nunique()),
                           "pos_rate": float(fsub.y.mean()),
                           "point": p3, "coverage": c3,
                           "bootstrap": bm3["metrics"]}, f, ensure_ascii=False,
                          indent=2)
    except Exception as e:  # noqa: BLE001
        print("descriptive full-trained comparison skipped:", e, flush=True)

    print("[done]", args.out, f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
