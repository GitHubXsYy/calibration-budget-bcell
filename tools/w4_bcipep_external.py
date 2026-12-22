#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate the IEDB-trained ESM-mean HBM on the Bcipep database.

Bcipep is an independent curated B-cell epitope database (Saha et al. 2005).
The clean benchmark is built by ``w4_bcipep_prepare.py`` (standard amino acids,
8-30 aa, overlap audit against IEDB training and external cohorts).  Labels are
Bcipep immunogenicity categories: positive = immunogenic/immunodominant,
negative = null-immunogenic.  Study = citation.  Host and method are mapped to
the IEDB context vocabulary, but Bcipep has no IEDB assay base-rate metadata.

Models trained on the full IEDB binary benchmark (seed 917/1234/2026):
  esm_hbm       frozen ESM-mean + context + study random intercept (p_pop)
  esm_only      frozen ESM-mean MLP (no context)
  esm_ctx_nore  frozen ESM-mean + context, no study random effect
  std_mlp       standard MLP on concatenated ESM-mean + context
  meta_only     logistic regression on context only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import w4_hier_bootstrap as HB  # noqa: E402
from w4_hacnet_cohort_external import coverage_groups  # noqa: E402
from w4_hier_model import (build_meta, estimate_tau, train_additive)  # noqa: E402
import w4_pep_baseline as B  # noqa: E402

D = os.path.join(ROOT, "data", "w4_pep")
EXT = os.path.join(ROOT, "data", "w4_bcipep")
OUT = os.path.join(ROOT, "methods_results", "w4_bcipep_external")


def metrics_block(d, keys):
    out = {}
    for k in keys:
        y = d.y.values
        p = d[k].values
        m = {kind: HB.metric(y, p, kind)
             for kind in ("auc", "ap", "brier", "nll", "ece", "slope")}
        m["within_study_auc"], m["n_within_study"] = HB.macro_auc(
            y, p, d.study.values, min_n=5)
        out[k] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="917,1234,2026")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",")]
    t0 = time.time()

    train = pd.read_csv(os.path.join(D, "peptides_dedup.csv"), encoding="utf-8-sig")
    Xtr = np.load(os.path.join(D, "esm2_650m_mean.npy")).astype(np.float32)
    sp = json.load(open(os.path.join(D, "splits.json"), encoding="utf-8"))
    comp_tr = np.array(sp["P1"]["component_of_unit"])
    Mtr = build_meta(train)

    ext = pd.read_csv(os.path.join(EXT, "peptides_bcipep_clean.csv"),
                      encoding="utf-8-sig")
    ext["y"] = ext.label.values.astype(int)
    Xte = np.load(os.path.join(EXT, "esm2_650m_mean.npy")).astype(np.float32)
    assert len(ext) == len(Xte)
    Mte = build_meta(ext, ref_df=train)

    ytr = train.y.values.astype(int)
    yte = ext.label.values.astype(int)
    studies = sorted(set(train.refs.astype(str)))
    sid = {s: i for i, s in enumerate(studies)}
    str_tr = np.array([sid[s] for s in train.refs.astype(str)])
    str_te = np.zeros(len(ext), dtype=np.int64)
    n_studies = len(studies)

    # main model: three seeds, one Laplace-EM tau update each
    preds = {s: np.zeros(len(ext)) for s in seeds}
    z0s = {s: np.zeros(len(ext)) for s in seeds}
    taus = {}
    for seed in seeds:
        ts = time.time()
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
        print(f"[esm_hbm] seed {seed} tau {tau1:.3f} ({time.time()-ts:.0f}s)",
              flush=True)
    ext["esm_hbm_ens"] = np.vstack([preds[s] for s in seeds]).mean(0)
    ext["esm_hbm_z0_ens"] = np.vstack([z0s[s] for s in seeds]).mean(0)
    tau_mean = float(np.mean(list(taus.values())))
    for s in seeds:
        ext[f"esm_hbm_seed{s}"] = preds[s]

    # comparators
    for seed in seeds:
        ts = time.time()
        ext[f"esm_only_seed{seed}"] = B.train_mlp(
            Xtr, ytr, comp_tr, Xte, seed=seed)[0]
        ext[f"std_mlp_seed{seed}"] = B.train_mlp(
            np.hstack([Xtr, Mtr]), ytr, comp_tr, np.hstack([Xte, Mte]),
            seed=seed)[0]
        ext[f"esm_ctx_nore_seed{seed}"] = train_additive(
            Xtr, Mtr, ytr, str_tr, comp_tr, Xte, Mte, str_te, n_studies,
            mode="none", seed=seed, epochs=args.epochs, tau=tau_mean)["p_pop"]
        print(f"[comparators] seed {seed} ({time.time()-ts:.0f}s)", flush=True)
    ext["esm_only_ens"] = np.vstack(
        [ext[f"esm_only_seed{s}"] for s in seeds]).mean(0)
    ext["std_mlp_ens"] = np.vstack(
        [ext[f"std_mlp_seed{s}"] for s in seeds]).mean(0)
    ext["esm_ctx_nore_ens"] = np.vstack(
        [ext[f"esm_ctx_nore_seed{s}"] for s in seeds]).mean(0)
    ext["meta_only"] = B.fit_lr(Mtr, ytr, Mte)
    ext["study"] = ext.study.astype(str)

    keys = ["esm_hbm_ens", "esm_only_ens", "esm_ctx_nore_ens",
            "std_mlp_ens", "meta_only"]
    point = metrics_block(ext, keys)

    dmet = ext.assign(esm_hbm=ext.esm_hbm_ens.values).copy()
    bm = HB.bootstrap_metrics(dmet, ["esm_hbm"], n_boot=args.bootstrap,
                              seed=917)

    dd = pd.DataFrame({"study": ext.study.values, "y": yte,
                       "z0": ext.esm_hbm_z0_ens.values})
    cg, cov = coverage_groups(dd, ext.esm_hbm_ens.values, dd.z0.values,
                              tau_mean ** 2, n_draw=2000, seed=917)
    cov["coverage_n20"] = float(cg.loc[cg.n >= 20, "covered"].mean()) \
        if (cg.n >= 20).any() else float("nan")
    cov["n_studies_n20"] = int((cg.n >= 20).sum())

    ext.to_csv(os.path.join(args.out, "predictions.csv"), index=False,
               encoding="utf-8-sig")
    cg.to_csv(os.path.join(args.out, "coverage.csv"), index=False,
              encoding="utf-8-sig")
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "database": "Bcipep (non-redundant release; Zenodo 10.5281/zenodo.20117401)",
            "cutoff": None, "seeds": seeds, "epochs": args.epochs,
            "tau": tau_mean, "tau_by_seed": taus,
            "n": int(len(ext)), "n_studies": int(ext.study.nunique()),
            "pos_rate": float(yte.mean()),
            "group_sizes": {
                "n_studies_both_labels": int(
                    ((ext.groupby("study").label.sum() > 0) &
                     (ext.groupby("study").label.sum() <
                      ext.groupby("study").size())).sum()),
                "n_studies_n10": int((ext.groupby("study").size() >= 10).sum()),
                "n_studies_n20": int((ext.groupby("study").size() >= 20).sum()),
            },
            "point": point,
            "coverage": cov,
            "bootstrap": bm["metrics"],
            "n_boot": bm["n_boot"],
            "coverage_method": "mc", "quantile_method": "inverted_cdf",
            "n_draw": 2000,
        }, f, ensure_ascii=False, indent=2)
    print("[done]", args.out, f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
