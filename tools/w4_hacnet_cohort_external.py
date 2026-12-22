#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Study-level external validation of mean-pool HAC-Net on a fresh IEDB sample.

Unlike the classic peptide benchmarks (BCPreds/Blind387/Chen), this cohort has
real host/method metadata and study ids.  We train the final model on the full
22,336-peptide training benchmark and predict peptides from unseen studies
(population-average p_pop).  We evaluate:
  * point metrics (AUC/AP/Brier/ECE/calibration slope)
  * within-study and macro-family AUC
  * study-level predictive-interval coverage (b unseen ~ N(0, tau^2))

The cohort is built by src/w4_pep_prep_external.py and contains only peptides
whose reference_ids and sequences are absent from the training set.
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from w4_hacnet_pilot import macro_group_auc, train_hacnet  # noqa: E402
import w4_hier_bootstrap as HB  # noqa: E402
from w4_hier_model import build_meta, estimate_tau, metrics, train_additive  # noqa: E402
from w4_quant_calib_budget import count_interval  # noqa: E402

D = os.path.join(ROOT, "data", "w4_pep")
EXT = os.path.join(ROOT, "data", "w4_pep_external")
OUT = os.path.join(ROOT, "methods_results", "w4_hacnet_cohort_external")
CONFIGS = {
    "full": {"context": True, "study": True},
    "noctx": {"context": False, "study": True},
    "nore": {"context": True, "study": False},
    "noboth": {"context": False, "study": False},
}


def coverage_groups(df, p, z0, v, n_draw=2000, seed=917):
    """Study-level 95% predictive interval coverage for unseen studies."""
    rng = np.random.default_rng(seed)
    rows = []
    for study, g in df.groupby("study"):
        y = g.y.values.astype(int)
        n = len(y)
        obs = int(y.sum())
        vv = float(max(v, 1e-12))
        bdraw = rng.normal(0.0, np.sqrt(vv), size=n_draw)
        pp = expit(g.z0.values[None, :] + bdraw[:, None])
        counts = (rng.random(pp.shape) < pp).sum(1)
        lo, hi = count_interval(counts)
        rows.append({"study": study, "n": n, "obs": obs,
                     "covered": int(lo <= obs <= hi), "lo": lo, "hi": hi})
    out = pd.DataFrame(rows)

    def m(mask):
        return float(out.loc[mask, "covered"].mean()) if mask.any() else float("nan")

    return out, {
        "coverage": m(np.ones(len(out), dtype=bool)),
        "n_studies": int(len(out)),
        "coverage_n5": m(out.n >= 5),
        "coverage_n10": m(out.n >= 10),
        "n_studies_n5": int((out.n >= 5).sum()),
        "n_studies_n10": int((out.n >= 10).sum()),
        "median_width": float(np.median((out.hi - out.lo) / out.n)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", default=os.path.join(EXT, "peptides_clean.csv"))
    ap.add_argument("--tokens", default=os.path.join(EXT, "esm2_650m_tokens.npy"))
    ap.add_argument("--lengths", default=os.path.join(EXT, "esm2_650m_tokens_lengths.npy"))
    ap.add_argument("--seeds", default="917,1234,2026")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",")]

    train = pd.read_csv(os.path.join(D, "peptides_dedup.csv"), encoding="utf-8-sig")
    X = np.load(os.path.join(D, "esm2_650m_tokens.npy"))
    L = np.load(os.path.join(D, "esm2_650m_tokens_lengths.npy"))
    M = build_meta(train)
    sp = json.load(open(os.path.join(D, "splits.json"), encoding="utf-8"))
    comp = np.array(sp["P1"]["component_of_unit"])
    ytr = train.y.values.astype(int)
    refs = train.refs.values
    studies = sorted(set(refs))
    sid = {s: i for i, s in enumerate(studies)}
    str_tr = np.array([sid[s] for s in refs])
    n_studies = len(studies)

    ext = pd.read_csv(args.external, encoding="utf-8-sig")
    Xe = np.load(args.tokens)
    Le = np.load(args.lengths)
    assert len(ext) == len(Xe) == len(Le)
    Mext = build_meta(ext, ref_df=train)
    print(f"[train] {len(train)} peptides / {n_studies} studies; "
          f"[external] {len(ext)} peptides / {ext.refs.nunique()} studies", flush=True)
    print(ext.y.value_counts().to_dict(), flush=True)

    n = len(ext)
    preds = {c: {s: np.zeros(n, dtype=np.float64) for s in seeds} for c in CONFIGS}
    z0s = {c: {s: np.zeros(n, dtype=np.float64) for s in seeds} for c in CONFIGS}
    taus = {c: {} for c in CONFIGS}

    for cname, cfg in CONFIGS.items():
        for seed in seeds:
            t0 = time.time()
            res0 = train_hacnet(
                X, L, M, ytr, str_tr, comp, Xe, Le, Mext,
                np.zeros(n, dtype=np.int64), n_studies,
                mode="mean", tau=2.0, seed=seed, epochs=args.epochs,
                use_context=cfg["context"], use_study=cfg["study"])
            if cfg["study"]:
                tau1 = estimate_tau(res0, str_tr, n_studies, 2.0)
                res = train_hacnet(
                    X, L, M, ytr, str_tr, comp, Xe, Le, Mext,
                    np.zeros(n, dtype=np.int64), n_studies,
                    mode="mean", tau=tau1, seed=seed, epochs=args.epochs,
                    use_context=cfg["context"], use_study=cfg["study"])
            else:
                tau1, res = 0.0, res0
            preds[cname][seed] = res["p_pop"]
            z0s[cname][seed] = res["z0"]
            taus[cname][seed] = tau1
            print(f"[hacnet] {cname} seed {seed} tau {tau1:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    # frozen ESM-2 mean HBM baseline
    Xmean = np.load(os.path.join(D, "esm2_650m_mean.npy")).astype(np.float32)
    Xe32 = Xe.astype(np.float32)
    mask = (np.arange(Xe32.shape[1])[None, :] < Le[:, None])
    Xmean_ext = (Xe32 * mask[:, :, None]).sum(1) / Le[:, None]
    preds["esm_hbm"] = {s: np.zeros(n) for s in seeds}
    z0s["esm_hbm"] = {s: np.zeros(n) for s in seeds}
    taus["esm_hbm"] = {}
    for seed in seeds:
        t0 = time.time()
        res0 = train_additive(Xmean, M, ytr, str_tr, comp, Xmean_ext, Mext,
                              np.zeros(n, dtype=np.int64), n_studies,
                              mode="random", seed=seed, epochs=args.epochs, tau=2.0)
        tau1 = estimate_tau(res0, str_tr, n_studies, 2.0)
        res = train_additive(Xmean, M, ytr, str_tr, comp, Xmean_ext, Mext,
                             np.zeros(n, dtype=np.int64), n_studies,
                             mode="random", seed=seed, epochs=args.epochs, tau=tau1)
        preds["esm_hbm"][seed] = res["p_pop"]
        z0s["esm_hbm"][seed] = res["z0"]
        taus["esm_hbm"][seed] = tau1
        print(f"[esm_hbm] seed {seed} tau {tau1:.3f} ({time.time()-t0:.0f}s)",
              flush=True)

    rows = {"seq": ext.seq.values, "y": ext.y.values.astype(int),
            "study": ext.refs.values, "host": ext.host.values,
            "method": ext.method.values, "family": ext.family.values}
    ens = {}
    per_seed = {}
    for cname in list(CONFIGS) + ["esm_hbm"]:
        mat = np.vstack([preds[cname][s] for s in seeds])
        p_ens = mat.mean(0)
        ens[cname] = p_ens
        rows[f"{cname}_ens"] = p_ens
        rows[f"{cname}_z0_ens"] = np.vstack([z0s[cname][s] for s in seeds]).mean(0)
        per_seed[cname] = {}
        for i, s in enumerate(seeds):
            rows[f"{cname}_seed{s}"] = mat[i]
            per_seed[cname][str(s)] = metrics(ext.y.values, mat[i])

    ext_out = ext.copy()
    for k, v in rows.items():
        if k not in ext_out.columns:
            ext_out[k] = v
    ext_out.to_csv(os.path.join(args.out, "predictions.csv"), index=False,
                   encoding="utf-8-sig")

    meta = {
        "n_train": int(len(train)), "n_external": int(n),
        "n_external_studies": int(ext.refs.nunique()),
        "external_pos_rate": float(ext.y.mean()),
        "seeds": seeds, "epochs": args.epochs,
        "configs": list(CONFIGS),
        "coverage_method": "mc", "n_draw": 2000,
        "quantile_method": "inverted_cdf",
        "ensemble": {}, "per_seed": {}, "coverage": {}, "auc_by_group": {},
        "diff": {},
    }
    dmet = ext_out.copy()
    for cname in ens:
        dmet[cname] = ext_out[f"{cname}_ens"]
    bm = HB.bootstrap_metrics(dmet, list(ens), n_boot=args.bootstrap, seed=917)
    meta["ensemble_ci"] = bm["metrics"]
    for cname, p in ens.items():
        m = dict(bm["point"][cname])
        m["within_study_auc"], m["n_within_study"] = macro_group_auc(
            ext.y.values, p, ext.refs.values, min_n=5)
        m["macro_family_auc"], m["n_macro_family"] = macro_group_auc(
            ext.y.values, p, ext.family.values, min_n=5)
        meta["ensemble"][cname] = m
        print(f"[{cname}] AUC {m['auc']:.4f} AP {m['ap']:.4f} "
              f"Brier {m['brier']:.4f} ECE {m['ece']:.4f} "
              f"withinAUC {m['within_study_auc']:.4f}", flush=True)

    # coverage: unseen study, b ~ N(0, tau^2); average z0 across seeds
    for cname in list(CONFIGS) + ["esm_hbm"]:
        tau = float(np.mean([taus[cname][s] for s in seeds]))
        dd = pd.DataFrame({"study": ext.refs.values, "y": ext.y.values.astype(int),
                           "z0": np.vstack([z0s[cname][s] for s in seeds]).mean(0)})
        cg, cov = coverage_groups(dd, ens[cname], dd.z0.values, tau ** 2,
                                  n_draw=2000, seed=917)
        meta["coverage"][cname] = cov
        cg.to_csv(os.path.join(args.out, f"coverage_{cname}.csv"), index=False,
                  encoding="utf-8-sig")
        print(f"[{cname}] coverage {cov['coverage']:.4f} "
              f"n10 {cov['coverage_n10']:.4f} tau {tau:.3f}", flush=True)

    for a, b in (("full", "noctx"), ("full", "nore"), ("full", "noboth"),
                 ("full", "esm_hbm"), ("noctx", "esm_hbm")):
        for kind in ("auc", "ap", "brier", "ece", "slope"):
            meta["diff"][f"{a}_minus_{b}_{kind}"] = HB.bootstrap_diff(
                dmet, a, b, kind, n_boot=args.bootstrap, seed=917)

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[done]", args.out, flush=True)


if __name__ == "__main__":
    main()
