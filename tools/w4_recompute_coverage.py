#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Recompute study-level coverage with the unified inverted-CDF quantile rule.

All point predictions, posterior summaries, tau values and splits are already
saved.  Only the interval endpoints (and therefore coverage/width) are
recomputed using the final discrete-count quantile definition
(``numpy.quantile(..., method='inverted_cdf')``).  Models are NOT retrained.

The previous coverage files are copied to
``report/archive/quantile_pre_inverted_2026-12-21/`` before being replaced.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import w4_hier_bootstrap as HB  # noqa: E402
from w4_hacnet_cohort_external import coverage_groups  # noqa: E402
from w4_run_metadata import run_metadata  # noqa: E402

RES = os.path.join(ROOT, "methods_results")
ARCH = os.path.join(ROOT, "report", "archive", "quantile_pre_inverted_2026-12-21")
FILES = [
    os.path.join(RES, "w4_hier", "coverage_groups_P1.csv"),
    os.path.join(RES, "w4_hier", "coverage_groups_P2.csv"),
    os.path.join(RES, "w4_hacnet_ablations", "coverage_groups_P1.csv"),
    os.path.join(RES, "w4_hacnet_ablations", "coverage_groups_P2.csv"),
    os.path.join(RES, "w4_hacnet_cohort_external", "coverage_full.csv"),
    os.path.join(RES, "w4_hacnet_cohort_external", "coverage_noctx.csv"),
    os.path.join(RES, "w4_hacnet_cohort_external", "coverage_nore.csv"),
    os.path.join(RES, "w4_hacnet_cohort_external", "coverage_noboth.csv"),
    os.path.join(RES, "w4_hacnet_cohort_external", "coverage_esm_hbm.csv"),
    os.path.join(RES, "w4_temporal_external", "coverage.csv"),
    os.path.join(RES, "w4_temporal_external", "coverage_strict.csv"),
    os.path.join(RES, "w4_temporal_external", "coverage_full_trained.csv"),
    os.path.join(RES, "w4_bcipep_external", "coverage.csv"),
]


def backup(paths):
    os.makedirs(ARCH, exist_ok=True)
    for p in paths:
        if os.path.exists(p):
            rel = os.path.relpath(p, RES)
            dst = os.path.join(ARCH, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                shutil.copy2(p, dst)


def add_model(df, model):
    df = df.copy()
    df["model"] = model
    return df[["fold", "study", "n", "obs", "seen", "covered", "lo", "hi", "model"]]


def recompute_internal():
    for proto in ("P1", "P2"):
        print(f"[internal {proto}]", flush=True)
        d = pd.read_csv(os.path.join(RES, "w4_hier", f"oof_{proto}.csv"),
                        encoding="utf-8-sig")
        tau_use = float(np.nanmedian(d["hbm_tau"].values))
        parts = []
        # HBM: random study effect
        dd = d.copy()
        dd["fixed_part"] = d["hbm_z0"].values
        dd["bhat"] = d["hbm_b"].values
        dd["bvar"] = d["hbm_v"].values
        dd["seen"] = d["hbm_seen"].values
        parts.append(add_model(HB.make_coverage_groups(
            dd, "hbm", tau_use, "random", n_draw=2000, seed=917), "hbm"))
        # Other hierarchical-benchmark models: fixed p (no study effect)
        for name in ("std", "meta", "additive"):
            dd = d.copy()
            dd["pvalue"] = d[name].values
            parts.append(add_model(HB.make_coverage_groups(
                dd, "pvalue", 2.0, "fixed", n_draw=2000, seed=917), name))
        # std + post-hoc study RE sensitivity
        dd = d.copy()
        p = np.clip(d["std"].values, 1e-6, 1 - 1e-6)
        dd["fixed_part"] = np.log(p / (1 - p))
        dd["bhat"] = 0.0
        dd["bvar"] = tau_use ** 2
        parts.append(add_model(HB.make_coverage_groups(
            dd, "std_plus_re", tau_use, "random", n_draw=2000, seed=917),
            "std_plus_re"))
        cg = pd.concat(parts, ignore_index=True)
        cg.to_csv(os.path.join(RES, "w4_hier", f"coverage_groups_{proto}.csv"),
                  index=False, encoding="utf-8-sig")
        print(cg.groupby("model").covered.mean().to_string(), flush=True)

        # HAC-Net ablations
        a = pd.read_csv(os.path.join(RES, "w4_hacnet_ablations",
                                    f"combined_{proto}.csv"),
                        encoding="utf-8-sig")
        parts = []
        for name in ("full", "noctx", "nore", "noboth", "lenonly"):
            aa = a.copy()
            aa["fixed_part"] = a[f"{name}_z0"].values
            aa["bhat"] = a[f"{name}_b"].values
            aa["bvar"] = a[f"{name}_v"].values
            aa["seen"] = a["seen"].values
            parts.append(add_model(HB.make_coverage_groups(
                aa, name, float(np.nanmedian(a[f"{name}_tau"].values)),
                "random", n_draw=2000, seed=917), name))
        cg = pd.concat(parts, ignore_index=True)
        cg.to_csv(os.path.join(RES, "w4_hacnet_ablations",
                               f"coverage_groups_{proto}.csv"),
                  index=False, encoding="utf-8-sig")
        print(cg.groupby("model").covered.mean().to_string(), flush=True)


def recompute_external():
    print("[external IEDB]", flush=True)
    ext = pd.read_csv(os.path.join(RES, "w4_hacnet_cohort_external",
                                   "predictions.csv"),
                      encoding="utf-8-sig")
    tau = {"full": 1.440, "noctx": 1.415, "nore": 0.0, "noboth": 0.0,
           "esm_hbm": 1.450}
    met_path = os.path.join(RES, "w4_hacnet_cohort_external", "metrics.json")
    met = json.load(open(met_path, encoding="utf-8"))
    for model, tau_v in tau.items():
        dd = pd.DataFrame({"study": ext["refs"].values,
                           "y": ext["y"].values.astype(int),
                           "z0": ext[f"{model}_z0_ens"].values})
        cg, cov = coverage_groups(dd, ext[f"{model}_ens"].values,
                                  dd.z0.values, tau_v ** 2,
                                  n_draw=2000, seed=917)
        cg.to_csv(os.path.join(RES, "w4_hacnet_cohort_external",
                               f"coverage_{model}.csv"),
                  index=False, encoding="utf-8-sig")
        met["coverage"][model] = cov
        print(f"  {model}: {cov['coverage']:.4f} n10 {cov['coverage_n10']:.4f}",
              flush=True)
    met["coverage_method"] = "mc"
    met["quantile_method"] = "inverted_cdf"
    met["n_draw"] = 2000
    met.update(run_metadata(ROOT, __file__, coverage_method="mc",
                            quantile_method="inverted_cdf", n_draw=2000))
    json.dump(met, open(met_path, "w", encoding="utf-8"), ensure_ascii=False,
              indent=2)


def recompute_temporal():
    print("[temporal IEDB]", flush=True)
    base = os.path.join(RES, "w4_temporal_external")
    pred = pd.read_csv(os.path.join(base, "predictions.csv"),
                       encoding="utf-8-sig")
    tau = 1.4786347286459094
    specs = [
        ("coverage.csv", "metrics.json", pred, tau),
    ]
    strict = pred[pred["clean_study_family"].astype(bool)].reset_index(drop=True)
    specs.append(("coverage_strict.csv", "metrics_strict.json", strict, tau))
    fullp = pd.read_csv(os.path.join(RES, "w4_hacnet_cohort_external",
                                     "predictions.csv"),
                        encoding="utf-8-sig")
    # year mapping uses reference metadata; reproduce the temporal subset
    meta = pd.read_csv(os.path.join(ROOT, "data", "w4_reference_meta.csv"),
                       encoding="utf-8-sig")
    ymap = dict(zip(meta["reference_id"].astype(str),
                    pd.to_numeric(meta["reference_date"].astype(str).str[:4],
                                  errors="coerce")))
    def year_of(v):
        ys = [ymap.get(x.strip()) for x in str(v).split("|")]
        ys = [y for y in ys if y is not None and not (isinstance(y, float) and np.isnan(y))]
        return float(max(ys)) if ys else np.nan
    fullp["year"] = [year_of(v) for v in fullp["refs"]]
    fsub = fullp[fullp.year > 2015].reset_index(drop=True)
    specs.append(("coverage_full_trained.csv",
                  "metrics_full_trained_on_same_subset.json", fsub, 1.45))
    for cov_file, met_file, frame, tau_v in specs:
        dd = pd.DataFrame({"study": frame["refs"].astype(str).values,
                           "y": frame["y"].values.astype(int),
                           "z0": frame["esm_hbm_z0_ens"].values})
        cg, cov = coverage_groups(dd, frame["esm_hbm_ens"].values,
                                  dd.z0.values, tau_v ** 2,
                                  n_draw=2000, seed=917)
        cg.to_csv(os.path.join(base, cov_file), index=False,
                  encoding="utf-8-sig")
        mp = os.path.join(base, met_file)
        met = json.load(open(mp, encoding="utf-8"))
        met["coverage"] = cov
        met["tau"] = tau_v
        met["coverage_method"] = "mc"
        met["quantile_method"] = "inverted_cdf"
        met["n_draw"] = 2000
        json.dump(met, open(mp, "w", encoding="utf-8"), ensure_ascii=False,
                  indent=2)
        print(f"  {cov_file}: {cov['coverage']:.4f}", flush=True)


def recompute_bcipep():
    print("[Bcipep]", flush=True)
    base = os.path.join(RES, "w4_bcipep_external")
    pred = pd.read_csv(os.path.join(base, "predictions.csv"),
                       encoding="utf-8-sig")
    mp = os.path.join(base, "metrics.json")
    met = json.load(open(mp, encoding="utf-8"))
    tau = float(met["tau"])
    dd = pd.DataFrame({"study": pred["study"].astype(str).values,
                       "y": pred["y"].values.astype(int),
                       "z0": pred["esm_hbm_z0_ens"].values})
    cg, cov = coverage_groups(dd, pred["esm_hbm_ens"].values,
                              dd.z0.values, tau ** 2, n_draw=2000, seed=917)
    cov["coverage_n20"] = float(cg.loc[cg.n >= 20, "covered"].mean()) \
        if (cg.n >= 20).any() else float("nan")
    cov["n_studies_n20"] = int((cg.n >= 20).sum())
    cg.to_csv(os.path.join(base, "coverage.csv"), index=False,
              encoding="utf-8-sig")
    met["coverage"] = cov
    met["coverage_method"] = "mc"
    met["quantile_method"] = "inverted_cdf"
    met["n_draw"] = 2000
    json.dump(met, open(mp, "w", encoding="utf-8"), ensure_ascii=False,
              indent=2)
    print(f"  {cov['coverage']:.4f} n10 {cov['coverage_n10']:.4f}", flush=True)


def main():
    backup(FILES)
    recompute_internal()
    recompute_external()
    recompute_temporal()
    recompute_bcipep()
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
