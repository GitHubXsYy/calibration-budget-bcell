#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Combine and report the mean-pool HAC-Net context/study-RE ablations.

Inputs (all aligned row order):
  methods_results/w4_hacnet_pilot/oof_P*.csv             full model (context+RE)
  methods_results/w4_hacnet_ablation_noctx/...           minus context
  methods_results/w4_hacnet_ablation_nore/...            minus study RE
  methods_results/w4_hacnet_ablation_noboth/...          minus both

Outputs:
  methods_results/w4_hacnet_ablations/combined_P*.csv
  methods_results/w4_hacnet_ablations/metrics.json
  methods_results/w4_hacnet_ablations/bootstrap.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import w4_hier_bootstrap as HB  # noqa: E402
from w4_hacnet_pilot import macro_group_auc  # noqa: E402
from w4_hier_model import metrics  # noqa: E402

PILOT = os.path.join(ROOT, "methods_results", "w4_hacnet_pilot")
DIRS = {
    "full": (PILOT, "mean"),
    "noctx": (os.path.join(ROOT, "methods_results", "w4_hacnet_ablation_noctx"),
              "mean_noctx"),
    "nore": (os.path.join(ROOT, "methods_results", "w4_hacnet_ablation_nore"),
             "mean_nore"),
    "noboth": (os.path.join(ROOT, "methods_results", "w4_hacnet_ablation_noboth"),
               "mean_noboth"),
    "lenonly": (os.path.join(ROOT, "methods_results", "w4_hacnet_ablation_lenonly"),
                "mean_lenonly"),
}
OUT = os.path.join(ROOT, "methods_results", "w4_hacnet_ablations")


def coverage_diff(cg_a, cg_b, n_boot=1000, seed=917):
    """Study-cluster bootstrap for the coverage difference (multiple fold
    groups per study are kept together)."""
    rng = np.random.default_rng(seed)
    studies = cg_a.study.unique()
    a_by_s = {s: cg_a[cg_a.study == s].covered.values for s in studies}
    b_by_s = {s: cg_b[cg_b.study == s].covered.values for s in studies}
    point = float(cg_a.covered.mean() - cg_b.covered.mean())
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(studies, size=len(studies), replace=True)
        va = np.concatenate([a_by_s[s] for s in pick])
        vb = np.concatenate([b_by_s[s] for s in pick])
        vals.append(float(va.mean() - vb.mean()))
    v = np.array(vals)
    return {
        "point": point,
        "lo": float(np.percentile(v, 2.5)),
        "hi": float(np.percentile(v, 97.5)),
        "p_two_sided": float(min((v <= 0).mean(), (v >= 0).mean()) * 2),
        "n_boot": int(len(v)),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    n_boot = 1000
    out = {"models": list(DIRS), "n_boot": n_boot, "protocols": {}}
    for proto in ("P1", "P2"):
        base = pd.read_csv(os.path.join(PILOT, f"oof_{proto}.csv"),
                           encoding="utf-8-sig")
        d = base[["seq", "y", "family", "study", "fold", "seen"]].copy()
        d["y"] = d["y"].astype(int)
        d["family"] = d["family"].values
        for name, (folder, col) in DIRS.items():
            e = pd.read_csv(os.path.join(folder, f"oof_{proto}.csv"),
                            encoding="utf-8-sig")
            assert (e.seq.values == base.seq.values).all(), (proto, name)
            d[name] = e[col].values
            d[f"{name}_z0"] = e[f"{col}_z0"].values
            d[f"{name}_b"] = e[f"{col}_b"].values
            d[f"{name}_v"] = e[f"{col}_v"].values
            d[f"{name}_tau"] = e[f"{col}_tau"].values

        met = {}
        for name in DIRS:
            m = metrics(d.y.values, d[name].values)
            m["within_study_auc"], m["n_within_study"] = macro_group_auc(
                d.y.values, d[name].values, d.study.values, min_n=5)
            m["macro_family_auc"], m["n_macro_family"] = macro_group_auc(
                d.y.values, d[name].values, d.family.values, min_n=5)
            met[name] = m
            print(f"[{proto}] {name:7s} AUC {m['auc']:.4f} AP {m['ap']:.4f} "
                  f"Brier {m['brier']:.4f} ECE {m['ece']:.4f} "
                  f"slope {m['calib_slope']:.3f} withinAUC {m['within_study_auc']:.4f}",
                  flush=True)

        # coverage groups
        cg = {}
        for name in DIRS:
            tau = float(np.nanmedian(d[f"{name}_tau"].values))
            dd = d.copy()
            dd["fixed_part"] = dd[f"{name}_z0"]
            dd["bhat"] = dd[f"{name}_b"]
            dd["bvar"] = dd[f"{name}_v"]
            cg[name] = HB.make_coverage_groups(dd, name, tau, "random",
                                               n_draw=2000, seed=917)
            print(f"[{proto}] {name:7s} coverage {cg[name].covered.mean():.4f} "
                  f"n10 {cg[name][cg[name].n >= 10].covered.mean():.4f} "
                  f"tau {tau:.3f}", flush=True)

        diffs = {}
        for other in ("noctx", "nore", "noboth", "lenonly"):
            for kind in ("auc", "ap", "brier", "ece", "slope"):
                diffs[f"full_minus_{other}_{kind}"] = HB.bootstrap_diff(
                    d, "full", other, kind, n_boot=n_boot, seed=917)
        covdiff = {}
        for other in ("noctx", "nore", "noboth", "lenonly"):
            covdiff[f"full_minus_{other}"] = coverage_diff(
                cg["full"], cg[other], n_boot=n_boot, seed=917)

        out["protocols"][proto] = {
            "metrics": met,
            "coverage": {k: HB.bootstrap_coverage(v, n_boot=n_boot, seed=917)
                         for k, v in cg.items()},
            "metric_diff_full_vs_ablation": diffs,
            "coverage_diff_full_vs_ablation": covdiff,
            "n": int(len(d)),
        }
        d.to_csv(os.path.join(OUT, f"combined_{proto}.csv"), index=False,
                 encoding="utf-8-sig")
        combo = pd.concat([g.assign(model=k) for k, g in cg.items()],
                          ignore_index=True)
        combo.to_csv(os.path.join(OUT, f"coverage_groups_{proto}.csv"), index=False,
                     encoding="utf-8-sig")

    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done]", OUT, flush=True)


if __name__ == "__main__":
    main()
