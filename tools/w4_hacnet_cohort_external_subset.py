#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate the external IEDB cohort on stricter subsets (unseen families)."""
from __future__ import annotations

import os
import sys

import json

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from w4_hacnet_cohort_external import coverage_groups  # noqa: E402
from w4_hacnet_pilot import macro_group_auc  # noqa: E402
from w4_hier_model import metrics  # noqa: E402
import w4_hier_bootstrap as HB  # noqa: E402

PRED = os.path.join(ROOT, "methods_results", "w4_hacnet_cohort_external",
                    "predictions.csv")
OUT = os.path.join(ROOT, "methods_results", "w4_hacnet_cohort_external")
TAUS = {"full": 1.44, "noctx": 1.415, "nore": 0.0, "noboth": 0.0, "esm_hbm": 1.45}


def main():
    d = pd.read_csv(PRED, encoding="utf-8-sig")
    for label, mask in (("unseen_study", d.clean_study.astype(bool)),
                        ("unseen_study_family", d.clean_study_family.astype(bool))):
        e = d[mask].reset_index(drop=True)
        print("===", label, len(e), "peptides", e.refs.nunique(), "studies",
              "pos_rate", e.y.mean(), flush=True)
        out = {"label": label, "n": int(len(e)), "n_studies": int(e.refs.nunique()),
               "pos_rate": float(e.y.mean()), "models": {}}
        for m in ["full", "noctx", "nore", "noboth", "esm_hbm"]:
            p = e[f"{m}_ens"].values
            mm = metrics(e.y.values, p)
            mm["within_study_auc"], mm["n_within_study"] = macro_group_auc(
                e.y.values, p, e.refs.values, min_n=5)
            mm["macro_family_auc"], mm["n_macro_family"] = macro_group_auc(
                e.y.values, p, e.family.values, min_n=5)
            dd = pd.DataFrame({"study": e.refs.values, "y": e.y.values.astype(int),
                               "z0": e[f"{m}_z0_ens"].values})
            cg, cov = coverage_groups(dd, p, dd.z0.values, TAUS[m] ** 2,
                                      n_draw=2000, seed=917)
            out["models"][m] = {"point": mm, "coverage": cov}
            print(m, "AUC %.4f Brier %.4f ECE %.4f cov %.4f n10 %.4f" % (
                mm["auc"], mm["brier"], mm["ece"], cov["coverage"],
                cov["coverage_n10"]), flush=True)
        # cluster-bootstrap CIs for full and esm_hbm
        dm = e.copy()
        dm["y"] = e.y.astype(int)
        dm["full"] = e["full_ens"].values
        dm["esm_hbm"] = e["esm_hbm_ens"].values
        bm = HB.bootstrap_metrics(dm, ["full", "esm_hbm"], n_boot=1000, seed=917)
        for m in ("full", "esm_hbm"):
            out["models"][m]["ci"] = bm["metrics"][m]
        with open(os.path.join(OUT, f"metrics_{label}.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
