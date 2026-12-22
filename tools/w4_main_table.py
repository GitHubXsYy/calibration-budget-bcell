#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""W4 main-model formalization: ESM-mean HBM main table.

Collects the already-generated, canonical OOF/prediction artifacts and writes
one consistent main table and one supplementary table:

  * internal P1 (antigen-family + near-duplicate splits) and P2 (study-held-out)
  * independent IEDB external cohort (6,202 peptides / 328 unseen studies)

Main models (primary comparison):
  * ESM-mean HBM  : frozen ESM-2 650M mean + assay context + study random intercept
  * HAC-Net full  : mean-pool token encoder + context + study random intercept
  * HAC-Net noctx : HAC-Net without assay context
  * HAC-Net nore  : HAC-Net without study random intercept

Primary metrics: Brier / ECE / study-level coverage. AUC/AP are secondary.
Uncertainty: study-cluster bootstrap (B=1000, seed 917) for point metrics and
for study-level coverage.  Coverage for internal protocols uses the saved
coverage-group files (one group per fold x study); for the external cohort one
group per unseen study.

Outputs (methods_results/w4_main/):
  main_table.csv, main_table.json, main_table.md,
  supplementary_table.csv, supplementary_table.json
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
import w4_hier_bootstrap as HB  # noqa: E402
from w4_run_metadata import run_metadata  # noqa: E402

RES = os.path.join(ROOT, "methods_results")
HIER = os.path.join(RES, "w4_hier")
ABL = os.path.join(RES, "w4_hacnet_ablations")
EXT = os.path.join(RES, "w4_hacnet_cohort_external")
OUT = os.path.join(RES, "w4_main")

MAIN_MODELS = {
    "esm_hbm": "ESM-mean HBM",
    "hacnet_full": "HAC-Net full",
    "hacnet_noctx": "HAC-Net no-context",
    "hacnet_nore": "HAC-Net no-RE",
}

SUPP_MODELS = {
    "std": "Standard MLP (ESM+context)",
    "esm_only": "ESM-only MLP",
    "esm_ctx_nore": "ESM+context, no RE",
    "esm_ctx_fe": "ESM+context, study FE",
    "meta": "Meta-only LR",
    "hacnet_noboth": "HAC-Net no-context/no-RE",
    "hacnet_lenonly": "HAC-Net length-only context",
}

PROTOCOLS = ("P1", "P2")
METRICS = ("auc", "ap", "brier", "nll", "ece", "slope")
PRIMARY = ("brier", "ece", "coverage")


def load_internal(proto):
    base = pd.read_csv(os.path.join(ABL, f"combined_{proto}.csv"),
                       encoding="utf-8-sig")
    h = pd.read_csv(os.path.join(HIER, f"oof_{proto}.csv"),
                    encoding="utf-8-sig")
    assert (base.seq.values == h.seq.values).all(), f"seq alignment {proto}"
    assert (base.y.values == h.y.values).all(), f"y alignment {proto}"
    d = base[["seq", "y", "study", "family", "fold", "seen"]].copy()
    d["y"] = d.y.astype(int)
    d["esm_hbm"] = h["hbm"].values
    d["std"] = h["std"].values
    d["esm_only"] = h["esm"].values
    d["esm_ctx_nore"] = h["additive"].values
    d["esm_ctx_fe"] = h["hbm_fe"].values
    d["meta"] = h["meta"].values
    for name in ("full", "noctx", "nore", "noboth", "lenonly"):
        d[f"hacnet_{name}"] = base[name].values
    return d


def load_external():
    d = pd.read_csv(os.path.join(EXT, "predictions.csv"), encoding="utf-8-sig")
    d = d.rename(columns={
        "full_ens": "hacnet_full",
        "noctx_ens": "hacnet_noctx",
        "nore_ens": "hacnet_nore",
        "noboth_ens": "hacnet_noboth",
        "esm_hbm_ens": "esm_hbm",
    })
    d["y"] = d.y.astype(int)
    return d


def coverage_groups_internal(proto):
    """Return {model_key: DataFrame(study, n, covered)} from saved files."""
    out = {}
    h = pd.read_csv(os.path.join(HIER, f"coverage_groups_{proto}.csv"),
                    encoding="utf-8-sig")
    mp = {"esm_hbm": "hbm", "std": "std", "esm_only": "esm",
          "esm_ctx_nore": "additive", "esm_ctx_fe": "hbm_fe",
          "meta": "meta"}
    for key, col in mp.items():
        g = h[h.model == col]
        if len(g):
            out[key] = g[["study", "n", "covered"]].copy()
    a = pd.read_csv(os.path.join(ABL, f"coverage_groups_{proto}.csv"),
                    encoding="utf-8-sig")
    for name in ("full", "noctx", "nore", "noboth", "lenonly"):
        g = a[a.model == name]
        if len(g):
            out[f"hacnet_{name}"] = g[["study", "n", "covered"]].copy()
    return out


def coverage_groups_external():
    out = {}
    for key, fn in {
        "esm_hbm": "esm_hbm", "hacnet_full": "full",
        "hacnet_noctx": "noctx", "hacnet_nore": "nore",
        "hacnet_noboth": "noboth",
    }.items():
        p = os.path.join(EXT, f"coverage_{fn}.csv")
        if os.path.exists(p):
            g = pd.read_csv(p, encoding="utf-8-sig")
            out[key] = g[["study", "n", "covered"]].copy()
    return out


def coverage_point(cg):
    return {
        "coverage": float(cg.covered.mean()),
        "coverage_n10": float(cg.loc[cg.n >= 10, "covered"].mean())
        if (cg.n >= 10).any() else float("nan"),
        "n_groups": int(len(cg)),
        "n_groups_n10": int((cg.n >= 10).sum()),
    }


def point_metrics(d, keys):
    y = d.y.values
    out = {}
    for key in keys:
        p = d[key].values
        m = {k: HB.metric(y, p, k) for k in METRICS}
        m["within_study_auc"], m["n_within_study"] = HB.macro_auc(
            y, p, d.study.values, min_n=5)
        out[key] = m
    return out


def ci_from_bootstrap(bm, key):
    return bm["metrics"][key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=917)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    point = {}
    cis = {}
    coverage = {}
    coverage_ci = {}
    n_info = {}
    bm_internal = {}

    for proto in PROTOCOLS:
        d = load_internal(proto)
        keys = list(MAIN_MODELS) + [k for k in SUPP_MODELS if k in d.columns]
        point[proto] = point_metrics(d, keys)
        cgs = coverage_groups_internal(proto)
        coverage[proto] = {k: coverage_point(cgs[k]) for k in keys if k in cgs}
        coverage_ci[proto] = {
            k: HB.bootstrap_coverage(cgs[k], n_boot=args.bootstrap,
                                     seed=args.seed)
            for k in cgs
        }
        n_info[proto] = {"n": int(len(d)),
                         "n_studies": int(d.study.nunique()),
                         "n_groups": int(len(cgs.get("esm_hbm", []))),
                         "pos_rate": float(d.y.mean())}
        print(f"[{proto}] bootstrap metrics ({args.bootstrap} reps)", flush=True)
        t0 = time.time()
        bm = HB.bootstrap_metrics(d, list(MAIN_MODELS),
                                  n_boot=args.bootstrap, seed=args.seed)
        bm_internal[proto] = bm
        print(f"[{proto}] bootstrap done ({time.time()-t0:.0f}s)", flush=True)
        cis[proto] = bm["metrics"]

    d = load_external()
    keys = [k for k in list(MAIN_MODELS) + list(SUPP_MODELS) if k in d.columns]
    point["External"] = point_metrics(d, keys)
    cgs = coverage_groups_external()
    coverage["External"] = {k: coverage_point(cgs[k]) for k in keys if k in cgs}
    coverage_ci["External"] = {
        k: HB.bootstrap_coverage(cgs[k], n_boot=args.bootstrap, seed=args.seed)
        for k in cgs
    }
    n_info["External"] = {"n": int(len(d)),
                          "n_studies": int(d.study.nunique()),
                          "n_groups": int(len(cgs.get("esm_hbm", []))),
                          "pos_rate": float(d.y.mean())}
    # External metric CIs: same study-cluster bootstrap definition as internal,
    # computed here so that NLL (and all other metrics) are available.
    print(f"[External] bootstrap metrics ({args.bootstrap} reps)", flush=True)
    t0 = time.time()
    bm_ext = HB.bootstrap_metrics(d, list(MAIN_MODELS),
                                  n_boot=args.bootstrap, seed=args.seed)
    cis["External"] = bm_ext["metrics"]
    print(f"[External] bootstrap done ({time.time()-t0:.0f}s)", flush=True)

    # ---- tidy main table -------------------------------------------------
    rows = []
    for dataset in ("P1", "P2", "External"):
        for key in MAIN_MODELS:
            if key not in point[dataset]:
                continue
            r = {"dataset": dataset, "model": key,
                 "model_label": MAIN_MODELS[key],
                 "n": n_info[dataset]["n"],
                 "n_studies": n_info[dataset]["n_studies"],
                 "pos_rate": round(n_info[dataset]["pos_rate"], 4)}
            for k in METRICS:
                r[k] = point[dataset][key][k]
                if key in cis[dataset] and k in cis[dataset][key]:
                    r[f"{k}_lo"] = cis[dataset][key][k]["lo"]
                    r[f"{k}_hi"] = cis[dataset][key][k]["hi"]
            for k in ("coverage", "coverage_n10"):
                r[k] = coverage[dataset][key][k]
                cci = coverage_ci[dataset].get(key, {})
                if k == "coverage":
                    r["coverage_lo"] = cci.get("lo")
                    r["coverage_hi"] = cci.get("hi")
                else:
                    r["coverage_n10_lo"] = cci.get("lo_n10")
                    r["coverage_n10_hi"] = cci.get("hi_n10")
            r["within_study_auc"] = point[dataset][key]["within_study_auc"]
            r["n_within_study"] = point[dataset][key]["n_within_study"]
            rows.append(r)
    main_df = pd.DataFrame(rows)

    supp_rows = []
    for dataset in ("P1", "P2", "External"):
        for key, label in list(MAIN_MODELS.items()) + list(SUPP_MODELS.items()):
            if key not in point[dataset]:
                continue
            r = {"dataset": dataset, "model": key, "model_label": label,
                 "n": n_info[dataset]["n"],
                 "n_studies": n_info[dataset]["n_studies"]}
            for k in METRICS:
                r[k] = point[dataset][key][k]
            for k in ("coverage", "coverage_n10"):
                r[k] = coverage[dataset].get(key, {}).get(k, np.nan)
            r["within_study_auc"] = point[dataset][key]["within_study_auc"]
            supp_rows.append(r)
    supp_df = pd.DataFrame(supp_rows)

    main_df.to_csv(os.path.join(args.out, "main_table.csv"), index=False,
                   encoding="utf-8-sig")
    supp_df.to_csv(os.path.join(args.out, "supplementary_table.csv"),
                   index=False, encoding="utf-8-sig")
    table_meta = {
        "n_boot": args.bootstrap, "seed": args.seed,
        "coverage_method": "mc", "quantile_method": "inverted_cdf",
        "n_draw": 2000,
        "main_models": MAIN_MODELS,
        "datasets": n_info,
        "main_table": rows,
        "supplementary": supp_rows,
        "internal_bootstrap": bm_internal,
    }
    table_meta.update(run_metadata(
        ROOT, __file__, n_boot=args.bootstrap, seed=args.seed,
        coverage_method="mc", quantile_method="inverted_cdf", n_draw=2000))
    with open(os.path.join(args.out, "main_table.json"), "w",
              encoding="utf-8") as f:
        json.dump(table_meta, f, ensure_ascii=False, indent=2)

    # ---- markdown --------------------------------------------------------
    def fmt(x, nd=3):
        return "" if pd.isna(x) else f"{x:.{nd}f}"

    def cell(row, k, nd=3):
        if pd.isna(row.get(k)):
            return ""
        s = fmt(row[k], nd)
        lo, hi = row.get(f"{k}_lo"), row.get(f"{k}_hi")
        if lo is not None and hi is not None and not (pd.isna(lo) or pd.isna(hi)):
            s += f" [{fmt(lo, nd)}, {fmt(hi, nd)}]"
        return s

    lines = ["# W4 main table — ESM-mean HBM (primary) vs HAC-Net branches",
             "",
             "Point estimates with study-cluster bootstrap 95% CIs (B="
             f"{args.bootstrap}, seed {args.seed}). Primary metrics: Brier, NLL, "
             "ECE, study-level coverage; AUC is secondary.",
             ""]
    for dataset in ("P1", "P2", "External"):
        sub = main_df[main_df.dataset == dataset]
        if not len(sub):
            continue
        info = n_info[dataset]
        lines.append(f"## {dataset} (n={info['n']}, studies={info['n_studies']}, "
                     f"pos rate={info['pos_rate']:.3f})")
        lines.append("")
        lines.append("| Model | AUC | Brier | NLL | ECE | Coverage | n≥10 coverage | "
                     "within-study AUC |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, row in sub.iterrows():
            lines.append("| " + row.model_label + " | "
                         + " | ".join([
                             cell(row, "auc"),
                             cell(row, "brier"),
                             cell(row, "nll"),
                             cell(row, "ece"),
                             cell(row, "coverage"),
                             cell(row, "coverage_n10"),
                             fmt(row.within_study_auc, 3),
                         ]) + " |")
        lines.append("")
    lines.append("## Supplementary models (point estimates)")
    lines.append("")
    lines.append("| Dataset | Model | AUC | Brier | NLL | ECE | Coverage | n≥10 cov | "
                 "within-study AUC |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in supp_df.iterrows():
        lines.append(f"| {row.dataset} | {row.model_label} | "
                     f"{fmt(row.auc)} | {fmt(row.brier)} | {fmt(row.nll)} | "
                     f"{fmt(row.ece)} | {fmt(row.coverage)} | {fmt(row.coverage_n10)} | "
                     f"{fmt(row.within_study_auc)} |")
    lines.append("")
    with open(os.path.join(args.out, "main_table.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(main_df[["dataset", "model_label", "auc", "brier", "ece",
                   "coverage", "coverage_n10"]].to_string(index=False))
    print("[done]", args.out, flush=True)


if __name__ == "__main__":
    main()
