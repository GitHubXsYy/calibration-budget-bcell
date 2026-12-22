#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Bootstrap CIs and cluster-robust comparisons for the W4 hierarchy results."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "methods_results", "w4_hier")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w4_quant_calib_budget import count_interval  # noqa: E402


def ece_quantile(y, p, n_bins=10):
    y = np.asarray(y)
    p = np.asarray(p)
    order = np.argsort(p)
    y, p = y[order], p[order]
    bins = np.array_split(np.arange(len(y)), min(n_bins, len(y)))
    return float(sum(len(b) / len(y) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)))


def calib_slope(y, p, slope_bounds=(-5.0, 5.0), intercept_bounds=(-10.0, 10.0)):
    """Bounded logistic recalibration slope. Bounds keep bootstrap replicates finite
    under quasi-separation (unbounded MLE can diverge)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    y = np.asarray(y, dtype=np.float64)

    def obj(th):
        eta = th[0] * z + th[1]
        nll = np.mean(np.logaddexp(0, eta) - y * eta)
        pr = expit(eta)
        g0 = np.mean((pr - y) * z)
        g1 = np.mean(pr - y)
        return float(nll), np.array([g0, g1])

    r = minimize(obj, [1.0, 0.0], jac=True, method="L-BFGS-B",
                 bounds=[slope_bounds, intercept_bounds])
    return float(r.x[0])


def metric(y, p, kind):
    if kind == "auc":
        return float(roc_auc_score(y, p))
    if kind == "ap":
        return float(average_precision_score(y, p))
    if kind == "brier":
        return float(brier_score_loss(y, p))
    if kind == "nll":
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
        y = np.asarray(y, dtype=np.float64)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    if kind == "ece":
        return ece_quantile(y, p)
    if kind == "slope":
        return calib_slope(y, p)
    raise ValueError(kind)


def macro_auc(y, p, groups, min_n=5):
    vals = []
    for g in pd.unique(groups):
        m = groups == g
        if m.sum() >= min_n and len(np.unique(y[m])) == 2:
            vals.append(roc_auc_score(y[m], p[m]))
    return float(np.mean(vals)) if vals else float("nan"), len(vals)


def make_coverage_groups(d, model, tau, mode, n_draw=2000, seed=917):
    rng = np.random.default_rng(seed)
    rows = []
    for (f, s), g in d.groupby(["fold", "study"]):
        obs = int(g.y.sum())
        n = len(g)
        if mode == "fixed":
            p = np.clip(g[model].values, 1e-6, 1 - 1e-6)
            draws = rng.binomial(1, p, size=(n_draw, n)).sum(1)
        elif mode == "random":
            z0 = g.fixed_part.values
            b = g.bhat.values[0]
            v = g.bvar.values[0]
            bd = rng.normal(b, np.sqrt(max(v, 1e-9)), size=n_draw)
            pp = expit(z0[None, :] + bd[:, None])
            draws = (rng.random(pp.shape) < pp).sum(1)
        else:
            raise ValueError(mode)
        lo, hi = count_interval(draws)
        rows.append({"fold": f, "study": s, "n": n, "obs": obs, "seen": int(g.seen.iloc[0]),
                     "covered": int(lo <= obs <= hi), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def bootstrap_metrics(d, models, n_boot=2000, seed=917):
    rng = np.random.default_rng(seed)
    studies = d.study.unique()
    by_s = {s: np.where(d.study.values == s)[0] for s in studies}
    kinds = ["auc", "ap", "brier", "nll", "ece", "slope"]
    point = {m: {k: metric(d.y.values, d[m].values, k) for k in kinds} for m in models}
    reps = {m: {k: [] for k in kinds} for m in models}
    t0 = time.time()
    for b in range(n_boot):
        pick = rng.choice(studies, size=len(studies), replace=True)
        idx = np.concatenate([by_s[s] for s in pick])
        y = d.y.values[idx]
        if len(np.unique(y)) < 2:
            continue
        for m in models:
            p = d[m].values[idx]
            for k in kinds:
                reps[m][k].append(metric(y, p, k))
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b+1}/{n_boot} ({time.time()-t0:.0f}s)", flush=True)
    out = {"point": point, "n_boot": len(reps[models[0]]["auc"]), "metrics": {}}
    for m in models:
        out["metrics"][m] = {}
        for k in kinds:
            a = np.array(reps[m][k])
            out["metrics"][m][k] = {
                "mean": float(a.mean()),
                "lo": float(np.percentile(a, 2.5)),
                "hi": float(np.percentile(a, 97.5)),
            }
    return out


def bootstrap_diff(d, a, b, kind, n_boot=2000, seed=917):
    """paired study-cluster bootstrap of metric(a) - metric(b)."""
    rng = np.random.default_rng(seed)
    studies = d.study.unique()
    by_s = {s: np.where(d.study.values == s)[0] for s in studies}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(studies, size=len(studies), replace=True)
        idx = np.concatenate([by_s[s] for s in pick])
        y = d.y.values[idx]
        if len(np.unique(y)) < 2:
            continue
        try:
            vals.append(metric(y, d[a].values[idx], kind) - metric(y, d[b].values[idx], kind))
        except Exception:
            continue
    v = np.array(vals)
    return {
        "point": float(metric(d.y.values, d[a].values, kind) - metric(d.y.values, d[b].values, kind)),
        "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
        "p_two_sided": float(min((v <= 0).mean(), (v >= 0).mean()) * 2),
        "n_boot": int(len(v)),
    }


def bootstrap_coverage(cg, n_boot=2000, seed=917):
    """cg: DataFrame with study, covered, seen, n for one model."""
    rng = np.random.default_rng(seed)
    studies = cg.study.unique()
    by_s = {s: cg[cg.study == s] for s in studies}
    vals, vals10 = [], []
    for _ in range(n_boot):
        pick = rng.choice(studies, size=len(studies), replace=True)
        g = pd.concat([by_s[s] for s in pick], ignore_index=True)
        vals.append(g.covered.mean())
        big = g.n >= 10
        vals10.append(g.covered[big].mean() if big.any() else np.nan)
    vals = np.array(vals); vals10 = np.array(vals10)
    return {"mean": float(cg.covered.mean()), "lo": float(np.percentile(vals, 2.5)),
            "hi": float(np.percentile(vals, 97.5)), "n_groups": int(len(cg)),
            "mean_n10": float(cg[cg.n >= 10].covered.mean()) if (cg.n >= 10).any() else None,
            "lo_n10": float(np.nanpercentile(vals10, 2.5)), "hi_n10": float(np.nanpercentile(vals10, 97.5))}


def bootstrap_coverage_diff(cg_a, cg_b, n_boot=2000, seed=917):
    rng = np.random.default_rng(seed)
    studies = cg_a.study.unique()
    a = cg_a.set_index("study")["covered"]
    b = cg_b.set_index("study")["covered"]
    point = float(cg_a.covered.mean() - cg_b.covered.mean())
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(studies, size=len(studies), replace=True)
        vals.append(float(a.loc[pick].mean() - b.loc[pick].mean()))
    v = np.array(vals)
    return {"point": point, "lo": float(np.percentile(v, 2.5)),
            "hi": float(np.percentile(v, 97.5)),
            "p_two_sided": float(min((v <= 0).mean(), (v >= 0).mean()) * 2),
            "n_boot": int(len(v))}


def bootstrap_rank(d1, d2, col, n_boot=2000, seed=917):
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    studies = d1.study.unique()
    by_s = {s: np.where(d1.study.values == s)[0] for s in studies}
    point = float(spearmanr(d1[col].values, d2[col].values).correlation)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(studies, size=len(studies), replace=True)
        idx = np.concatenate([by_s[s] for s in pick])
        vals.append(spearmanr(d1[col].values[idx], d2[col].values[idx]).correlation)
    v = np.array(vals)
    return {"point": point, "lo": float(np.percentile(v, 2.5)),
            "hi": float(np.percentile(v, 97.5)), "n_boot": int(len(v))}


def within_study_rank(d1, d2, col, min_n=5):
    """Per-study Spearman(P1 score, P2 score), mean over studies."""
    from scipy.stats import spearmanr
    rows = []
    for s, g in d1.groupby("study"):
        if len(g) < min_n:
            continue
        a = g[col].values
        b = d2.loc[g.index, col].values
        if np.std(a) == 0 or np.std(b) == 0:
            continue
        r = spearmanr(a, b).correlation
        if not np.isnan(r):
            rows.append((s, float(r)))
    return pd.DataFrame(rows, columns=["study", "rho"])


def bootstrap_mean(df, n_boot=2000, seed=917):
    rng = np.random.default_rng(seed)
    vals = []
    studies = df.study.unique()
    for _ in range(n_boot):
        pick = rng.choice(studies, size=len(studies), replace=True)
        v = df.set_index("study").loc[pick, "rho"].values
        vals.append(float(np.mean(v)))
    v = np.array(vals)
    return {"point": float(df.rho.mean()), "lo": float(np.percentile(v, 2.5)),
            "hi": float(np.percentile(v, 97.5)), "n_boot": int(len(v)), "n_studies": int(len(df))}


def main():
    metas = {p: json.load(open(os.path.join(OUT, f"metrics_{p}.json"), encoding="utf-8"))
             for p in ("P1", "P2")}
    taus = {p: float(np.nanmedian([t["tau1"] for t in metas[p]["tau"]]))
            for p in ("P1", "P2")}
    out = {}
    cover_groups = {}
    for proto in ("P1", "P2"):
        d = pd.read_csv(os.path.join(OUT, f"oof_{proto}.csv"), encoding="utf-8-sig")
        # fixed-part and random-effect columns for coverage
        d["fixed_part"] = d["hbm_z0"]
        d["bhat"] = d["hbm_b"]
        d["bvar"] = d["hbm_v"]
        models = ["std", "hbm"]
        models_all = ["std", "meta", "esm", "additive", "hbm_fe", "hbm"]
        print(f"[{proto}] bootstrap metrics", flush=True)
        bm = bootstrap_metrics(d, models, n_boot=2000, seed=917)
        print(f"[{proto}] differences", flush=True)
        diffs = {}
        for kind in ("brier", "ece", "auc", "ap", "slope"):
            diffs[kind] = bootstrap_diff(d, "hbm", "std", kind, n_boot=2000, seed=917)
            print(f"  hbm-std {kind}: {diffs[kind]['point']:.4f} "
                  f"[{diffs[kind]['lo']:.4f},{diffs[kind]['hi']:.4f}] "
                  f"p={diffs[kind]['p_two_sided']:.3g}", flush=True)
        # coverage groups
        cg = {}
        cg["std"] = make_coverage_groups(d, "std", taus[proto], "fixed")
        cg["hbm"] = make_coverage_groups(d, "hbm", taus[proto], "random")
        cg["meta"] = make_coverage_groups(d, "meta", taus[proto], "fixed")
        cg["additive"] = make_coverage_groups(d, "additive", taus[proto], "fixed")
        # std + post-hoc random-effect variance (same tau, b_hat=0)
        std_p = np.clip(d["std"].values, 1e-6, 1 - 1e-6)
        d["std_logit"] = np.log(std_p / (1 - std_p))
        save_cols = {c: d[c].copy() for c in ("fixed_part", "bhat", "bvar")}
        d["fixed_part"] = d["std_logit"]
        d["bhat"] = 0.0
        d["bvar"] = taus[proto] ** 2
        cg["std_plus_re"] = make_coverage_groups(d, "std", taus[proto], "random")
        for c, v in save_cols.items():
            d[c] = v
        for name, g in cg.items():
            out.setdefault(proto, {}).setdefault("coverage", {})[name] = bootstrap_coverage(g)
        out[proto]["coverage_diff"] = {
            "hbm_minus_std": bootstrap_coverage_diff(cg["hbm"], cg["std"]),
            "hbm_minus_meta": bootstrap_coverage_diff(cg["hbm"], cg["meta"]),
            "hbm_minus_std_plus_re": bootstrap_coverage_diff(cg["hbm"], cg["std_plus_re"]),
        }
        out[proto]["coverage_groups"] = {k: len(v) for k, v in cg.items()}
        cover_groups[proto] = pd.concat([g.assign(model=k) for k, g in cg.items()], ignore_index=True)
        out[proto]["bootstrap_metrics"] = bm
        out[proto]["diff_hbm_std"] = diffs
        # ranking stability P1 vs P2 handled below
        # macro / within-study AUC points
        y = d.y.values
        macro = {}
        for m in models_all:
            ma, na = macro_auc(y, d[m].values, d.family.values)
            ws, nws = macro_auc(y, d[m].values, d.study.values)
            macro[m] = {"macro_family_auc": ma, "n_family": na,
                        "within_study_auc": ws, "n_study": nws}
        out[proto]["auc_by_group"] = macro
        cover_groups[proto].to_csv(os.path.join(OUT, f"coverage_groups_{proto}.csv"),
                                   index=False, encoding="utf-8-sig")

    # ranking stability between protocols (same row order)
    d1 = pd.read_csv(os.path.join(OUT, "oof_P1.csv"), encoding="utf-8-sig")
    d2 = pd.read_csv(os.path.join(OUT, "oof_P2.csv"), encoding="utf-8-sig")
    assert (d1.seq.values == d2.seq.values).all()
    rank = {}
    score_map = {"std": "std", "meta": "meta", "esm": "esm",
                 "additive": "additive", "hbm_fe": "hbm_fe",
                 "hbm": "hbm", "hbm_score": "hbm_z0"}
    for name, col in score_map.items():
        rank[name] = bootstrap_rank(d1, d2, col, n_boot=2000, seed=917)
    out["ranking_stability_P1_vs_P2"] = rank
    within = {}
    for name, col in score_map.items():
        df = within_study_rank(d1, d2, col)
        within[name] = bootstrap_mean(df, n_boot=2000, seed=917)
    out["ranking_stability_within_study_P1_vs_P2"] = within

    with open(os.path.join(OUT, "bootstrap.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done] bootstrap.json")


if __name__ == "__main__":
    main()
