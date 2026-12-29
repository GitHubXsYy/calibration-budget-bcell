#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Exploratory quantitative benchmark: study-disjoint binomial HBM (k/n).

Status: exploratory/future-work resource.  It is NOT part of the final CBAC
submission results (the submitted calibration-budget analysis uses the binary
peptide-level benchmark).  Kept for reproducibility of the quantitative
k/n resource.

Model
    k_i ~ Binomial(n_i, p_i)
    logit(p_i) = f(ESM_i) + g(assay_context_i) + b_study
    b_s ~ N(0, tau^2)

All test studies are unseen under fold_study, so test probabilities are
population-average probabilities integrated over b ~ N(0,tau^2).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import w4_pep_baseline as B  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w4_quant_calib_budget import count_interval  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DQ = os.path.join(ROOT, "data", "w4_pep_quant")
OUT = os.path.join(ROOT, "methods_results", "w4_quant_hbm")


def build_meta(df):
    mats = []
    for col in ("host", "method"):
        vc = df[col].value_counts()
        keep = list(vc.index[:10])
        M = np.zeros((len(df), len(keep) + 1), dtype=np.float32)
        for j, v in enumerate(keep):
            M[:, j] = (df[col] == v).values
        M[:, -1] = (~df[col].isin(keep)).values
        mats.append(M)
    mats.append(np.log1p(df.L.values.reshape(-1, 1).astype(np.float32)))
    return np.hstack(mats)


class Net(nn.Module):
    def __init__(self, d, md, n_studies, kind, h=256, p=0.2):
        super().__init__()
        if kind == "std":
            self.f = B.MLP(d + md, h, p)
        elif kind == "esm":
            self.f = B.MLP(d, h, p)
        else:
            self.f = B.MLP(d, h, p)
            self.g = nn.Linear(md, 1)
        self.kind = kind
        self.b = nn.Embedding(n_studies, 1) if kind == "hbm" else None
        if self.b is not None:
            nn.init.zeros_(self.b.weight)

    def forward(self, x, m, s=None):
        if self.kind == "std":
            z = self.f(torch.cat([x, m], dim=1))
        elif self.kind == "esm":
            z = self.f(x)
        else:
            z = self.f(x) + self.g(m).squeeze(-1)
            if s is not None and self.b is not None:
                z = z + self.b(s).squeeze(-1)
        return z


def pop_prob(eta, tau, nodes=20):
    gh_x, gh_w = np.polynomial.hermite.hermgauss(nodes)
    b = np.sqrt(2) * tau * gh_x
    w = gh_w / np.sqrt(np.pi)
    out = np.zeros(len(eta), dtype=np.float64)
    for bb, ww in zip(b, w):
        out += ww * expit(eta + bb)
    return out


def train_nn(Xtr, Mtr, ktr, ntr, str_tr, Xte, Mte, str_te, n_studies, kind,
             tau=2.0, seed=0, epochs=20, batch=1024, lr=1e-3, weight_decay=1e-4):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    mmu, msd = Mtr.mean(0), Mtr.std(0) + 1e-6
    Mtr = (Mtr - mmu) / msd
    Mte = (Mte - mmu) / msd
    model = Net(Xtr.shape[1], Mtr.shape[1], n_studies, kind).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    Mt = torch.tensor(Mtr, dtype=torch.float32)
    nt = torch.tensor(ntr, dtype=torch.float32)
    yt = torch.tensor((ktr / ntr).astype(np.float32), dtype=torch.float32)
    st = torch.tensor(str_tr, dtype=torch.long)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt))
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            sb = st[idx].to(dev) if kind == "hbm" else None
            opt.zero_grad()
            eta = model(Xt[idx].to(dev), Mt[idx].to(dev), sb)
            loss = (nt[idx].to(dev) * lossf(eta, yt[idx].to(dev))).mean()
            if kind == "hbm":
                loss = loss + 0.5 * (model.b.weight ** 2).sum() / (tau ** 2) / len(yt)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        Xte_t = torch.tensor(Xte, dtype=torch.float32).to(dev)
        Mte_t = torch.tensor(Mte, dtype=torch.float32).to(dev)
        Ste_t = torch.tensor(str_te, dtype=torch.long).to(dev)
        # fixed-effect logit for test rows (no study effect)
        eta_te = model(Xte_t, Mte_t, None).cpu().numpy().astype(np.float64)
        # training predictions (with study effect for hbm)
        Xtr_t = torch.tensor(Xtr, dtype=torch.float32).to(dev)
        Mtr_t = torch.tensor(Mtr, dtype=torch.float32).to(dev)
        Str_t = torch.tensor(str_tr, dtype=torch.long).to(dev)
        eta_tr = model(Xtr_t, Mtr_t, Str_t if kind == "hbm" else None).cpu().numpy().astype(np.float64)
        if kind == "hbm":
            b_all = model.b.weight.detach().cpu().numpy().ravel().astype(np.float64)
            ptr = expit(eta_tr)
        else:
            b_all = np.zeros(n_studies, dtype=np.float64)
            ptr = expit(eta_tr)
    p_pop = pop_prob(eta_te, tau) if kind == "hbm" else expit(eta_te)
    return {"eta": eta_te, "p_pop": p_pop, "b_all": b_all, "ptr": ptr, "tau": tau}


def estimate_tau(res, str_tr, ntr, tau):
    """Laplace-EM update for binomial random intercept."""
    b = res["b_all"]
    p = res["ptr"]
    present = np.unique(str_tr)
    v = np.ones(len(b), dtype=np.float64) * (tau ** 2)
    for s in present:
        m = str_tr == s
        v[s] = 1.0 / (np.sum(ntr[m] * p[m] * (1 - p[m])) + 1.0 / (tau ** 2))
    val = b[present] ** 2 + v[present]
    return float(np.sqrt(np.clip(np.mean(val), 0.25 ** 2, 5.0 ** 2)))


def calib_slope_binom(k, n, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)

    def obj(th):
        eta = th[0] * z + th[1]
        pr = expit(eta)
        # binomial NLL per subject
        nll = np.sum(k * np.logaddexp(0, -eta) + (n - k) * np.logaddexp(0, eta)) / np.sum(n)
        g0 = np.sum((n * pr - k) * z) / np.sum(n)
        g1 = np.sum(n * pr - k) / np.sum(n)
        return float(nll), np.array([g0, g1])

    r = minimize(obj, [1.0, 0.0], jac=True, method="L-BFGS-B",
                 bounds=[(-5.0, 5.0), (-10.0, 10.0)])
    return float(r.x[0]), float(r.x[1])


def metrics(df, p):
    k = df.k.values.astype(np.float64)
    n = df.n.values.astype(np.float64)
    y_any = (k > 0).astype(int)
    p = np.asarray(p, dtype=np.float64)
    slope, intercept = calib_slope_binom(k, n, p)
    # subject-level Brier: E[(y - p)^2] for a binomial row = p(1-p) + (p-k/n)^2
    brier_subj = float(np.sum(n * (p * (1 - p) + (p - k / n) ** 2)) / np.sum(n))
    brier_row = float(np.mean((p - k / n) ** 2))
    # subject-weighted ECE
    order = np.argsort(p)
    ps, ks, ns = p[order], k[order], n[order]
    bins = np.array_split(np.arange(len(ps)), 10)
    ece = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        nn = ns[b].sum()
        ece += nn / ns.sum() * abs(ks[b].sum() / nn - (ns[b] * ps[b]).sum() / nn)
    # study-aggregated equal-weight ECE
    g = pd.DataFrame({"study": df.study.values, "k": k, "n": n, "np": n * p}).groupby("study").agg(
        k=("k", "sum"), n=("n", "sum"), np=("np", "sum"))
    g["rate"] = g.k / g.n
    g["pred"] = g.np / g.n
    g = g.sort_values("pred")
    bins = np.array_split(np.arange(len(g)), 10)
    ece_study = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        ece_study += len(b) / len(g) * abs(g.rate.values[b].mean() - g.pred.values[b].mean())
    # within-study ranking (positional index)
    d = pd.DataFrame({"study": df.study.values, "k": k, "n": n, "p": p})
    rhos, wrhos, aucs = [], [], []
    for s, gg in d.groupby("study"):
        if len(gg) < 10:
            continue
        if np.std(gg.p.values) > 0 and np.std((gg.k / gg.n).values) > 0:
            r = spearmanr(gg.p.values, (gg.k / gg.n).values).correlation
            if not np.isnan(r):
                rhos.append(r)
                wrhos.append((r, len(gg)))
        if gg.k.gt(0).nunique() == 2:
            aucs.append(roc_auc_score((gg.k > 0).astype(int), gg.p.values))
    return {
        "n": int(len(df)),
        "n_studies": int(df.study.nunique()),
        "obs_rate": float(k.sum() / n.sum()),
        "mean_p": float(p.mean()),
        "auc_any": float(roc_auc_score(y_any, p)),
        "ap_any": float(average_precision_score(y_any, p)),
        "brier_subject": brier_subj,
        "brier_row": brier_row,
        "ece_subject": float(ece),
        "ece_study_equal": float(ece_study),
        "calib_slope": slope,
        "calib_intercept": intercept,
        "within_study_spearman": float(np.mean(rhos)) if rhos else float("nan"),
        "within_study_spearman_n": len(rhos),
        "within_study_any_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "within_study_any_auc_n": len(aucs),
        "pooled_spearman": float(spearmanr(p, k / n).correlation),
    }


def coverage_quant(df, eta, tau_by_fold, mode="hbm", n_draw=500, seed=917):
    """Exact Monte Carlo study-level predictive intervals for total responders.
    mode='fixed' uses b=0; mode='random' draws b~N(0,tau^2)."""
    rng = np.random.default_rng(seed)
    rows = []
    d = df.reset_index(drop=True)
    eta = np.asarray(eta)
    for s, g in d.groupby("study"):
        idx = g.index.values
        eta_s = eta[idx]
        n_s = g.n.values.astype(np.float64)
        obs = int(g.k.sum())
        fold = int(g.fold_study.iloc[0])
        tau = float(tau_by_fold[fold])
        if mode == "random":
            bdraw = rng.normal(0.0, tau, size=n_draw)
        else:
            bdraw = np.zeros(n_draw)
        counts = np.zeros(n_draw)
        for start in range(0, len(idx), 2000):
            sl = slice(start, start + 2000)
            p = expit(eta_s[sl][:, None] + bdraw[None, :])
            counts += rng.binomial(n_s[sl][:, None].astype(int), p, size=p.shape).sum(0)
        lo, hi = count_interval(counts)
        rows.append((fold, s, len(idx), n_s.sum(), obs, lo <= obs <= hi, (hi - lo) / n_s.sum()))
    a = pd.DataFrame(rows, columns=["fold", "study", "rows", "n_total", "obs", "covered", "width_rate"])
    return {
        "coverage": float(a.covered.mean()),
        "n_studies": int(len(a)),
        "coverage_n1000": float(a.covered[a.n_total >= 1000].mean()) if (a.n_total >= 1000).any() else float("nan"),
        "coverage_n100": float(a.covered[a.n_total >= 100].mean()) if (a.n_total >= 100).any() else float("nan"),
        "median_width_rate": float(a.width_rate.median()),
        "_groups": a,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    df = pd.read_csv(os.path.join(DQ, "rows.csv"), encoding="utf-8-sig")
    X = np.load(os.path.join(DQ, "esm_mean.npy"), mmap_mode="r")
    M = build_meta(df)
    sp = json.load(open(os.path.join(DQ, "splits.json"), encoding="utf-8"))
    fold = np.array(sp["study"]["fold_of_row"])
    k = df.k.values.astype(np.float32)
    n = df.n.values.astype(np.float32)
    studies = sorted(set(df.study))
    sid = {s: i for i, s in enumerate(studies)}
    str_all = np.array([sid[s] for s in df.study])
    folds = [int(x) for x in args.folds.split(",")]
    models = ["meta", "esm", "std", "additive", "hbm"]
    oof = {m: np.full(len(df), np.nan) for m in models}
    eta_oof = {m: np.full(len(df), np.nan) for m in models if m in ("esm", "std", "additive", "hbm")}
    tau_folds = {}
    for f in folds:
        tr, te = fold != f, fold == f
        print(f"[fold {f}] train {tr.sum()} test {te.sum()} ({time.time()-t0:.0f}s)", flush=True)
        Xtr = np.asarray(X[np.where(tr)[0]], dtype=np.float32)
        Xte = np.asarray(X[np.where(te)[0]], dtype=np.float32)
        Mtr, Mte = M[tr], M[te]
        ktr, ntr, kte, nte = k[tr], n[tr], k[te], n[te]
        st_tr, st_te = str_all[tr], str_all[te]
        # meta-only: weighted logistic regression (successes + failures)
        Mstd = (Mtr - Mtr.mean(0)) / (Mtr.std(0) + 1e-6)
        Me = (Mte - Mtr.mean(0)) / (Mtr.std(0) + 1e-6)
        X2 = np.vstack([Mstd, Mstd])
        y2 = np.concatenate([np.ones(len(Mtr)), np.zeros(len(Mtr))])
        w2 = np.concatenate([ktr, ntr - ktr])
        keep2 = w2 > 0
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
        clf.fit(X2[keep2], y2[keep2], sample_weight=w2[keep2])
        oof["meta"][te] = clf.predict_proba(Me)[:, 1]
        for kind in ("esm", "std", "additive"):
            res = train_nn(Xtr, Mtr, ktr, ntr, st_tr, Xte, Mte, st_te, len(studies), kind,
                           seed=917 + f, epochs=args.epochs)
            oof[kind][te] = res["p_pop"]
            eta_oof[kind][te] = res["eta"]
            print(f"  {kind} done ({time.time()-t0:.0f}s)", flush=True)
        # HBM: tau update
        tau0 = 2.0
        r0 = train_nn(Xtr, Mtr, ktr, ntr, st_tr, Xte, Mte, st_te, len(studies), "hbm",
                      tau=tau0, seed=917 + f, epochs=args.epochs)
        tau1 = estimate_tau(r0, st_tr, ntr, tau0)
        res = train_nn(Xtr, Mtr, ktr, ntr, st_tr, Xte, Mte, st_te, len(studies), "hbm",
                       tau=tau1, seed=917 + f, epochs=args.epochs)
        oof["hbm"][te] = res["p_pop"]
        eta_oof["hbm"][te] = res["eta"]
        tau_folds[f] = tau1
        print(f"  hbm done tau0={tau0:.3f} tau1={tau1:.3f} ({time.time()-t0:.0f}s)", flush=True)
        del Xtr, Xte
    # save OOF
    out = df.copy()
    for m in models:
        out["p_" + m] = oof[m]
        if m in eta_oof:
            out["eta_" + m] = eta_oof[m]
    out["tau_fold"] = out.fold_study.map(tau_folds)
    out.to_csv(os.path.join(args.out, "oof_quant_hbm.csv"), index=False, encoding="utf-8-sig")
    # metrics
    met = {}
    for m in models:
        met[m] = metrics(df, oof[m])
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"epochs": args.epochs, "tau_folds": tau_folds, "metrics": met}, f, indent=2)
    # coverage (only on folds present)
    cov = {}
    if "hbm" in models:
        tau_by_fold = {f: tau_folds.get(f, 2.0) for f in range(5)}
        groups = []
        for name, mode in (("hbm", "random"), ("std", "fixed")):
            res = coverage_quant(df, eta_oof[name], tau_by_fold, mode=mode)
            g = res.pop("_groups")
            g["model"] = name
            groups.append(g)
            cov[name] = res
        if len(folds) == 5:
            pd.concat(groups).to_csv(os.path.join(args.out, "coverage_groups.csv"),
                                     index=False, encoding="utf-8-sig")
    with open(os.path.join(args.out, "coverage.json"), "w", encoding="utf-8") as f:
        json.dump(cov, f, indent=2)
    print(json.dumps({"tau_folds": tau_folds, "metrics": {m: {kk: round(vv, 4) if isinstance(vv, float) else vv
                                                               for kk, vv in met[m].items()} for m in models},
                      "coverage": cov}, indent=2), flush=True)
    print("[done]", args.out)


if __name__ == "__main__":
    main()
