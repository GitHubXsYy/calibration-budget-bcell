#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""W4: hierarchical binomial mixed-effects model on the binary peptide benchmark.

Model (binary y_i, peptide i in study s):
    logit P(y_i=1) = f_theta(ESM_i) + g_gamma(assay_context_i) + b_s
    b_s ~ N(0, tau^2)

Outputs
    eta_i  = f_theta(ESM_i) + g_gamma(assay_context_i)      (study-invariant score)
    p_pop  = E_b[sigmoid(eta_i + b)], b~N(0,tau^2)          (population-average)
    p_hyb  = sigmoid(eta_i + b_s) if s seen in training, else p_pop

The script also runs model ablations and model-based study-level coverage.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import w4_pep_baseline as B  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w4_quant_calib_budget import count_interval  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
D = os.path.join(ROOT, "data", "w4_pep")
OUT = os.path.join(ROOT, "methods_results", "w4_hier")


def build_meta(df, ref_df=None):
    """Top-10 host/method one-hot (+other) and log peptide length.

    If ref_df is given, its category lists define the one-hot columns; this is
    used to apply a training-set metadata encoder to an external set.
    """
    ref = df if ref_df is None else ref_df
    mats = []
    for col in ("host", "method"):
        vc = ref[col].value_counts()
        keep = list(vc.index[:10])
        M = np.zeros((len(df), len(keep) + 1), dtype=np.float32)
        for j, v in enumerate(keep):
            M[:, j] = (df[col] == v).values
        M[:, -1] = (~df[col].isin(keep)).values
        mats.append(M)
    mats.append(np.log1p(df.L.values.reshape(-1, 1).astype(np.float32)))
    return np.hstack(mats)


class AddNet(nn.Module):
    def __init__(self, d, md, n_studies=0, h=256, p=0.2):
        super().__init__()
        self.f = B.MLP(d, h, p)
        self.g = nn.Linear(md, 1)
        self.b = nn.Embedding(n_studies, 1) if n_studies > 0 else None
        if self.b is not None:
            nn.init.zeros_(self.b.weight)

    def forward(self, x, m, s=None):
        z = self.f(x) + self.g(m).squeeze(-1)
        if s is not None and self.b is not None:
            z = z + self.b(s).squeeze(-1)
        return z


def _inner_split(comp, seed):
    uniq = np.unique(comp)
    rng = np.random.default_rng(seed)
    val_comp = set(rng.choice(uniq, size=max(1, int(0.1 * len(uniq))), replace=False).tolist())
    vm = np.array([c in val_comp for c in comp])
    return np.where(~vm)[0], np.where(vm)[0]


def train_additive(Xtr, Mtr, ytr, str_, comp, Xte, Mte, ste, n_studies, mode,
                   seed=0, epochs=30, batch=256, lr=1e-3, tau=2.0, patience=5):
    """mode: none (no study effect), random (Gaussian random intercept), fe (unpenalised)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    tri, vai = _inner_split(comp, seed)
    mu, sd = Xtr[tri].mean(0), Xtr[tri].std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    mmu, msd = Mtr[tri].mean(0), Mtr[tri].std(0) + 1e-6
    Mtr, Mte = (Mtr - mmu) / msd, (Mte - mmu) / msd
    model = AddNet(Xtr.shape[1], Mtr.shape[1], n_studies if mode != "none" else 0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    Mt = torch.tensor(Mtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    st = torch.tensor(str_, dtype=torch.long)
    Xva = torch.tensor(Xtr[vai], dtype=torch.float32).to(dev)
    Mva = torch.tensor(Mtr[vai], dtype=torch.float32).to(dev)
    Sva = torch.tensor(str_[vai], dtype=torch.long).to(dev)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tri))
        for s in range(0, len(perm), batch):
            idx = tri[perm[s:s + batch].numpy()]
            sb = st[idx].to(dev) if mode != "none" else None
            opt.zero_grad()
            loss = lossf(model(Xt[idx].to(dev), Mt[idx].to(dev), sb), yt[idx].to(dev))
            if mode == "random":
                loss = loss + 0.5 * (model.b.weight ** 2).sum() / (tau ** 2) / len(tri)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xva, Mva, Sva if mode != "none" else None)).cpu().numpy()
        try:
            a = roc_auc_score(ytr[vai], pv)
        except ValueError:
            a = -1.0
        if a > best + 1e-5:
            best, best_state, bad = a, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    gh_x, gh_w = np.polynomial.hermite.hermgauss(20)
    gh_b = np.sqrt(2) * tau * gh_x
    gh_w = gh_w / np.sqrt(np.pi)
    with torch.no_grad():
        Xte_t = torch.tensor(Xte, dtype=torch.float32).to(dev)
        Mte_t = torch.tensor(Mte, dtype=torch.float32).to(dev)
        Ste_t = torch.tensor(ste, dtype=torch.long).to(dev)
        z0 = model.f(Xte_t) + model.g(Mte_t).squeeze(-1)
        bte = model.b(Ste_t).squeeze(-1) if mode != "none" else torch.zeros_like(z0)
        p_study = torch.sigmoid(z0 + bte).cpu().numpy()
        z0n = z0.cpu().numpy()
        bten = bte.cpu().numpy()
        # training predictions / random-effect posterior variance
        Xt_t = torch.tensor(Xtr, dtype=torch.float32).to(dev)
        Mt_t = torch.tensor(Mtr, dtype=torch.float32).to(dev)
        St_t = torch.tensor(str_, dtype=torch.long).to(dev)
        ztr = model.f(Xt_t) + model.g(Mt_t).squeeze(-1)
        if mode != "none":
            b_all = model.b.weight.detach().cpu().numpy().ravel().astype(np.float64)
            btr = torch.tensor(b_all[str_], dtype=torch.float32).to(dev)
        else:
            b_all = np.zeros(n_studies, dtype=np.float64)
            btr = torch.zeros_like(ztr)
        ptr = torch.sigmoid(ztr + btr).cpu().numpy().astype(np.float64)
    if mode == "random":
        p_pop = np.zeros(len(z0n), dtype=np.float64)
        for zz, ww in zip(gh_b, gh_w):
            p_pop += ww * expit(z0n + zz)
    else:
        p_pop = expit(z0n)
    # Laplace posterior variance of b_s for studies present in training
    v = np.full(n_studies, tau ** 2, dtype=np.float64)
    if mode != "none":
        pq = ptr * (1 - ptr)
        for s in np.unique(str_):
            m = str_ == s
            v[s] = 1.0 / (pq[m].sum() + 1.0 / (tau ** 2))
    return {
        "p_study": p_study, "p_pop": p_pop, "z0": z0n, "b_test": bten,
        "b_all": b_all, "v_all": v, "tau": tau,
    }


def estimate_tau(res, str_, n_studies, tau):
    """One Laplace-EM update of tau from a fitted random-intercept model."""
    b = res["b_all"]
    v = res["v_all"]
    present = np.unique(str_)
    val = b[present] ** 2 + v[present]
    return float(np.sqrt(np.clip(np.mean(val), 0.25 ** 2, 5.0 ** 2)))


def ece_quantile(y, p, n_bins=10):
    order = np.argsort(p)
    y = np.asarray(y)[order]
    p = np.asarray(p)[order]
    bins = np.array_split(np.arange(len(y)), min(n_bins, len(y)))
    e = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        e += len(b) / len(y) * abs(y[b].mean() - p[b].mean())
    return float(e)


def calib_fit(y, p):
    """Return (slope, intercept) of logistic recalibration y ~ a + b logit(p)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    def nll(theta):
        eta = theta[1] + theta[0] * z
        # stable log-likelihood
        return float(np.mean(np.logaddexp(0, eta) - y * eta))
    r = minimize(nll, [1.0, 0.0], method="Nelder-Mead",
                 options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
    return float(r.x[0]), float(r.x[1])


def metrics(y, p):
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    slope, intercept = calib_fit(y, p)
    return {
        "auc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece_quantile(y, p),
        "calib_slope": slope,
        "calib_intercept": intercept,
        "mean_p": float(p.mean()),
        "n": int(len(y)),
    }


def study_interval_coverage(df, p, z0, b_hat, v, seen, fold, tau,
                            mode="fixed", n_draw=2000, seed=917):
    """Model-based 95% predictive interval for the number of positives per
    (fold, study) group. mode='fixed' uses p directly (binomial only);
    mode='random' samples b ~ N(b_hat, v) (hierarchical)."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"study": df.study.values, "y": df.y.values, "p": p,
                      "z0": z0, "b": b_hat, "v": v, "seen": seen, "fold": fold})
    covers, widths, sizes = [], [], []
    for (f, s), g in d.groupby(["fold", "study"]):
        y = g.y.values
        n = len(g)
        obs = int(y.sum())
        if mode == "fixed":
            p_g = np.clip(g.p.values, 1e-6, 1 - 1e-6)
            counts = rng.binomial(1, p_g, size=(n_draw, n)).sum(1)
        else:
            b_draw = rng.normal(g.b.values[0], np.sqrt(max(g.v.values[0], 1e-9)), size=n_draw)
            eu = g.z0.values[None, :] + b_draw[:, None]
            pp = expit(eu)
            counts = (rng.random(pp.shape) < pp).sum(1)
        lo, hi = count_interval(counts)
        covers.append((lo <= obs <= hi, bool(g.seen.values[0]), n, (hi - lo) / n))
    a = np.array([(c[0], c[1], c[2], c[3]) for c in covers])
    cov = a[:, 0].astype(bool)
    seen_m = a[:, 1].astype(bool)
    big = a[:, 2] >= 10
    def m(mask):
        return float(cov[mask].mean()) if mask.any() else float("nan")
    return {
        "coverage": m(np.ones(len(a), dtype=bool)),
        "n_groups": int(len(a)),
        "coverage_seen": m(seen_m),
        "coverage_unseen": m(~seen_m),
        "coverage_n10": m(big),
        "median_width": float(np.median(a[:, 3])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="P1,P2")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=917)
    ap.add_argument("--models", default="meta,esm,std,additive,hbm,hbm_fe")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(os.path.join(D, "peptides_dedup.csv"), encoding="utf-8-sig")
    X = np.load(os.path.join(D, "esm2_650m_mean.npy")).astype(np.float32)
    M = build_meta(df)
    XM = np.hstack([X, M])
    sp = json.load(open(os.path.join(D, "splits.json"), encoding="utf-8"))
    y = df.y.values.astype(int)
    refs = df.refs.values
    studies = sorted(set(refs))
    sid = {s: i for i, s in enumerate(studies)}
    str_all = np.array([sid[s] for s in refs])
    rows_all = df.copy()

    results = {"models": args.models.split(","), "protocols": {}, "tau_initial": 2.0,
               "coverage_method": "mc", "n_draw": 2000,
               "quantile_method": "inverted_cdf"}
    for proto in args.protocols.split(","):
        fold = np.array(sp[proto]["fold_of_unit"])
        comp = np.array(sp[proto]["component_of_unit"])
        models = args.models.split(",")
        oof = {}
        tau_records = []
        extra = {}
        t0 = time.time()
        for f in range(5):
            tr, te = fold != f, fold == f
            if "meta" in models:
                oof.setdefault("meta", np.full(len(y), np.nan))[te] = B.fit_lr(M[tr], y[tr], M[te])
            if "esm" in models:
                oof.setdefault("esm", np.full(len(y), np.nan))[te] = B.train_mlp(
                    X[tr], y[tr], comp[tr], X[te], seed=args.seed + f)[0]
            if "std" in models:
                oof.setdefault("std", np.full(len(y), np.nan))[te] = B.train_mlp(
                    XM[tr], y[tr], comp[tr], XM[te], seed=args.seed + f)[0]
            if "additive" in models:
                res = train_additive(X[tr], M[tr], y[tr], str_all[tr], comp[tr],
                                     X[te], M[te], str_all[te], len(studies), mode="none",
                                     seed=args.seed + f, tau=2.0, epochs=args.epochs)
                oof.setdefault("additive", np.full(len(y), np.nan))[te] = res["p_pop"]
            if "hbm_fe" in models:
                res = train_additive(X[tr], M[tr], y[tr], str_all[tr], comp[tr],
                                     X[te], M[te], str_all[te], len(studies), mode="fe",
                                     seed=args.seed + f, tau=2.0, epochs=args.epochs)
                seen = np.isin(str_all[te], np.unique(str_all[tr]))
                oof.setdefault("hbm_fe", np.full(len(y), np.nan))[te] = np.where(
                    seen, res["p_study"], res["p_pop"])
            if "hbm" in models:
                tau0 = 2.0
                res0 = train_additive(X[tr], M[tr], y[tr], str_all[tr], comp[tr],
                                      X[te], M[te], str_all[te], len(studies), mode="random",
                                      seed=args.seed + f, tau=tau0, epochs=args.epochs)
                tau1 = estimate_tau(res0, str_all[tr], len(studies), tau0)
                res = train_additive(X[tr], M[tr], y[tr], str_all[tr], comp[tr],
                                     X[te], M[te], str_all[te], len(studies), mode="random",
                                     seed=args.seed + f, tau=tau1, epochs=args.epochs)
                tau_records.append({"fold": f, "tau0": tau0, "tau1": tau1,
                                    "tau_final": float(res["tau"])})
                seen = np.isin(str_all[te], np.unique(str_all[tr]))
                z0 = res["z0"].copy()
                bhat = res["b_test"].copy()
                bhat[~seen] = 0.0
                v = res["v_all"][str_all[te]].copy()
                v[~seen] = tau1 ** 2
                p_hyb = np.where(seen, res["p_study"], res["p_pop"])
                oof.setdefault("hbm", np.full(len(y), np.nan))[te] = p_hyb
                for name, arr in (("hbm_z0", z0), ("hbm_b", bhat), ("hbm_v", v),
                                  ("hbm_seen", seen.astype(np.int8)),
                                  ("hbm_tau", np.full(int(te.sum()), tau1))):
                    extra.setdefault(name, np.full(len(y), np.nan))[te] = arr
            print(f"[{proto}] fold {f} done ({time.time()-t0:.0f}s)", flush=True)

        # seen mask for all protocols (for P1; P2 has all unseen)
        seen_all = np.zeros(len(y), dtype=bool)
        for k in range(5):
            trs = set(refs[fold != k])
            idx = np.where(fold == k)[0]
            seen_all[idx] = np.array([r in trs for r in refs[idx]])

        met = {}
        for name, p in oof.items():
            met[name] = metrics(y, p)
            print(f"{proto} {name:10s} AUC {met[name]['auc']:.4f} AP {met[name]['ap']:.4f} "
                  f"Brier {met[name]['brier']:.4f} ECE {met[name]['ece']:.4f} "
                  f"slope {met[name]['calib_slope']:.3f}", flush=True)

        cov = {}
        if "hbm" in oof:
            tau_use = float(np.nanmedian(extra.get("hbm_tau", np.array([2.0]))))
            z0 = extra.get("hbm_z0", np.zeros(len(y)))
            b = extra.get("hbm_b", np.zeros(len(y)))
            v = extra.get("hbm_v", np.full(len(y), tau_use ** 2))
            cov["hbm"] = study_interval_coverage(
                rows_all.assign(study=refs), oof["hbm"], z0, b, v, seen_all, fold,
                tau_use, mode="random", n_draw=2000, seed=args.seed)
            # marginal / study-invariant probability interval (no b at all)
            p_pop = np.where(seen_all, extra.get("hbm_z0", np.zeros(len(y))), np.zeros(len(y)))
            # reconstruct p_pop by running quadrature; saved below if requested
        for name in ("std", "meta", "esm", "additive", "hbm_fe"):
            if name in oof:
                cov[name] = study_interval_coverage(
                    rows_all.assign(study=refs), oof[name], np.zeros(len(y)),
                    np.zeros(len(y)), np.zeros(len(y)), seen_all, fold, 2.0,
                    mode="fixed", n_draw=2000, seed=args.seed)
        if "hbm" in oof:
            # post-hoc RE-variance sensitivity for standard MLP (same tau)
            tau_use = float(np.nanmedian(extra.get("hbm_tau", np.array([2.0]))))
            cov["std_plus_re"] = study_interval_coverage(
                rows_all.assign(study=refs), oof["std"], np.log(np.clip(oof["std"], 1e-6, 1 - 1e-6)),
                np.zeros(len(y)), np.full(len(y), tau_use ** 2), seen_all, fold,
                tau_use, mode="random", n_draw=2000, seed=args.seed)

        results["protocols"][proto] = {
            "metrics": met, "coverage": cov, "tau": tau_records,
            "fold_pos_rate": [float(y[fold == k].mean()) for k in range(5)],
            "n": int(len(y)),
        }
        dof = pd.DataFrame({"seq": df.seq, "y": y, "family": df.family,
                            "study": refs, "method": df.method, "host": df.host,
                            "fold": fold, "seen": seen_all.astype(int)})
        for name, p in oof.items():
            dof[name] = p
        for name, arr in extra.items():
            dof[name] = arr
        dof.to_csv(os.path.join(args.out, f"oof_{proto}.csv"), index=False, encoding="utf-8-sig")
        with open(os.path.join(args.out, f"metrics_{proto}.json"), "w", encoding="utf-8") as f:
            json.dump(results["protocols"][proto], f, indent=2)

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("[done]", args.out)


if __name__ == "__main__":
    main()
