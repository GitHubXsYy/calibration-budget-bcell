#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""§9.17 第 1 步 · 冻结 ESM 基线（LR / MLP）+ 泄漏受控 5 折评估。

预登记判据（写在这里，看完结果不许改）
--------------------------------------------------------------------
主模型 = MLP（1280→256→1，dropout 0.2），次模型 = 逻辑回归（C=1）。
主指标 = P1 切分的 **5 折 OOF pooled AUC**（binding 类）。
     AUC ≥ 0.78           → GO（继续做 attention + 上下文条件）
     0.65 ≤ AUC < 0.78    → 条件性继续（先测上下文条件是否有增量）
     AUC < 0.65           → NO-GO（停）
稳健性：P2（同 study 也不跨折）与 all-assay 敏感性只报告，不改变主判定。
若 |MLP - LR| > 0.05，视为基线不稳定，判定取两者较小值。
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "methods_results", "w4_pep")
torch.set_num_threads(8)


# ----------------------------------------------------------------------------- metrics
def pooled_metrics(y, p):
    return {
        "auc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "n": int(len(y)),
        "pos_rate": float(np.mean(y)),
    }


def macro_by(y, p, groups, min_n=5):
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        yy = y[m]
        if len(yy) < min_n or yy.min() == yy.max():
            continue
        rows.append((float(roc_auc_score(yy, p[m])), float(average_precision_score(yy, p[m]))))
    if not rows:
        return {"n_groups": 0}
    a = np.array(rows)
    return {
        "n_groups": int(len(a)),
        "auc_mean": float(a[:, 0].mean()),
        "auc_sd": float(a[:, 0].std(ddof=1)) if len(a) > 1 else 0.0,
        "ap_mean": float(a[:, 1].mean()),
    }


def bootstrap_by_component(y, p, comp, n_boot=1000, seed=917):
    rng = np.random.default_rng(seed)
    uniq = np.unique(comp)
    by_comp = {c: np.where(comp == c)[0] for c in uniq}
    aucs, aps = [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_comp[c] for c in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        aucs.append(roc_auc_score(yy, p[idx]))
        aps.append(average_precision_score(yy, p[idx]))
    f = lambda v: {"mean": float(np.mean(v)), "lo": float(np.percentile(v, 2.5)),
                   "hi": float(np.percentile(v, 97.5))}
    return {"auc": f(aucs), "ap": f(aps), "n_boot": len(aucs)}


# ----------------------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, d, h=256, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, gtr, Xte, seed=0, epochs=30, batch=256, lr=1e-3, patience=5):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    # inner grouped validation（按分量整体留出 10%）
    uniq = np.unique(gtr)
    rng = np.random.default_rng(seed)
    val_comp = set(rng.choice(uniq, size=max(1, int(0.1 * len(uniq))), replace=False).tolist())
    vm = np.array([c in val_comp for c in gtr])
    tri, vai = np.where(~vm)[0], np.where(vm)[0]

    mu = Xtr[tri].mean(0)
    sd = Xtr[tri].std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    model = MLP(Xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xtr_t = torch.tensor(Xtr[tri], dtype=torch.float32)
    ytr_t = torch.tensor(ytr[tri], dtype=torch.float32)
    Xva_t = torch.tensor(Xtr[vai], dtype=torch.float32).to(dev)
    yva = ytr[vai]
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tri))
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            xb = Xtr_t[idx].to(dev)
            yb = ytr_t[idx].to(dev)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xva_t)).cpu().numpy()
        try:
            a = roc_auc_score(yva, pv)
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
    with torch.no_grad():
        Xte_t = torch.tensor(Xte, dtype=torch.float32).to(dev)
        pt = torch.sigmoid(model(Xte_t)).cpu().numpy()
    return pt, best


def fit_lr(Xtr, ytr, Xte, seed=0):
    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", tol=1e-4)
    clf.fit((Xtr - mu) / sd, ytr)
    return clf.predict_proba((Xte - mu) / sd)[:, 1]


# ----------------------------------------------------------------------------- run
def run(df, X, splits, protocol, model_name, n_folds, seed):
    fold = np.array(splits[protocol]["fold_of_unit"])
    comp = np.array(splits[protocol]["component_of_unit"])
    y = df.y.values.astype(int)
    oof = np.full(len(df), np.nan, dtype=np.float32)
    fold_auc, fold_ap, inner = [], [], []
    t0 = time.time()
    for f in range(n_folds):
        tr = fold != f
        te = fold == f
        if model_name == "mlp":
            p, inner_auc = train_mlp(X[tr], y[tr], comp[tr], X[te], seed=seed + f)
            inner.append(float(inner_auc))
        else:
            p = fit_lr(X[tr], y[tr], X[te])
        oof[te] = p
        fold_auc.append(float(roc_auc_score(y[te], p)))
        fold_ap.append(float(average_precision_score(y[te], p)))
        print(f"  fold {f}: n={te.sum()} auc={fold_auc[-1]:.4f} ap={fold_ap[-1]:.4f} ({time.time()-t0:.0f}s)", flush=True)
    res = {
        "protocol": protocol, "model": model_name,
        "fold_auc": fold_auc, "fold_ap": fold_ap,
        "fold_auc_mean": float(np.mean(fold_auc)), "fold_auc_sd": float(np.std(fold_auc, ddof=1)),
        "pooled": pooled_metrics(y, oof),
        "bootstrap_component": bootstrap_by_component(y, oof, comp, seed=seed),
        "macro_family": macro_by(y, oof, df.family.values),
        "macro_method": macro_by(y, oof, df.method.values),
    }
    if model_name == "mlp":
        res["inner_val_auc"] = inner
    return res, oof


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data", "w4_pep"))
    ap.add_argument("--protocols", default="P1,P2")
    ap.add_argument("--models", default="mlp,lr")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=917)
    ap.add_argument("--features", default="mean", choices=["mean", "max"])
    ap.add_argument("--out", default=os.path.join(RES, "results_binding.json"))
    args = ap.parse_args(argv)

    df = pd.read_csv(os.path.join(args.dir, "peptides_dedup.csv"), encoding="utf-8-sig")
    X = np.load(os.path.join(args.dir, f"esm2_650m_{args.features}.npy")).astype(np.float32)
    splits = json.load(open(os.path.join(args.dir, "splits.json"), encoding="utf-8"))
    assert len(df) == len(X), (len(df), len(X))
    os.makedirs(RES, exist_ok=True)
    feat_suffix = "" if args.features == "mean" else "_" + args.features
    print(f"[data] {len(df)} units, {X.shape[1]}-dim, pos={df.y.mean():.3f}")

    results = {"n_units": int(len(df)), "pos_rate": float(df.y.mean()),
               "features": "esm2_t33_650M_UR50D mean-pool (frozen)",
               "assays": []}
    for protocol in args.protocols.split(","):
        for model_name in args.models.split(","):
            print(f"[run] {protocol} / {model_name}", flush=True)
            res, oof = run(df, X, splits, protocol, model_name, args.n_folds, args.seed)
            results["assays"].append(res)
            pred = df[["seq", "y", "family", "method", "component_" + protocol, "fold_" + protocol]].copy()
            pred["p"] = oof
            pred.to_csv(os.path.join(RES, f"oof_{protocol}_{model_name}{feat_suffix}.csv"),
                        index=False, encoding="utf-8-sig")
            print(f"  -> pooled auc={res['pooled']['auc']:.4f} ap={res['pooled']['ap']:.4f} "
                  f"CI auc=[{res['bootstrap_component']['auc']['lo']:.3f},{res['bootstrap_component']['auc']['hi']:.3f}]",
                  flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("[done]", args.out)


if __name__ == "__main__":
    main()
