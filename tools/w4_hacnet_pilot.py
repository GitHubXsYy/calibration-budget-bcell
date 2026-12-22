#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HAC-Net 初步实验：ESM-2 逐残基表示 + 多头注意力 + 层级校准。

对比：
    attn  : ESM-2 tokens -> Linear + MultiheadAttention + attention pooling -> f
    mean  : ESM-2 tokens -> Linear + mean pooling（无注意力，消融）
    两者都加 assay context 和 study random intercept；tau 做一次 Laplace-EM 更新。

评估协议：P1（seen study）/ P2（study-held-out）五折，seed 917。
输出 methods_results/w4_hacnet_pilot/：OOF、metrics、tau、coverage。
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
from scipy.special import expit

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
D = os.path.join(ROOT, "data", "w4_pep")
OUT = os.path.join(ROOT, "methods_results", "w4_hacnet_pilot")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from w4_hier_model import (  # noqa: E402
    _inner_split,
    build_meta,
    estimate_tau,
    metrics,
    study_interval_coverage,
)

torch.set_num_threads(8)


class TokenEncoder(nn.Module):
    def __init__(self, d_in=1280, d_model=256, n_heads=4, dropout=0.2,
                 max_len=30, mode="attn"):
        super().__init__()
        self.mode = mode
        self.d_model = d_model
        self.proj = nn.Linear(d_in, d_model)
        self.ln_in = nn.LayerNorm(d_model)
        self.pos = nn.Embedding(max_len, d_model)
        if mode in ("attn", "hybrid"):
            self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                             batch_first=True)
            self.ln1 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(
                nn.Linear(d_model, d_model * 2), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
            self.ln2 = nn.LayerNorm(d_model)
        if mode in ("attn", "hybrid", "pool"):
            self.attn_pool = nn.Linear(d_model, 1)

    def forward(self, x, mask):
        # x: (B, L, D), mask: (B, L) bool, True = real token
        B, L, _ = x.shape
        pos = torch.arange(L, device=x.device)[None, :]
        h = self.proj(x) + self.pos(pos)
        h = self.ln_in(h)
        if self.mode in ("attn", "hybrid", "pool"):
            if self.mode in ("attn", "hybrid"):
                h2, _ = self.mha(h, h, h, key_padding_mask=~mask,
                                 need_weights=False)
                h = self.ln2(h + h2)
                h = h + self.ff(h)
            score = self.attn_pool(h).squeeze(-1)
            score = score.masked_fill(~mask, -1e9)
            alpha = torch.softmax(score, dim=1)
            h_attn = (alpha.unsqueeze(-1) * h).sum(1)
            if self.mode == "hybrid":
                h_mean = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
                return torch.cat([h_attn, h_mean], dim=1)
            return h_attn
        h = h * mask.unsqueeze(-1)
        return h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class HACNet(nn.Module):
    def __init__(self, md, n_studies, d_in=1280, d_model=256, n_heads=4,
                 dropout=0.2, max_len=30, mode="attn",
                 use_context=True, use_study=True):
        super().__init__()
        self.enc = TokenEncoder(d_in, d_model, n_heads, dropout, max_len, mode)
        self.f = nn.Linear(d_model * (2 if mode == "hybrid" else 1), 1)
        self.use_context = use_context
        self.use_study = use_study
        self.g = nn.Linear(md, 1) if use_context else None
        self.b = nn.Embedding(n_studies, 1) if use_study else None
        if self.b is not None:
            nn.init.zeros_(self.b.weight)

    def forward(self, x, mask, m, s=None):
        h = self.enc(x, mask)
        z = self.f(h).squeeze(-1)
        if self.g is not None:
            z = z + self.g(m).squeeze(-1)
        if s is not None and self.b is not None:
            z = z + self.b(s).squeeze(-1)
        return z


def macro_group_auc(y, p, groups, min_n=5):
    """Macro AUC over groups with >=min_n rows and both classes."""
    from sklearn.metrics import roc_auc_score
    vals = []
    for g in pd.unique(groups):
        m = groups == g
        if m.sum() >= min_n and len(np.unique(y[m])) == 2:
            vals.append(roc_auc_score(y[m], p[m]))
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def token_stats(X, lengths, idx):
    """Per-dimension mean/std over real residues in the selected rows."""
    d = X.shape[2]
    s = np.zeros(d, dtype=np.float64)
    ss = np.zeros(d, dtype=np.float64)
    n = 0
    Lmax = X.shape[1]
    for start in range(0, len(idx), 1024):
        ii = idx[start:start + 1024]
        b = X[ii].astype(np.float32)
        m = (np.arange(Lmax)[None, :] < lengths[ii][:, None]).astype(np.float32)
        s += (b * m[:, :, None]).sum((0, 1))
        ss += ((b * b) * m[:, :, None]).sum((0, 1))
        n += int(m.sum())
    mu = s / max(n, 1)
    var = np.maximum(ss / max(n, 1) - mu * mu, 0.0)
    return mu.astype(np.float32), (np.sqrt(var) + 1e-6).astype(np.float32)


def train_hacnet(Xtr, Ltr, Mtr, ytr, str_tr, comp, Xte, Lte, Mte, str_te,
                 n_studies, mode="attn", tau=2.0, seed=0, epochs=30,
                 batch=128, lr=1e-3, patience=5, d_model=256, n_heads=4,
                 use_context=True, use_study=True):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    tri, vai = _inner_split(comp, seed)

    mu, sd = token_stats(Xtr, Ltr, tri)
    mu_m, sd_m = Mtr[tri].mean(0), Mtr[tri].std(0) + 1e-6
    Mtr = (Mtr - mu_m) / sd_m
    Mte = (Mte - mu_m) / sd_m

    model = HACNet(Mtr.shape[1], n_studies, d_in=Xtr.shape[2], d_model=d_model,
                   n_heads=n_heads, mode=mode, use_context=use_context,
                   use_study=use_study).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    mu_t = torch.from_numpy(mu).to(dev)
    sd_t = torch.from_numpy(sd).to(dev)
    Lmax = Xtr.shape[1]

    def predict_logits(Xa, La, Ma, Sa=None, indices=None, bs=512):
        if indices is None:
            indices = np.arange(len(Xa))
        out = []
        with torch.no_grad():
            for start in range(0, len(indices), bs):
                ii = np.asarray(indices[start:start + bs])
                xb = torch.from_numpy(Xa[ii]).to(dev).float()
                xb = (xb - mu_t) / sd_t
                lb = torch.from_numpy(La[ii].astype(np.int64)).to(dev)
                mask = torch.arange(Lmax, device=dev)[None, :] < lb[:, None]
                mb = torch.from_numpy(Ma[ii]).to(dev)
                if Sa is not None and model.use_study:
                    sb = torch.from_numpy(Sa[ii].astype(np.int64)).to(dev)
                    z = model(xb, mask, mb, sb)
                else:
                    z = model(xb, mask, mb, None)
                out.append(z.cpu().numpy())
        return np.concatenate(out)

    best, best_state, bad = -1.0, None, 0
    yva = ytr[vai]
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tri)
        for s in range(0, len(perm), batch):
            ii = perm[s:s + batch]
            xb = torch.from_numpy(Xtr[ii]).to(dev).float()
            xb = (xb - mu_t) / sd_t
            lb = torch.from_numpy(Ltr[ii].astype(np.int64)).to(dev)
            mask = torch.arange(Lmax, device=dev)[None, :] < lb[:, None]
            mb = torch.from_numpy(Mtr[ii]).to(dev)
            yb = torch.from_numpy(ytr[ii].astype(np.float32)).to(dev)
            sb = torch.from_numpy(str_tr[ii].astype(np.int64)).to(dev)
            opt.zero_grad()
            loss = lossf(model(xb, mask, mb, sb if use_study else None), yb)
            if use_study and model.b is not None:
                loss = loss + 0.5 * (model.b.weight ** 2).sum() / (tau ** 2) / len(perm)
            loss.backward()
            opt.step()
        model.eval()
        pv = expit(predict_logits(Xtr, Ltr, Mtr, str_tr, vai))
        try:
            from sklearn.metrics import roc_auc_score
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

    gh_x, gh_w = np.polynomial.hermite.hermgauss(20)
    gh_b = np.sqrt(2) * tau * gh_x
    gh_w = gh_w / np.sqrt(np.pi)
    z0 = predict_logits(Xte, Lte, Mte, None)
    if use_study and model.b is not None:
        with torch.no_grad():
            Ste_t = torch.from_numpy(str_te.astype(np.int64)).to(dev)
            bte = model.b(Ste_t).squeeze(-1).cpu().numpy()
        p_study = expit(z0 + bte)
        ztr = predict_logits(Xtr, Ltr, Mtr, None)
        b_all = model.b.weight.detach().cpu().numpy().ravel().astype(np.float64)
        btr = b_all[str_tr]
        ptr = expit(ztr + btr)
        p_pop = np.zeros(len(z0), dtype=np.float64)
        for bb, ww in zip(gh_b, gh_w):
            p_pop += ww * expit(z0 + bb)
        v = np.full(n_studies, tau ** 2, dtype=np.float64)
        pq = ptr * (1 - ptr)
        for s in np.unique(str_tr):
            m = str_tr == s
            v[s] = 1.0 / (pq[m].sum() + 1.0 / (tau ** 2))
    else:
        bte = np.zeros_like(z0, dtype=np.float64)
        p_study = expit(z0)
        b_all = np.zeros(n_studies, dtype=np.float64)
        p_pop = expit(z0)
        v = np.zeros(n_studies, dtype=np.float64)
    return {
        "p_study": p_study, "p_pop": p_pop, "z0": z0, "b_test": bte,
        "b_all": b_all, "v_all": v, "tau": tau, "best_val_auc": float(best),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="P1,P2")
    ap.add_argument("--modes", default="attn,mean")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=917)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="", help="output column/model tag; default=mode")
    ap.add_argument("--no-context", action="store_true",
                    help="ablate the assay-context fixed effect g")
    ap.add_argument("--no-study", action="store_true",
                    help="ablate the study random intercept and tau")
    ap.add_argument("--length-only-context", action="store_true",
                    help="keep only peptide length in g (zero host/method)")
    ap.add_argument("--tau-update", action="store_true", default=True)
    args = ap.parse_args()
    use_context = not args.no_context
    use_study = not args.no_study
    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(os.path.join(D, "peptides_dedup.csv"), encoding="utf-8-sig")
    X = np.load(os.path.join(D, "esm2_650m_tokens.npy"))
    L = np.load(os.path.join(D, "esm2_650m_tokens_lengths.npy"))
    assert len(df) == len(X) == len(L), (len(df), len(X), len(L))
    print(f"[data] tokens {X.shape} dtype {X.dtype}, lengths {L.min()}-{L.max()}", flush=True)
    M = build_meta(df)
    if args.length_only_context:
        # build_meta: top-10 host + other, top-10 method + other, then log1p(L)
        M[:, :-1] = 0.0
    sp = json.load(open(os.path.join(D, "splits.json"), encoding="utf-8"))
    y = df.y.values.astype(int)
    refs = df.refs.values
    studies = sorted(set(refs))
    sid = {s: i for i, s in enumerate(studies)}
    str_all = np.array([sid[s] for s in refs])

    results = {"models": args.modes.split(","), "protocols": {}, "tau_initial": 2.0,
               "ablation": {"use_context": bool(use_context),
                            "use_study_re": bool(use_study),
                            "length_only_context": bool(args.length_only_context),
                            "tag": args.tag}}
    for proto in args.protocols.split(","):
        fold = np.array(sp[proto]["fold_of_unit"])
        comp = np.array(sp[proto]["component_of_unit"])
        oof, extra = {}, {}
        t0 = time.time()
        for f in range(5):
            tr, te = fold != f, fold == f
            for mode in args.modes.split(","):
                key = args.tag if args.tag else mode
                res0 = train_hacnet(
                    X[tr], L[tr], M[tr], y[tr], str_all[tr], comp[tr],
                    X[te], L[te], M[te], str_all[te], len(studies),
                    mode=mode, tau=2.0, seed=args.seed + f, epochs=args.epochs,
                    use_context=use_context, use_study=use_study)
                if args.tau_update and use_study:
                    tau1 = estimate_tau(res0, str_all[tr], len(studies), 2.0)
                    res = train_hacnet(
                        X[tr], L[tr], M[tr], y[tr], str_all[tr], comp[tr],
                        X[te], L[te], M[te], str_all[te], len(studies),
                        mode=mode, tau=tau1, seed=args.seed + f, epochs=args.epochs,
                        use_context=use_context, use_study=use_study)
                else:
                    tau1, res = (2.0 if use_study else 0.0), res0
                seen = np.isin(str_all[te], np.unique(str_all[tr]))
                bhat = res["b_test"].copy()
                bhat[~seen] = 0.0
                vv = res["v_all"][str_all[te]].copy()
                vv[~seen] = tau1 ** 2
                p = np.where(seen, res["p_study"], res["p_pop"])
                oof.setdefault(key, np.full(len(y), np.nan))[te] = p
                for name, arr in (("z0", res["z0"]), ("b", bhat), ("v", vv),
                                  ("seen", seen.astype(np.int8)),
                                  ("tau", np.full(int(te.sum()), tau1))):
                    extra.setdefault(f"{key}_{name}", np.full(len(y), np.nan))[te] = arr
                print(f"[{proto}] fold {f} {mode:5s} val {res['best_val_auc']:.3f} "
                      f"tau1 {tau1:.3f} ({time.time()-t0:.0f}s)", flush=True)

        seen_all = np.zeros(len(y), dtype=bool)
        for k in range(5):
            trs = set(refs[fold != k])
            idx = np.where(fold == k)[0]
            seen_all[idx] = np.array([r in trs for r in refs[idx]])
        met = {}
        for key, p in oof.items():
            met[key] = metrics(y, p)
            met[key]["within_study_auc"], met[key]["n_within_study"] = macro_group_auc(
                y, p, refs, min_n=5)
            met[key]["macro_family_auc"], met[key]["n_macro_family"] = macro_group_auc(
                y, p, df.family.values, min_n=5)
            print(f"{proto} {key:5s} AUC {met[key]['auc']:.4f} AP {met[key]['ap']:.4f} "
                  f"Brier {met[key]['brier']:.4f} ECE {met[key]['ece']:.4f} "
                  f"slope {met[key]['calib_slope']:.3f} "
                  f"withinAUC {met[key]['within_study_auc']:.4f}", flush=True)
        cov = {}
        for key in oof:
            tau_use = float(np.nanmedian(extra.get(f"{key}_tau", np.array([2.0]))))
            cov[key] = study_interval_coverage(
                df.assign(study=refs), oof[key], extra[f"{key}_z0"], extra[f"{key}_b"],
                extra[f"{key}_v"], seen_all, fold, tau_use, mode="random",
                n_draw=2000, seed=args.seed)
        results["protocols"][proto] = {"metrics": met, "coverage": cov}
        dof = pd.DataFrame({"seq": df.seq, "y": y, "family": df.family,
                            "study": refs, "method": df.method, "host": df.host,
                            "fold": fold, "seen": seen_all.astype(int)})
        for key, p in oof.items():
            dof[key] = p
        for name, arr in extra.items():
            dof[name] = arr
        dof.to_csv(os.path.join(args.out, f"oof_{proto}.csv"), index=False,
                   encoding="utf-8-sig")
        with open(os.path.join(args.out, f"metrics_{proto}.json"), "w", encoding="utf-8") as f:
            json.dump(results["protocols"][proto], f, indent=2)
        print(f"[{proto}] done ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("[done]", args.out)


if __name__ == "__main__":
    main()
