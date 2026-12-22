#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""§9.17 第 1 步 · 冻结 ESM-2 650M 肽级嵌入（mean-pool）。

输入  data/w4_pep/peptides_dedup.csv
输出  data/w4_pep/esm2_650m_mean.npy    [n_units, 1280] float32，行序 == csv 行序
      data/w4_pep/esm2_meta.json        模型/权重/池化/行序校验

冻结 = 不做任何微调；只取 last hidden layer 在肽残基上的平均（去 BOS/EOS）。
权重来自 fair-esm 官方发布（dl.fbaipublicfiles.com），本地缓存，下载后不再变动。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch


def sha256(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "model",
        "esm2_t33_650M", "esm2_t33_650M_UR50D.pt"))
    ap.add_argument("--csv", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--meta-out", default="")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--half", action="store_true", default=True)
    args = ap.parse_args(argv)

    import esm

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "w4_pep")
    csv_path = args.csv or os.path.join(out_dir, "peptides_dedup.csv")
    out_npy = args.out or os.path.join(out_dir, "esm2_650m_mean.npy")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if args.limit:
        df = df.head(args.limit).copy()
    seqs = df.seq.tolist()
    print(f"[data] {len(seqs)} peptides, len {min(map(len, seqs))}-{max(map(len, seqs))}")

    t0 = time.time()
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(args.model)
    model = model.eval().to(args.device)
    if args.half:
        model = model.half()
    print(f"[model] loaded in {time.time()-t0:.1f}s, layers={model.num_layers}")

    bc = alphabet.get_batch_converter()
    repr_layer = model.num_layers
    n = len(seqs)
    dim = 1280
    feats = np.zeros((n, dim), dtype=np.float32)
    feats_max = np.zeros((n, dim), dtype=np.float32)

    order = np.argsort([len(s) for s in seqs], kind="mergesort")
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for start in range(0, n, args.batch):
            idx = order[start:start + args.batch]
            batch = [("", seqs[i]) for i in idx]
            _, _, tokens = bc(batch)
            tokens = tokens.to(args.device)
            out = model(tokens, repr_layers=[repr_layer], return_contacts=False)
            rep = out["representations"][repr_layer]          # [B, L+2, D]
            for k, i in enumerate(idx):
                L = len(seqs[i])
                v = rep[k, 1:L + 1].float()
                feats[i] = v.mean(0).cpu().numpy()
                feats_max[i] = v.max(0).values.cpu().numpy()
            done += len(idx)
            if done % (args.batch * 20) == 0 or done == n:
                el = time.time() - t0
                print(f"  {done}/{n}  {done/max(el,1e-9):.0f} pep/s  eta {(n-done)/max(done/el,1e-9)/60:.1f} min", flush=True)

    np.save(out_npy, feats)
    np.save(out_npy.replace("_mean.npy", "_max.npy"), feats_max)
    meta = {
        "model": "esm2_t33_650M_UR50D",
        "checkpoint": os.path.abspath(args.model),
        "checkpoint_bytes": os.path.getsize(args.model),
        "checkpoint_sha256": sha256(args.model),
        "pooling": ["mean over residue tokens (BOS/EOS excluded), last layer",
                    "max over residue tokens (BOS/EOS excluded), last layer"],
        "repr_layer": repr_layer,
        "n_peptides": int(n),
        "dim": dim,
        "csv": os.path.abspath(csv_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path = args.meta_out or os.path.join(os.path.dirname(out_npy), "esm2_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("[done]", out_npy, feats.shape, json.dumps({k: meta[k] for k in ("repr_layer", "dim", "n_peptides")}))


if __name__ == "__main__":
    main()
