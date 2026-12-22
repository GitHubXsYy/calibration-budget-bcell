#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""冻结 ESM-2 650M 肽级逐残基表示（attention 输入）。

输出 data/w4_pep/esm2_650m_tokens.npy
     [n_peptides, max_len, 1280] float16，行序 == peptides_dedup.csv
     padding 为 0；lengths.npy 保存每条肽的真实长度。

与 w4_pep_esm.py 完全相同的模型/层/残基口径（去 BOS/EOS，取 last layer）。
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "model",
        "esm2_t33_650M", "esm2_t33_650M_UR50D.pt"))
    ap.add_argument("--csv", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--half", action="store_true", default=True)
    args = ap.parse_args(argv)

    import esm

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "w4_pep")
    csv_path = args.csv or os.path.join(out_dir, "peptides_dedup.csv")
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if args.limit:
        df = df.head(args.limit).copy()
    seqs = df.seq.tolist()
    n = len(seqs)
    max_len = max(map(len, seqs))
    print(f"[data] {n} peptides, len {min(map(len, seqs))}-{max_len}")

    t0 = time.time()
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(args.model)
    model = model.eval().to(args.device)
    if args.half:
        model = model.half()
    print(f"[model] loaded in {time.time()-t0:.1f}s, layers={model.num_layers}", flush=True)

    bc = alphabet.get_batch_converter()
    repr_layer = model.num_layers
    dim = 1280
    tokens_out = np.zeros((n, max_len, dim), dtype=np.float16)
    lengths = np.array([len(s) for s in seqs], dtype=np.int16)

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
                tokens_out[i, :L] = rep[k, 1:L + 1].float().cpu().numpy().astype(np.float16)
            done += len(idx)
            if done % (args.batch * 20) == 0 or done == n:
                el = time.time() - t0
                print(f"  {done}/{n}  {done/max(el,1e-9):.0f} pep/s  eta {(n-done)/max(done/el,1e-9)/60:.1f} min",
                      flush=True)

    out_npy = args.out or os.path.join(out_dir, "esm2_650m_tokens.npy")
    np.save(out_npy, tokens_out)
    np.save(out_npy.replace("_tokens.npy", "_tokens_lengths.npy"), lengths)
    meta = {
        "model": "esm2_t33_650M_UR50D",
        "checkpoint": os.path.abspath(args.model),
        "repr_layer": repr_layer,
        "pooling": "per-residue last layer; BOS/EOS excluded; zero padding",
        "n_peptides": int(n),
        "max_len": int(max_len),
        "dim": int(dim),
        "csv": os.path.abspath(csv_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(os.path.dirname(out_npy), "esm2_tokens_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("[done]", out_npy, tokens_out.shape, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
