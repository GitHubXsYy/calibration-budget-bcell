#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Download candidate external peptide-level B-cell epitope benchmarks.

Source: LBCE-ESM repository (Git LFS pointers resolved through GitHub media).
These are used only as an independent external test of the HAC-Net sequence
encoder; the repository's own training/test splits are not mixed into our data.
"""
from __future__ import annotations

import os
import urllib.request

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "data", "w4_external_peptide")
BASE = "https://media.githubusercontent.com/media/wzzzzops/LBCE-ESM/main/data/datasets"

FILES = {
    "bcpreds.csv": "BCPreds/bcpreds.csv",
    "ibce_el_independent.csv": "iBCE-EL_independent/ibce_el_independent.csv",
    "blind387.csv": "Blind387/blind387.csv",
    "abcpred.csv": "ABCPred/abcpred.csv",
    "chen.csv": "Chen/chen.csv",
    "lbcepred_te_pos.txt": "LBCEPred/te_pos.txt",
    "lbcepred_te_neg.txt": "LBCEPred/te_neg.txt",
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, rel in FILES.items():
        url = BASE + "/" + rel
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            print("[get]", url, flush=True)
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            with open(path, "wb") as f:
                f.write(data)
        print(name, os.path.getsize(path), flush=True)

    for name in ("bcpreds.csv", "ibce_el_independent.csv", "blind387.csv",
                 "abcpred.csv", "chen.csv"):
        d = pd.read_csv(os.path.join(OUT, name))
        print(f"\n== {name}: {d.shape} cols={d.columns.tolist()}")
        print(d.head(2).to_string())
        if "label" in d:
            print(d.label.value_counts().to_dict())
        if "sequence" in d:
            print("len", d["sequence"].str.len().describe().to_dict())
    for name in ("lbcepred_te_pos.txt", "lbcepred_te_neg.txt"):
        with open(os.path.join(OUT, name), encoding="utf-8", errors="replace") as f:
            lines = [x.strip() for x in f if x.strip()]
        print(f"\n== {name}: {len(lines)} rows, first {lines[:3]}")


if __name__ == "__main__":
    main()
