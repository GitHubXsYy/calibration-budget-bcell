#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fetch IEDB reference metadata (date, PubMed ID, journal) for current studies.

The training and external peptide tables store ``refs`` (IEDB reference IDs) but not
publication dates.  The IEDB ``reference_search`` endpoint exposes ``reference_date``
and ``pubmed_id``; this script joins them so that a temporal (time-cohort) external
validation can be defined later.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
API = "https://query-api.iedb.org/reference_search"
FIELDS = "reference_id,reference_date,pubmed_id,journal_name,reference_title"


def fetch_batch(ids, tries=5, timeout=180):
    q = "in.(" + ",".join(str(i) for i in ids) + ")"
    url = API + "?" + urllib.parse.urlencode({
        "select": FIELDS, "reference_id": q, "limit": len(ids) + 10})
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json",
                                                       "User-Agent": "w4refmeta/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return json.loads(f.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(min(2 ** k, 30))
    raise RuntimeError(f"reference batch failed: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "w4_reference_meta.csv"))
    ap.add_argument("--batch", type=int, default=100)
    args = ap.parse_args()
    train = pd.read_csv(os.path.join(ROOT, "data", "w4_pep", "peptides_dedup.csv"),
                        encoding="utf-8-sig", usecols=["refs"])
    ext = pd.read_csv(os.path.join(ROOT, "data", "w4_pep_external", "peptides_clean.csv"),
                      encoding="utf-8-sig", usecols=["refs"])
    def expand(series):
        out = set()
        for v in series.astype(str):
            for x in v.split("|"):
                if x.strip():
                    out.add(x.strip())
        return out

    train_ids = expand(train.refs)
    ext_ids = expand(ext.refs)
    all_ids = sorted(set(train_ids) | set(ext_ids), key=lambda x: int(x))
    print(f"train refs={len(train_ids)} external refs={len(ext_ids)} union={len(all_ids)}",
          flush=True)
    rows = []
    for start in range(0, len(all_ids), args.batch):
        ids = all_ids[start:start + args.batch]
        got = fetch_batch(ids)
        rows.extend(got)
        print(f"  {min(start + args.batch, len(all_ids))}/{len(all_ids)}", flush=True)
    meta = pd.DataFrame(rows).drop_duplicates(subset=["reference_id"])
    meta["reference_id"] = meta["reference_id"].astype(str)
    meta["dataset"] = meta["reference_id"].map(
        lambda x: "train+external" if (x in train_ids and x in ext_ids)
        else ("train" if x in train_ids else "external"))
    meta.to_csv(args.out, index=False, encoding="utf-8-sig")
    print("saved", args.out, len(meta), flush=True)
    print(meta["dataset"].value_counts().to_string(), flush=True)
    meta["year"] = pd.to_numeric(meta["reference_date"].astype(str).str[:4],
                                 errors="coerce")
    print(meta.groupby("dataset")["year"].describe().to_string(), flush=True)
    print("year counts (train):")
    print(meta[meta.dataset.isin(["train", "train+external"])]["year"]
          .value_counts().sort_index().to_string(), flush=True)


if __name__ == "__main__":
    main()
