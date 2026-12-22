#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare an independent IEDB peptide-level external cohort.

This mirrors the training-data cleaning in w4_pep_prep.py (binding only, 8-30
aa, majority-vote peptide labels) but does not create CV folds.  Instead it
audits overlap with the training benchmark:
  * exact peptide match
  * Hamming near-duplicate (<=10% length, same length)
  * any reference_id seen in training
  * any antigen family seen in training

Outputs
  data/w4_pep_external/peptides_external.csv   (with overlap flags)
  data/w4_pep_external/peptides_clean.csv      (strict unseen-study subset)
  data/w4_pep_external/prep_stats.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXT = os.path.join(ROOT, "data", "w4_pep_external")
TRAIN = os.path.join(ROOT, "data", "w4_pep", "peptides_dedup.csv")
sys.path.insert(0, os.path.join(ROOT, "src"))
from w4_pep_prep import assay_class_of, clean_seq, family_of, label_of  # noqa: E402


def cross_near_dup(ext_seqs, train_seqs):
    """Flag external peptides with a same-length Hamming <=10% train neighbour."""
    by_len = defaultdict(list)
    for s in train_seqs:
        by_len[len(s)].append(s)
    indexes = {}
    for L, seqs in by_len.items():
        k = 3 if L < 12 else 4
        kmers = []
        idx = defaultdict(list)
        for j, s in enumerate(seqs):
            ks = {s[i:i + k] for i in range(len(s) - k + 1)}
            kmers.append(ks)
            for km in ks:
                idx[km].append(j)
        indexes[L] = (seqs, kmers, idx, k)
    flags = np.zeros(len(ext_seqs), dtype=bool)
    for i, s in enumerate(ext_seqs):
        L = len(s)
        if L not in indexes:
            continue
        seqs, kmers, idx, k = indexes[L]
        ks = {s[i:i + k] for i in range(len(s) - k + 1)}
        shared = Counter()
        for km in ks:
            bucket = idx.get(km, ())
            if len(bucket) > 4000:
                continue
            for j in bucket:
                shared[j] += 1
        tol = max(1, int(0.10 * L))
        for j, c in shared.items():
            if c < 0.5 * min(len(ks), len(kmers[j])):
                continue
            if sum(a != b for a, b in zip(s, seqs[j])) <= tol:
                flags[i] = True
                break
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assay-class", default="binding")
    ap.add_argument("--min-len", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(EXT, exist_ok=True)

    train = pd.read_csv(TRAIN, encoding="utf-8-sig")
    tr_seq = set(train.seq.astype(str))
    tr_refs = {r for s in train.refs.astype(str) for r in s.split("|") if r}
    tr_families = {f for s in train.families.astype(str) for f in s.split("|") if f}

    df = pd.read_csv(os.path.join(EXT, "assays_raw.csv"), encoding="utf-8-sig")
    stats = {"n_rows_raw": int(len(df))}
    df["y"] = df.qualitative_measure.map(label_of)
    df = df[df.y.notna()].copy()
    df["y"] = df.y.astype(int)
    df["seq"] = df.linear_sequence.map(clean_seq)
    df = df[df.seq.notna()].copy()
    df["L"] = df.seq.str.len()
    n0 = len(df)
    df = df[(df.L >= args.min_len) & (df.L <= args.max_len)].copy()
    stats["n_rows_len_out"] = int(n0 - len(df))

    ac = df.assay_names.map(assay_class_of)
    df["assay_class"] = [a for a, _ in ac]
    df["assay_method"] = [m for _, m in ac]
    df["assay_method"] = df.assay_method.str.lower().str.strip()
    stats["assay_class_all"] = {k: int(v) for k, v in df.assay_class.value_counts().items()}
    if args.assay_class != "all":
        df = df[df.assay_class == args.assay_class].copy()
    stats["n_rows_in_class"] = int(len(df))
    df["family"] = df.apply(family_of, axis=1)
    df["ref"] = df.reference_id.astype(str)

    # peptide-level majority vote, exactly as training prep
    g = df.groupby("seq", sort=False)
    pep = pd.DataFrame({
        "seq": g.size().index,
        "n_assays": g.size().values,
        "n_pos": g.y.sum().values.astype(int),
    })
    pep["n_neg"] = pep.n_assays - pep.n_pos
    pep["y"] = np.where(pep.n_pos > pep.n_neg, 1, np.where(pep.n_pos < pep.n_neg, 0, -1))
    stats["n_peptides_unique"] = int(len(pep))
    stats["n_peptides_tie"] = int((pep.y == -1).sum())
    pep = pep[pep.y >= 0].copy()
    pep["y"] = pep.y.astype(int)

    def mode_or_first(s):
        vc = s.value_counts()
        return vc.index[0] if len(vc) else ""

    agg = df.groupby("seq").agg(
        family=("family", mode_or_first),
        families=("family", lambda s: "|".join(sorted(set(s)))),
        refs=("ref", lambda s: "|".join(sorted(set(s)))),
        method=("assay_method", mode_or_first),
        assay_class=("assay_class", mode_or_first),
        host=("host_organism_name", mode_or_first),
        n_families=("family", "nunique"),
        n_refs=("ref", "nunique"),
    )
    pep = pep.merge(agg, left_on="seq", right_index=True, how="left")
    pep["L"] = pep.seq.str.len()

    pep["exact_train"] = pep.seq.isin(tr_seq)
    pep["near_train"] = cross_near_dup(pep.seq.tolist(), list(tr_seq))
    ref_lists = [set(str(s).split("|")) for s in pep.refs]
    fam_lists = [set(str(s).split("|")) for s in pep.families]
    pep["study_seen"] = [bool(rs & tr_refs) for rs in ref_lists]
    pep["family_seen"] = [bool(fs & tr_families) for fs in fam_lists]
    pep["overlap_any"] = pep.exact_train | pep.near_train
    pep["clean_study"] = (~pep.overlap_any) & (~pep.study_seen)
    pep["clean_study_family"] = pep.clean_study & (~pep.family_seen)

    pep.to_csv(os.path.join(EXT, "peptides_external.csv"), index=False,
               encoding="utf-8-sig")
    clean = pep[pep.clean_study].copy()
    clean.to_csv(os.path.join(EXT, "peptides_clean.csv"), index=False,
                 encoding="utf-8-sig")
    stats.update({
        "n_peptides_kept": int(len(pep)),
        "n_studies": int(pep.refs.nunique()),
        "label_pos_rate": float(pep.y.mean()),
        "overlap_exact": int(pep.exact_train.sum()),
        "overlap_near": int(pep.near_train.sum()),
        "overlap_any": int(pep.overlap_any.sum()),
        "study_seen": int(pep.study_seen.sum()),
        "family_seen": int(pep.family_seen.sum()),
        "clean_study_n": int(len(clean)),
        "clean_study_pos_rate": float(clean.y.mean()) if len(clean) else None,
        "clean_study_n_studies": int(clean.refs.nunique()),
        "clean_study_family_n": int(pep.clean_study_family.sum()),
    })
    with open(os.path.join(EXT, "prep_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print("[done]", os.path.join(EXT, "peptides_clean.csv"), flush=True)


if __name__ == "__main__":
    main()
