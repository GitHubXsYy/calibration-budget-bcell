#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a clean external benchmark from Bcipep (second B-cell epitope database).

Bcipep (Saha et al. 2005) is an independent, manually curated database of
experimentally determined linear B-cell epitopes.  Its records include an
immunogenicity category (High/Yes/No), the model organism, the experimental
method, a source protein and a publication/citation label.  We use the
non-redundant release shipped in the Zenodo archive.

Positive = immunogenic or immunodominant (Yes/High); negative = null-immunogenic
(No).  Study = citation.  The dataset is filtered to standard amino acids and
8-30 aa (the main benchmark's length range).  Exact, near (Hamming <=2 at equal
length), substring and containing-training peptides are removed against both the
IEDB training set and the existing IEDB external cohort.  Host/method strings are
mapped into the IEDB context vocabulary used by the main model.

Outputs under data/w4_bcipep/:
  peptides_bcipep.csv      all valid records with labels/metadata
  peptides_bcipep_clean.csv  records after overlap audit
  audit.json               counts and filters
"""
from __future__ import annotations

import io
import json
import os
import re
import tarfile
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "data", "w4_alt_db", "bcipep.zip")
TRAIN = os.path.join(ROOT, "data", "w4_pep", "peptides_dedup.csv")
EXT = os.path.join(ROOT, "data", "w4_pep_external", "peptides_clean.csv")
OUT = os.path.join(ROOT, "data", "w4_bcipep")


def read_bcipep_text(path):
    """Read the non-redundant Bcipep record file, directly from the Zenodo zip."""
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            inner = z.read("bcipep/redundant_bcipep.tar.gz")
        with tarfile.open(fileobj=io.BytesIO(inner), mode="r:gz") as t:
            f = t.extractfile("redundant_bcipep")
            return f.read().decode("utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace").read()


def parse_bcipep(path):
    text = read_bcipep_text(path)
    recs = []
    for block in re.split(r"\\\s*", text):
        d = {}
        for line in block.splitlines():
            if not line.strip():
                continue
            m = re.match(r"^(\w+)\s{2,}(.*)$", line)
            if m:
                d[m.group(1)] = m.group(2).strip()
        if d:
            recs.append(d)
    return pd.DataFrame(recs)


def map_host(s):
    s = str(s).lower()
    if "human" in s:
        return "Homo sapiens (human)"
    if "balb" in s and "c" in s:
        return "Mus musculus BALB/c"
    if "c57" in s:
        return "Mus musculus C57BL/6"
    if "new zealand" in s:
        return "Oryctolagus cuniculus New Zealand White"
    if "rabbit" in s:
        return "Oryctolagus cuniculus (rabbit)"
    if "rhesus" in s or "macaque" in s:
        return "Macaca mulatta (rhesus macaque)"
    if "mouse" in s or "mice" in s:
        return "Mus musculus (mouse)"
    if "horse" in s:
        return "Equus caballus (domestic horse)"
    if "pig" in s or "swine" in s:
        return "Sus scrofa (pig)"
    if "bovine" in s or "cattle" in s or "calf" in s or "calves" in s:
        return "Bos taurus (bovine)"
    return "other"


def map_method(s):
    s = str(s).lower()
    if "elisa" in s or re.search(r"\beia\b", s):
        return "elisa"
    if "western" in s:
        return "western blot"
    if "microarray" in s:
        return "microarray"
    if "phage" in s:
        return "phage display"
    if "radio" in s or re.search(r"\bria\b", s):
        return "radio immuno assay (ria)"
    if "immuno staining" in s or "immunostaining" in s:
        return "immuno staining"
    if "inhibition" in s:
        return "inhibition by antigen"
    if "quench" in s:
        return "quenching"
    if "high throughput" in s or "multiplex" in s:
        return "high throughput multiplexed assay"
    return "other"


def overlap_audit(d, tr, ext):
    ref = pd.concat([tr[["seq"]], ext[["seq"]]], ignore_index=True)
    refset = set(ref.seq.astype(str))
    trset = set(tr.seq.astype(str))
    extset = set(ext.seq.astype(str))
    lengths = sorted(d.seq.str.len().unique())
    ref_by_len = {L: np.array([list(s) for s in set(ref.seq[ref.seq.str.len() == L])])
                  for L in lengths}
    sub_by_len = {}
    for L in lengths:
        ss = set()
        for s in refset:
            if len(s) >= L:
                ss.update(s[j:j + L] for j in range(len(s) - L + 1))
        sub_by_len[L] = ss
    exact = d.seq.isin(refset).values
    near = np.zeros(len(d), dtype=bool)
    inside = np.zeros(len(d), dtype=bool)
    for i, (s, L) in enumerate(zip(d.seq, d.seq.str.len())):
        A = ref_by_len.get(L, np.zeros((0, L)))
        if len(A):
            b = np.array(list(s))
            if (b[None, :] != A).sum(1).min() <= 2:
                near[i] = True
        inside[i] = s in sub_by_len.get(L, set())
    contains = np.zeros(len(d), dtype=bool)
    for i, s in enumerate(d.seq):
        for t in refset:
            if len(t) < len(s) and t in s:
                contains[i] = True
                break
    return exact, near, inside, contains, d.seq.isin(trset).values, d.seq.isin(extset).values


def main():
    os.makedirs(OUT, exist_ok=True)
    d = parse_bcipep(SRC)
    d = d.rename(columns={"Sequence": "seq", "Immunogenicity": "immunogenicity",
                          "Model_studied": "host_raw", "Method": "method_raw",
                          "Citation": "study", "Source": "source",
                          "Pathogen": "pathogen", "Antibody": "antibody",
                          "Neutralization": "neutralization",
                          "DbReference": "db_reference"})
    d["label"] = d.immunogenicity.map({"No": 0, "Yes": 1, "High": 1})
    d = d[d.seq.astype(str).str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+")]
    d = d[(d.seq.str.len() >= 8) & (d.seq.str.len() <= 30)].reset_index(drop=True)
    d["host"] = d.host_raw.map(map_host)
    d["method"] = d.method_raw.map(map_method)
    d["L"] = d.seq.str.len()
    d["study"] = d.study.astype(str)

    tr = pd.read_csv(TRAIN, encoding="utf-8-sig")
    ext = pd.read_csv(EXT, encoding="utf-8-sig")
    exact, near, inside, contains, in_tr, in_ext = overlap_audit(d, tr, ext)
    d["overlap_exact"] = exact
    d["overlap_hamming_le2"] = near
    d["in_ref_peptide"] = inside
    d["contains_ref_peptide"] = contains
    d["in_train"] = in_tr
    d["in_iedb_external"] = in_ext
    d["overlap_any"] = exact | near | inside | contains
    clean = d[~d.overlap_any].reset_index(drop=True)

    cols = ["seq", "label", "immunogenicity", "study", "host_raw", "host",
            "method_raw", "method", "source", "pathogen", "antibody",
            "neutralization", "db_reference", "L"]
    d[cols + ["overlap_exact", "overlap_hamming_le2", "in_ref_peptide",
              "contains_ref_peptide", "in_train", "in_iedb_external",
              "overlap_any"]].to_csv(
        os.path.join(OUT, "peptides_bcipep.csv"), index=False,
        encoding="utf-8-sig")
    clean[cols].to_csv(os.path.join(OUT, "peptides_bcipep_clean.csv"),
                       index=False, encoding="utf-8-sig")

    def grp_stats(x):
        g = x.groupby("study").agg(n=("seq", "size"), pos=("label", "sum"))
        both = (g.pos > 0) & (g.pos < g.n)
        return {
            "n_studies": int(len(g)),
            "n_studies_both_labels": int(both.sum()),
            "n_studies_n10_both": int(((g.n >= 10) & both).sum()),
            "n_studies_n20_both": int(((g.n >= 20) & both).sum()),
            "n_studies_n10": int((g.n >= 10).sum()),
            "n_studies_n20": int((g.n >= 20).sum()),
        }

    audit = {
        "source": "Bcipep non-redundant release (Zenodo 10.5281/zenodo.20117401)",
        "n_parsed": int(len(d)),
        "label_counts": d.label.value_counts().to_dict(),
        "n_clean": int(len(clean)),
        "clean_label_counts": clean.label.value_counts().to_dict(),
        "removed": {
            "exact": int(exact.sum()),
            "hamming_le2": int(near.sum()),
            "in_ref_peptide": int(inside.sum()),
            "contains_ref_peptide": int(contains.sum()),
            "overlap_any": int((exact | near | inside | contains).sum()),
            "in_train": int(in_tr.sum()),
            "in_iedb_external": int(in_ext.sum()),
        },
        "groups_valid": grp_stats(d),
        "groups_clean": grp_stats(clean),
        "length_clean": {
            "min": int(clean.L.min()), "max": int(clean.L.max()),
            "median": float(clean.L.median()),
        },
    }
    with open(os.path.join(OUT, "audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
