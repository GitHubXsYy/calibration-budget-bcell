#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""§9.17 第 1 步 · 清洗 / 去重 / 泄漏受控分组切分。

输入  data/w4_pep/assays_raw.csv
输出  data/w4_pep/peptides_dedup.csv    肽级单元（唯一序列，多数票标签）
      data/w4_pep/splits.json           P1（抗原家族+近重复肽）与 P2（再加 study）5 折分组
      data/w4_pep/prep_stats.json       所有清洗计数（写 STEP1.md 用）

预登记（本脚本开头就固定，不许看完指标再改）
--------------------------------------------------------------------
U1 单元 = 唯一肽序列（大小写归一，只允许 20 种标准氨基酸，长度 8–30）。
U2 标签 = 该序列全部 assay 的多数票；正负相等 → 丢弃（记 conflict_tie）。
U3 抗原家族 = UNIPROT 登录号（IRI 或名称里的 UniProt: 前缀）；没有则用
   归一化 antigen name（去括号/方括号/标点）。同名不同 accession 不合并。
U4 近重复肽 = 等长且 Hamming 距离 ≤ max(1, floor(0.10*L))（k-mer 预筛）。
U5 泄漏受控切分 = 连通分量：
     - 共享任一抗原家族的肽连边
     - 近重复肽连边
     P2 额外：共享 reference_id（同一 study）连边
   分量整体进同一折。5 折，正例尽量均分。
U6 指标只用 held-out 折预测；不做任何 test 上的超参选择。
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "data", "w4_pep")

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
UNIPROT_RE = re.compile(r"UniProt[:_]([A-Z0-9]{6,10}(?:-\d+)?)", re.I)
BRACKET_RE = re.compile(r"\[[^\]]*\]")
PAREN_RE = re.compile(r"\([^)]*\)")
NONALNUM_RE = re.compile(r"[^a-z0-9]+")

POS = {"positive", "positive-high", "positive-low"}
NEG = {"negative", "negative-high", "negative-low"}


def label_of(q) -> int | None:
    s = str(q).strip().lower()
    if s.startswith("positive"):
        return 1
    if s.startswith("negative"):
        return 0
    return None


def clean_seq(s):
    if not isinstance(s, str):
        return None
    s = s.strip().upper()
    if not s or any(ch not in AA20 for ch in s):
        return None
    return s


def uniprot_of(iri, name) -> str:
    if isinstance(iri, str):
        m = UNIPROT_RE.search(iri)
        if m:
            return m.group(1).upper()
    if isinstance(name, str):
        m = UNIPROT_RE.search(name)
        if m:
            return m.group(1).upper()
    return ""


def norm_name(name) -> str:
    if not isinstance(name, str) or not name.strip():
        return ""
    s = name.lower()
    s = BRACKET_RE.sub(" ", s)
    s = PAREN_RE.sub(" ", s)
    s = NONALNUM_RE.sub(" ", s).strip()
    return s


def family_of(row) -> str:
    acc = uniprot_of(row.get("parent_source_antigen_iri"), row.get("parent_source_antigen_name"))
    if acc:
        return "uniprot:" + acc
    nn = norm_name(row.get("parent_source_antigen_name"))
    if nn:
        return "name:" + nn
    # 没有抗原信息 → 各自独立（不能把所有 unknown 连成一个巨分量）
    return "unknown:%s" % row.get("bcell_id")


def assay_class_of(names) -> tuple[str, str]:
    toks = [t.strip().lower() for t in str(names or "").split("|") if t.strip()]
    joined = " | ".join(toks)
    if any("binding" in t for t in toks):
        cls = "binding"
    elif "neutraliz" in joined:
        cls = "neutralization"
    elif ("in vivo" in joined) or ("survival" in joined):
        cls = "in_vivo"
    elif "antibody" in joined:
        cls = "binding"
    else:
        cls = "other"
    method = toks[1] if len(toks) > 1 else (toks[0] if toks else "unknown")
    return cls, method


# ----------------------------------------------------------------------------- union-find
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def kmer_set(seq, k):
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def near_dup_pairs(seqs: list[str], max_bucket: int = 4000) -> list[tuple[int, int]]:
    """等长 + Hamming ≤ 10%L 的序列对（k-mer 预筛，确定性）。"""
    pairs = []
    by_len = defaultdict(list)
    for i, s in enumerate(seqs):
        by_len[len(s)].append(i)
    for L, idxs in sorted(by_len.items()):
        if len(idxs) < 2:
            continue
        tol = max(1, int(0.10 * L))
        k = 3 if L < 12 else 4
        index = defaultdict(list)
        kmers = {}
        for i in idxs:
            ks = kmer_set(seqs[i], k)
            kmers[i] = ks
            for km in ks:
                index[km].append(i)
        seen = set()
        for i in idxs:
            ks = kmers[i]
            shared = Counter()
            for km in ks:
                bucket = index[km]
                if len(bucket) > max_bucket:
                    continue
                for j in bucket:
                    if j != i:
                        shared[j] += 1
            for j, c in shared.items():
                if j <= i:
                    continue
                key = (i, j)
                if key in seen:
                    continue
                seen.add(key)
                # 预筛：共享 k-mer 至少覆盖较短者的一半
                if c < 0.5 * min(len(ks), len(kmers[j])):
                    continue
                si, sj = seqs[i], seqs[j]
                h = sum(a != b for a, b in zip(si, sj))
                if h <= tol:
                    pairs.append(key)
    return pairs


def components(n: int, edges) -> tuple[np.ndarray, dict]:
    uf = UF(n)
    for a, b in edges:
        uf.union(a, b)
    roots = np.array([uf.find(i) for i in range(n)])
    uniq, inv = np.unique(roots, return_inverse=True)
    return inv.astype(np.int32), {"n_components": int(len(uniq))}


def assign_folds(comp: np.ndarray, y: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """分量整体入折，按正例数贪心均衡；同分量为单位。"""
    rng = np.random.default_rng(seed)
    n_comp = comp.max() + 1
    sizes = np.bincount(comp, minlength=n_comp)
    pos = np.bincount(comp, weights=y, minlength=n_comp).astype(int)
    order = np.lexsort((rng.random(n_comp), -sizes))  # 大分量优先，随机打破平局
    fold_pos = np.zeros(n_folds, dtype=int)
    fold_n = np.zeros(n_folds, dtype=int)
    comp_fold = np.zeros(n_comp, dtype=np.int8)
    for c in order:
        f = int(np.lexsort((fold_n, fold_pos))[0])  # 正例最少，其次总量最少
        comp_fold[c] = f
        fold_pos[f] += pos[c]
        fold_n[f] += sizes[c]
    return comp_fold[comp]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=917)
    ap.add_argument("--min-len", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=30)
    ap.add_argument("--assay-class", default="binding",
                    help="binding (primary) | all | neutralization | ...")
    ap.add_argument("--tag", default="", help="'' = main artifacts; 'all' = sensitivity subdir")
    args = ap.parse_args(argv)

    out_dir = OUT if not args.tag else os.path.join(OUT, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(OUT, "assays_raw.csv"), encoding="utf-8-sig")
    stats = {"n_rows_raw": int(len(df)), "assay_class_filter": args.assay_class}

    # ---- 标签
    df["y"] = df.qualitative_measure.map(label_of)
    stats["n_rows_label_na"] = int(df.y.isna().sum())
    df = df[df.y.notna()].copy()
    df["y"] = df.y.astype(int)

    # ---- 序列
    df["seq"] = df.linear_sequence.map(clean_seq)
    stats["n_rows_bad_seq_char"] = int(df.seq.isna().sum())
    df = df[df.seq.notna()].copy()
    df["L"] = df.seq.str.len()
    before = len(df)
    df = df[(df.L >= args.min_len) & (df.L <= args.max_len)].copy()
    stats["n_rows_len_out"] = int(before - len(df))
    stats["n_rows_clean"] = int(len(df))
    stats["len_hist"] = {str(k): int(v) for k, v in df.L.value_counts().sort_index().items()}

    # ---- assay class / method / family / study
    ac = df.assay_names.map(assay_class_of)
    df["assay_class"] = [a for a, _ in ac]
    df["assay_method"] = [m for _, m in ac]
    df["assay_method"] = df.assay_method.str.lower().str.strip()
    stats["assay_class_all"] = {k: int(v) for k, v in df.assay_class.value_counts().items()}
    n_before = len(df)
    if args.assay_class != "all":
        df = df[df.assay_class == args.assay_class].copy()
        stats["n_rows_class_out"] = int(n_before - len(df))
        stats["n_rows_in_class"] = int(len(df))
    df["family"] = df.apply(family_of, axis=1)
    df["ref"] = df.reference_id.astype(str)

    stats["assay_class"] = {k: int(v) for k, v in df.assay_class.value_counts().items()}
    stats["assay_method_top"] = {k: int(v) for k, v in df.assay_method.value_counts().head(15).items()}
    stats["family_kind"] = {
        "uniprot": int(df.family.str.startswith("uniprot:").sum()),
        "name": int(df.family.str.startswith("name:").sum()),
        "unknown": int((df.family == "unknown").sum()),
    }
    stats["n_families"] = int(df.family.nunique())
    stats["n_studies"] = int(df.ref.nunique())

    # ---- 肽级去重（多数票）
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
    stats["n_peptides_kept"] = int(len(pep))
    stats["label_pos_rate"] = float(pep.y.mean())
    stats["conflict_rate"] = float(((pep.n_pos > 0) & (pep.n_neg > 0)).mean())

    # 每个肽的属性 = 对应 assay 的多数票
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

    # ---- 近重复簇（在保留的肽上）
    seqs = pep.seq.tolist()
    print(f"[near-dup] clustering {len(seqs)} peptides ...", flush=True)
    pairs = near_dup_pairs(seqs)
    print(f"[near-dup] {len(pairs)} pairs", flush=True)
    stats["n_near_dup_pairs"] = int(len(pairs))

    # ---- 抗原家族边
    fam_first = {}
    fam_edges = []
    for i, fams in enumerate(pep.families.tolist()):
        for f in str(fams).split("|"):
            if not f:
                continue
            if f in fam_first:
                fam_edges.append((fam_first[f], i))
            else:
                fam_first[f] = i

    idx = {s: i for i, s in enumerate(seqs)}
    comp1, st1 = components(len(pep), fam_edges + list(pairs))
    stats["P1"] = st1

    # P2：再加 study 边
    ref_first = {}
    ref_edges = []
    for i, refs in enumerate(pep.refs.tolist()):
        for r in str(refs).split("|"):
            if not r:
                continue
            if r in ref_first:
                ref_edges.append((ref_first[r], i))
            else:
                ref_first[r] = i
    comp2, st2 = components(len(pep), fam_edges + list(pairs) + ref_edges)
    stats["P2"] = st2

    y = pep.y.values
    fold1 = assign_folds(comp1, y, args.n_folds, args.seed)
    fold2 = assign_folds(comp2, y, args.n_folds, args.seed)

    for name, comp, fold in (("P1", comp1, fold1), ("P2", comp2, fold2)):
        sizes = np.bincount(comp)
        stats[name].update({
            "comp_size_p50": float(np.percentile(sizes, 50)),
            "comp_size_p95": float(np.percentile(sizes, 95)),
            "comp_size_max": int(sizes.max()),
            "largest_comp_share": float(sizes.max() / len(pep)),
            "fold_sizes": [int(x) for x in np.bincount(fold, minlength=args.n_folds)],
            "fold_pos": [int(x) for x in np.bincount(fold, weights=y, minlength=args.n_folds)],
        })

    pep["component_P1"] = comp1
    pep["component_P2"] = comp2
    pep["fold_P1"] = fold1
    pep["fold_P2"] = fold2

    out_csv = os.path.join(out_dir, "peptides_dedup.csv")
    pep.to_csv(out_csv, index=False, encoding="utf-8-sig")

    splits = {
        "seed": args.seed,
        "n_folds": args.n_folds,
        "n_units": int(len(pep)),
        "P1": {
            "definition": "components = antigen-family edges + near-dup peptide edges",
            "n_components": int(comp1.max() + 1),
            "fold_of_unit": fold1.tolist(),
            "component_of_unit": comp1.tolist(),
        },
        "P2": {
            "definition": "P1 + reference_id edges",
            "n_components": int(comp2.max() + 1),
            "fold_of_unit": fold2.tolist(),
            "component_of_unit": comp2.tolist(),
        },
    }
    with open(os.path.join(out_dir, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(splits, f)
    with open(os.path.join(out_dir, "prep_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[done] {len(pep)} peptide units -> {out_csv}")
    print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}, indent=1))
    for k in ("assay_class", "family_kind", "P1", "P2"):
        print(k, json.dumps(stats[k], indent=1))
    print("top methods:", json.dumps(stats["assay_method_top"], indent=1))


if __name__ == "__main__":
    main()
