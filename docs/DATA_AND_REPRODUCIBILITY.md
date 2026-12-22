# Data processing and reproducibility notes

This note summarizes the data definitions, interval construction and metadata
used by the code. The full manuscript/supplement sources are in `paper/`.

## 1. Endpoints and labels

- **IEDB**: peptide-level **binding-assay positivity**. Assay records are
  restricted to binding-class assays; a peptide label is the majority vote over
  its assay records, with exact ties discarded. This is not in vivo
  immunogenicity.
- **Bcipep**: curated **immunogenicity** label (immunogenic/immunodominant vs
  null-immunogenic). It is a different endpoint and is analysed as a
  cross-database stress test.

## 2. Sequence cleaning, labels and metadata

- Sequences are trimmed, upper-cased, required to contain only the 20 standard
  amino acids and to be 8–30 aa long.
- Internal IEDB: 60,844 raw assay records → 18 invalid-character rows and 7,478
  length-out rows removed → 53,348 clean records → 52,283 binding-class records
  → 24,280 unique peptides → 1,944 tied-label peptides discarded → 22,336
  peptides from 679 studies (22.6% positive).
- A peptide's study is the IEDB `reference_id`. Its antigen family is the
  UniProt accession from the antigen IRI/name when available, otherwise the
  normalized antigen name; peptides without antigen information receive a unique
  family identifier.
- Host and assay method are the modal values over a peptide's assay records;
  top-10 host/method categories are one-hot encoded and the rest are pooled as
  `other`.
- Bcipep records are filtered to standard amino acids and 8–30 aa; host/method
  strings are mapped to the IEDB vocabulary; unmapped values become `other`.
- Bcipep labels: No = 0, Yes/High = 1.

## 3. Near-duplicates, overlap audit and splits

- Exact peptide matches are collapsed at the peptide level.
- Near-duplicates: equal-length peptides with Hamming distance ≤
  `max(1, floor(0.10 * L))`. Candidate pairs are generated with a k-mer prefilter
  (k=3 for L<12, k=4 otherwise; at least 50% shared k-mers of the shorter
  peptide) and verified by exact Hamming distance. No MMseqs2 is used.
- P1 connected components join peptides sharing any antigen family and
  near-duplicate pairs; P2 additionally joins peptides sharing any
  `reference_id`. Components are assigned as whole units to five folds with
  balanced positive counts.
- External cohort audit against training: exact match, same-length Hamming
  near-duplicate (≤10% L), any shared `reference_id`, any shared antigen family.
  Main external cohort: 6,202 peptides / 328 studies; strict subset: 4,590 / 201.
- Bcipep audit: exact matches, equal-length Hamming distance ≤2, reference
  peptides contained in a Bcipep peptide, and Bcipep peptides contained in a
  reference peptide, against both IEDB training and the IEDB external cohort;
  1,230 unique sequences → 1,028 standard 8–30 aa sequences → 815 peptides /
  289 citations.
- Temporal cohorts use the maximum publication year across a component's
  references: ≤2015 vs >2015; 2018-cutoff sensitivity uses ≤2018 vs >2018.
- No test labels are used for threshold selection, τ estimation or model
  selection.

## 4. Study-level coverage and Monte Carlo intervals

For each study (or fold × study group in P1/P2):

1. Draw the study intercept `b_s` from its posterior (seen study) or
   `N(0, τ²)` (unseen study).
2. Sample Bernoulli peptide outcomes for all evaluation peptides.
3. Sum to the study positive count.
4. Take the 2.5th and 97.5th empirical quantiles over 2,000 draws using the
   **inverted empirical CDF** (`numpy.quantile(..., method='inverted_cdf')`).
5. Coverage is the fraction of studies whose observed positive count is inside
   the interval; width is `(upper − lower) / n`.

This is empirical marginal coverage across studies, not conditional coverage for
a fixed study effect and not per-peptide probability coverage. τ is estimated
once from the training set and held fixed; no external labels are used to
re-estimate it. The same definition is used for the main table, external,
temporal, Bcipep and calibration-budget tables. The legacy normal approximation
is retained only as a secondary comparison.

A 2,000 vs 20,000 nested-draw check (45 studies, m=0/5, plus 20 repeated splits)
is in `docs/MC_STABILITY.md`; the legacy normal vs MC validation is in
`docs/MC_VALIDATION.md`.

## 5. MLE, integrated MLE and numerical safeguards

- Main study-MLE baseline: unpenalized study intercept, plug-in point prediction
  `p = σ(η + â)`.
- Sensitivity: **asymptotic-normal integrated MLE**, which integrates the point
  prediction over the Wald sampling distribution `N(â, v̂)`,
  `E_{a~N(â,v̂)}[σ(η+a)]`. It is not a Bayesian posterior.
- Numerical safeguards: global Platt uses a `1e-6` ridge with slope bounds
  `[0,10]` and intercept bounds `[−10,10]`; study MLE uses an intercept clip of
  `±10` and a variance cap of 100.
- MLE diagnostics (separation/boundary/variance cap) are reported in the
  supplement and the final result files.

## 6. Metadata

Every final `metrics.json` records:

- `coverage_method='mc'`
- `quantile_method='inverted_cdf'`
- `n_draw` (2,000 for the main analyses)
- number of random splits and study-cluster bootstrap replicates
- random seed
- model/τ settings
- script name, script SHA-256 and git commit (where available)

## 7. Environment and commands

See the top-level `README.md` for the environment and the main command sequence.
The full command list is in `paper/supplement.md` (Reproducibility section).
The analyses use Python 3.10.20, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3,
scikit-learn 1.7.2, PyTorch 2.5.1, matplotlib 3.10.9 and fair-esm 2.0.0.

## 8. License

Code: MIT (see `LICENSE`). Cleaned IEDB-derived tables and Bcipep-derived tables
retain the terms of their respective sources; see `data/README.md`.
