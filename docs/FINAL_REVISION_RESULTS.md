# Final revision results (2026-12-21)

Scope: the final 2026-12-21 submission-revision pass for the JBI
calibration-budget manuscript. The main model, the evidence base and the
attention branch were not changed. This note records the code/definition changes
and the key result changes; full tables are in `paper/supplement.md`.

## Code and definitions

- All study-level count intervals use the same Monte Carlo definition:
  draw the study intercept, sample Bernoulli peptide outcomes, sum to the study
  positive count, and take the 2.5th/97.5th empirical quantiles over 2,000 draws
  with `numpy.quantile(..., method='inverted_cdf')`.
- `w4_calib_budget_ci.py`, `w4_calib_budget_baselines.py`,
  `w4_calib_budget_simulation.py`, `w4_main_table.py`, `w4_hier_model.py`,
  `w4_hier_bootstrap.py` and `w4_hacnet_cohort_external.py` use the shared
  interval definition. Legacy normal-approximation paths are retained only as
  secondary comparisons.
- `w4_recompute_coverage.py` recomputes saved study-level intervals without
  retraining; `w4_calib_mc_stability.py` performs the 2,000 vs 20,000 draw check;
  `w4_run_metadata.py` records coverage/quantile method, draws, splits, bootstrap,
  seed, model/τ and script hashes.
- MLE p-values use the finite-sample `(k+1)/(B+1)` correction; no p=0.000 is
  reported. The integrated-MLE sensitivity is named “asymptotic-normal
  integrated MLE” and is explicitly not a Bayesian posterior.

## Key final numbers

### Main table (P1/P2/external)

The main-table point estimates are unchanged except for coverage values affected
by the inverted-CDF rule:

- P1 HAC-Net full coverage 0.923 (was 0.921); P1 HAC-Net no-RE coverage 0.845
  (was 0.844).
- P2 ESM-mean HBM coverage 0.923 (was 0.922); P2 HAC-Net full coverage 0.946
  (was 0.944).
- External ESM-mean HBM coverage 0.924; n≥10 0.676; external HAC-Net full
  coverage 0.905; n≥10 0.634.

### Calibration budget, same-period external n≥20 (45 studies, 5,217 peptides)

ESM-mean HBM coverage: m=0 0.728, m=5 0.868, m=10 0.909. HAC-Net full:
m=0 0.738, m=5 0.860, m=10 0.903. Strict unseen study+family subset (ESM):
m=0 0.692, m=5 0.872, m=10 0.922. All remain below the nominal 0.95.

### Temporal and Bcipep

Temporal >2015 (n≥20): m=5 coverage 0.782, m=10 0.831. Bcipep (n≥10): m=0
coverage 0.843, m=5 0.953. Temporal and Bcipep paired coverage differences are
reported with study-cluster bootstrap 95% CIs in Tables S18–S19.

### Prior-variance sensitivity (ESM-mean HBM)

m=1 coverage: 0.773 (τ=1.44), 0.901 (τ=2), 0.962 (τ=3), 0.991 (τ=5).
m=5 coverage: 0.868, 0.938, 0.959, 0.974. m=10 coverage: 0.909, 0.938, 0.964,
0.968.

### Simulation (τ_true=3.0, model prior 1.5)

No-budget coverage 0.769; hierarchical m=5 0.907 and m=10 0.950; global Platt
near 0.309. With correctly specified τ_true=1.5, no-budget coverage 0.963.

### Monte Carlo stability

2,000 vs 20,000 nested draws (45 studies, m=0/5): coverage flips 2.2%, mean
coverage differences 0.007 (m=0) and 0.009 (m=5), maximum 0.044 across 20
repeated splits. The main analysis retains 2,000 draws.

### Legacy normal vs MC validation (50 splits, ESM-mean HBM)

At m=0,1,5,10, normal vs MC coverage was 0.784 vs 0.732, 0.840 vs 0.773,
0.931 vs 0.869 and 0.955 vs 0.917; widths were 0.891 vs 0.812, 0.792 vs 0.739,
0.587 vs 0.560 and 0.478 vs 0.456. The normal approximation overstates coverage
by roughly 4–7 percentage points.

## Manuscript and supplement

- Title and endpoint: “B-cell peptide assay predictions under study shift”; IEDB
  endpoint is binding-assay positivity, Bcipep immunogenicity is a different
  endpoint.
- Abstract 300 words (296 content + 4 structured headings); body 5,996 words
  including the Statement of Significance; SoS 144 words; highlights longest 78
  characters; 5 main figures + 3 main tables; 52 references.
- Supplementary Methods S-M1–S-M6 added (endpoints, cleaning, near-duplicates,
  coverage, MLE diagnostics, reproducibility); Supplementary Figures S1–S4 are
  provided in the separate supplementary-figures file.
- Code snapshot: this repository (release v1.0.0; see `VERSION`).

## Remaining author-only items

1. Confirm whether there are co-authors; if yes, add names, order and affiliations.
2. Provide the corresponding-author email (ORCID and telephone optional).
3. Confirm the funding and acknowledgment wording.
4. If a public GitHub/Zenodo repository is desired, provide the URL/DOI; the
   current statement is honest and does not promise a future link.
