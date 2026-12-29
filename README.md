# Calibration budget: model-agnostic hierarchical calibration of B-cell peptide assay predictions under study shift

Repository: <https://github.com/GitHubXsYy/calibration-budget-bcell> (release `v1.0.0` for the code/data snapshot; current `paper/` and `figures/` are the CBAC version)

Code, cleaned peptide-level datasets, final result summaries and figure-generation
scripts for the study of a **calibration budget** and **model-agnostic
hierarchical calibration** under study shift.

The current `paper/` sources and `figures/` are the Computational Biology and
Chemistry (CBAC) version. The `v1.0.0` tag preserves the earlier JBI submission
snapshot; the cleaned data, analysis code and result summaries are unchanged.

The IEDB endpoint is peptide-level **binding-assay positivity**, not in vivo
immunogenicity. The Bcipep endpoint is a curated **immunogenicity** label
(immunogenic/immunodominant vs null-immunogenic) and is analysed as a different
endpoint, as a cross-database stress test.

## Repository contents

```text
.
├── README.md
├── LICENSE                       # MIT
├── CITATION.cff
├── requirements-analysis.txt
├── requirements-docs.txt
├── VERSION                       # release version (1.0.0)
├── tools/                        # analysis, calibration and evaluation scripts
├── src/                          # data preparation and ESM-2 feature extraction
├── report/                       # figure-generation and document-build scripts
├── data/                         # cleaned peptide-level tables (small; see data/README.md)
├── results/                      # final summary metrics/curves (no large intermediates)
├── figures/                      # final figures (PNG only)
├── docs/                         # result summaries and reproducibility notes
└── paper/                        # manuscript/supplement Markdown sources (no PDFs)
```

## Environment

The analyses were run with Python 3.10.20 and:

```text
numpy 2.2.6
pandas 2.3.3
scipy 1.15.3
scikit-learn 1.7.2
torch 2.5.1
matplotlib 3.10.9
fair-esm 2.0.0
```

The optional document build uses `python-docx 1.2.0` (see
`requirements-docs.txt`).

Install the analysis environment with:

```powershell
pip install -r requirements-analysis.txt
```

## Data included in this repository

Small cleaned tables are included so that the main analysis can be inspected
without downloading the full source databases:

- `data/w4_pep/`: internal IEDB-derived peptide table, splits and cleaning counts
  (22,336 peptides / 679 studies).
- `data/w4_pep_external/`: same-period external IEDB cohort (6,202 peptides /
  328 unseen studies).
- `data/w4_bcipep/`: cleaned Bcipep benchmark (815 peptides / 289 citations) and
  overlap audit.
- `data/w4_pep_temporal/`, `data/w4_pep_temporal_2018/`: temporal split tables.
- `data/w4_reference_meta.csv`: reference-year metadata used by the temporal
  split.

Not included (too large or subject to source terms):

- ESM-2 650M model weights (`model/`).
- ESM-2 mean/token embeddings (`*.npy`).
- Raw IEDB extracts and the Bcipep Zenodo archive (`data/w4_alt_db/bcipep.zip`).
- Large intermediate prediction files (`predictions.csv`, `oof_*.csv`,
  `combined_*.csv`) and the quantitative k/n resource (`data/w4_pep_quant/`).

See `data/README.md` for sources and the commands to regenerate the omitted
features.

## Reproducing the pipeline

The cleaned CSVs are included. If you want to rebuild them from raw extracts,
place the raw files under `data/w4_pep/assays_raw.csv` and
`data/w4_pep_external/assays_raw.csv` and run:

```powershell
python src\w4_pep_prep.py --assay-class binding --min-len 8 --max-len 30 --n-folds 5 --seed 917
python src\w4_pep_prep_external.py --assay-class binding --min-len 8 --max-len 30
```

Download the ESM-2 650M checkpoint and place it at
`model/esm2_t33_650M/esm2_t33_650M_UR50D.pt` (or pass `--model`). Then generate
the features:

```powershell
python src\w4_pep_esm.py --csv data\w4_pep\peptides_dedup.csv `
  --out data\w4_pep\esm2_650m_mean.npy --meta-out data\w4_pep\esm2_meta.json --batch 64
python src\w4_pep_esm_tokens.py --csv data\w4_pep\peptides_dedup.csv `
  --out data\w4_pep\esm2_650m_tokens.npy --batch 16
python src\w4_pep_esm_tokens.py --csv data\w4_pep_external\peptides_clean.csv `
  --out data\w4_pep_external\esm2_650m_tokens.npy --batch 16
python src\w4_pep_esm.py --csv data\w4_bcipep\peptides_bcipep_clean.csv `
  --out data\w4_bcipep\esm2_650m_mean.npy --meta-out data\w4_bcipep\esm2_meta.json --batch 64
```

Main models and external cohorts:

```powershell
python tools\w4_hier_model.py --protocols P1,P2 --bootstrap 2000 --seed 917
python tools\w4_hacnet_ablation_report.py
python tools\w4_hacnet_cohort_external.py --seeds 917,1234,2026 --bootstrap 1000
python tools\w4_hacnet_cohort_external_subset.py
python tools\w4_temporal_external.py --cutoff 2015 --seeds 917,1234,2026
python tools\w4_temporal_external.py --cutoff 2018 --seeds 917,1234,2026 `
  --out methods_results\w4_temporal_external_2018 --data-out data\w4_pep_temporal_2018
python tools\w4_bcipep_external.py
```

Unified study-level coverage, main table and stability checks:

```powershell
python tools\w4_recompute_coverage.py
python tools\w4_main_table.py --bootstrap 1000
python tools\w4_calib_mc_stability.py
python tools\w4_calib_coverage_validation.py --splits 50 --stability-splits 10
```

Calibration-budget analyses:

```powershell
python tools\w4_calib_budget_ci.py --splits 200 --boot 1000 --min-n 20 --coverage mc --out methods_results\w4_calib_budget_ci_mc
python tools\w4_calib_budget_baselines.py --splits 200 --boot 1000 --min-n 20 --coverage mc --out methods_results\w4_calib_budget_baselines_mc
python tools\w4_calib_budget_simulation.py --reps 100 --studies 60 --peptides 50 --taus 0.5,1.5,3.0 --tau-prior 1.5 --coverage mc --out methods_results\w4_calib_simulation_prior15_mc
```

The full command list for the temporal, Bcipep, prior-variance and simulation
analyses is in `paper/supplement.md` (Reproducibility section). Every final
`metrics.json` records `coverage_method='mc'`,
`quantile_method='inverted_cdf'`, `n_draw`, the number of splits/bootstrap
replicates, seed, model/τ settings and script hashes.

Figures (CBAC Arial/1000 dpi PNGs):

```powershell
python report\make_cbac_figure1_pipeline.py
python report\make_cbac_figure3_baselines.py
python report\make_cbac_figures_arial.py
python report\make_cbac_graphical_abstract_flow.py
```

`make_cbac_figures_arial.py` calls the per-figure scripts for Figures 2, 4, 5
and S1–S4 and writes the CBAC Arial/1000 dpi versions. Figure 1, Figure 3 and
the graphical abstract have dedicated CBAC scripts. These scripts are the local
pipeline scripts and expect the full `methods_results/` layout; the compact final
summaries are in `results/`.

## Results and figures

`results/` contains the final summary files used for the manuscript tables:

- `results/main_table/` — main P1/P2/external table.
- `results/calibration_budget/` — one folder per final run, with
  `metrics.json`, `curve.csv` and, where available, `main_table.csv`.
- `results/stability/` — 2,000 vs 20,000 draw stability check.
- `results/validation/` — legacy normal vs Monte Carlo validation.
- `results/external/`, `results/temporal/`, `results/bcipep/` — main
  external/temporal/Bcipep metrics and coverage summaries.

`figures/` contains final PNG figures only (main Figures 1–5, supplementary
Figures S1–S4 and the graphical abstract). PDFs are deliberately not included
in this repository.

## Legacy and exploratory scripts

- `tools/w4_quant_calib_budget.py`: its `main()` experiment is a legacy 10-split
  run; the interval/estimator functions are used by the final scripts.
- `tools/w4_quant_hbm.py`: exploratory quantitative k/n resource; not used for
  the final tables.
- `tools/w4_hacnet_calib_budget_external.py`: early normal-approximation
  experiment; not used for the final tables.

Historical/cloud-specific scripts from the local working copy were intentionally
omitted from this public release.

## License, data terms and citation

Code is released under the **MIT License** (see `LICENSE`). The cleaned IEDB
tables are derived from IEDB (https://www.iedb.org); the cleaned Bcipep table is
derived from the Bcipep non-redundant release (Zenodo DOI
10.5281/zenodo.20117401; MIT). Please check and respect the source terms when
reusing the data. ESM-2 model weights are not redistributed here; obtain them
from the official ESM release and follow its license.

If you use this code or data, please cite the manuscript and this repository.
A machine-readable citation is provided in `CITATION.cff`; update the repository
URL/DOI and paper DOI after publication.

## Notes

- `paper/` contains the manuscript and supplement **Markdown sources** (no
  PDFs). The corresponding-author email field in this source copy is a
  placeholder; the version of record should contain the final contact details.
- Group-level intervals are **study-level predictive intervals** for the number
  of positive peptides in a study; they are not per-peptide probability
  intervals and not conformal intervals.
- The calibration budget is the number of labelled peptides from a new study
  used to update its random intercept; all evaluation peptides are disjoint from
  the calibration peptides.
- A DeepSeek coding assistant (DeepSeek Harness) was used for code review,
  pipeline verification, reference checking and formatting; the author verified
  the reported results.
