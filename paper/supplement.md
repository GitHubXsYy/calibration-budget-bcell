# Appendix A. Supplementary data

**Calibration budget: model-agnostic hierarchical calibration of B-cell peptide assay predictions under study shift**

**Author:** Siyu Xiong

**Corresponding author:** Siyu Xiong, Guangxi University, Nanning 530004, China; email: [to be completed]

**Contents:** Supplementary Methods S-M1–S-M7; Supplementary Tables S1–S20 (including S4a–S4g); Supplementary Figs. S1–S4; reproduction commands.

<!-- pagebreak -->

This supplement accompanies the main manuscript. It reports full confidence intervals, additional metrics, sensitivity analyses, ablations, simulation details and reproduction commands. The primary calibration-budget evidence remains the IEDB same-period and temporal cohorts; the Bcipep calibration-budget analysis is exploratory.

Coverage throughout is **study-level predictive-interval coverage**: the proportion of studies whose observed positive count falls inside the study-level 95% predictive interval. It is empirical marginal coverage across studies, not conditional coverage for a fixed study effect and not per-peptide probability-interval coverage. The main table and all calibration-budget tables use the same Monte Carlo definition (b drawn from the study posterior or prior; 2000 simulated counts; 2.5th/97.5th empirical quantiles using the inverted empirical CDF; width = (upper−lower)/n). In the 50-split same-period validation, legacy normal vs MC coverage for ESM-mean HBM at m=0,1,5,10 were 0.784 vs 0.732, 0.840 vs 0.773, 0.931 vs 0.869 and 0.955 vs 0.917; widths were 0.891 vs 0.812, 0.792 vs 0.739, 0.587 vs 0.560 and 0.478 vs 0.456. HAC-Net full showed the same direction. Implementation self-checks matched the legacy formula and the main-table MC function; at 1000/2000/5000 draws and two seeds, coverage varied by at most 0.014 across settings. The main analysis retains 2000 draws; a 2000 vs 20 000 stability check is reported in Supplementary Methods. CIs are study-cluster bootstrap intervals (B=1000, seed 917), resampling studies; peptides are not treated as independent. The full validation is in `docs/MC_VALIDATION.md` in the public repository.

## Supplementary Methods

### S-M1. Endpoints and labels

The IEDB benchmark endpoint is peptide-level binding-assay positivity. Assay records were restricted to binding-class assays, and a peptide label is the majority vote over its assay records, with ties discarded. This endpoint is not in vivo immunogenicity. Bcipep uses a curated immunogenicity label (immunogenic/immunodominant vs null-immunogenic); it is a different endpoint and is analyzed as a cross-database stress test, not as the same ground truth.

### S-M2. Sequence cleaning, label aggregation and metadata

Sequences were trimmed, upper-cased and required to contain only the 20 standard amino acids and to be 8–30 aa long. Of 60 844 raw IEDB assay records, 18 had invalid characters and 7478 were outside the length range; 53 348 clean records remained, of which 52 283 were binding-class assays. Collapsing to unique peptide sequences gave 24 280 peptides; 1944 had tied positive/negative labels and were discarded, leaving 22 336 peptides from 679 studies (22.6% positive). A peptide's study is the IEDB reference_id. Its antigen family is the UniProt accession extracted from the antigen IRI/name when available, otherwise the normalized antigen name; peptides without antigen information receive a unique family identifier. Host and assay method were the modal values over a peptide's assay records; the top-10 host and method categories were one-hot encoded and all remaining categories were pooled as "other". The assay-method field was lower-cased and trimmed. Bcipep records were filtered to standard amino acids and 8–30 aa, and host/method strings were mapped to the IEDB vocabulary; unmapped values were coded as "other". Bcipep labels were No = 0 and Yes/High = 1; they are immunogenicity labels, not IEDB binding-assay positivity.

### S-M3. Near-duplicates, overlap audit and data splits

Exact peptide matches were collapsed at the peptide level. Near-duplicates were pairs of equal-length peptides with Hamming distance ≤ max(1, floor(0.10 L)). Candidate pairs were generated with a k-mer prefilter (k=3 for L<12, k=4 otherwise; at least 50% of the shorter peptide's k-mers shared) and verified by exact Hamming distance. No MMseqs2 was used for this peptide-level benchmark. P1 connected components join peptides sharing any antigen family and near-duplicate pairs; P2 additionally joins peptides sharing any reference_id. Components were assigned as whole units to five folds with balanced positive counts, so no near-duplicate, family or (in P2) study component crosses folds. The external cohort was cleaned identically and audited against the training set for (i) exact peptide match, (ii) same-length Hamming near-duplicate (≤10% L), (iii) any shared reference_id, and (iv) any shared antigen family. The main external cohort removes exact/near duplicates and seen studies (6202 peptides / 328 studies); the strict subset additionally removes all seen families (4590 / 201). For Bcipep, the audit removed exact matches, equal-length Hamming distance ≤2, reference peptides contained in a Bcipep peptide, and Bcipep peptides contained in a reference peptide, against both IEDB training and the IEDB external cohort; 1230 unique sequences yielded 1028 standard 8–30 aa sequences and, after the audit, 815 peptides from 289 citations (13 citations with n≥10; 12 with both labels). Bcipep study is the citation. Temporal cohorts use the maximum publication year across a component's references: training ≤2015 (12 139 peptides / 602 studies) versus evaluation >2015 (4240 / 137); the 2018-cutoff sensitivity uses 14 708 / 649 and 2811 / 121. No test labels were used for threshold selection, τ estimation or model selection.

### S-M4. Coverage, calibration budget and Monte Carlo stability

For each study (or fold × study group in P1/P2), we simulated the study positive count by drawing b_{s} ~ N(b̂_{s}, v_{s}) for a seen study or b_{s} ~ N(0, τ²) for an unseen study, sampling Bernoulli outcomes for all evaluation peptides, summing to the count, and taking the 2.5th/97.5th empirical quantiles over 2000 draws with the inverted empirical CDF. Coverage is the fraction of studies whose observed count lies inside the interval; width is (upper−lower)/n. It is marginal empirical coverage across studies, not conditional on a fixed b_{s} and not per-peptide coverage. τ is estimated once from the training set and held fixed; no external labels were used to re-estimate it. The same definition is used for the main table, external evaluation, temporal and Bcipep cohorts, and all calibration-budget tables. Legacy normal-approximation intervals are retained only as a secondary comparison and are not mixed into the primary analysis.

Monte Carlo stability: for the same-period n≥20 cohort, we reproduced the first 50/50 split, fitted m=0 and m=5, and compared 2000 and 20 000 nested draws (the 2000-draw interval uses the first 2000 draws of the same stream) for all 45 studies. At m=0, lower/upper endpoints changed in 20.0%/24.4% of studies, coverage decisions flipped in 2.2%, the maximum endpoint change was 7 counts and the maximum width difference was 0.100; at m=5, the corresponding rates were 17.8%/24.4%, 2.2%, 3 counts and 0.067. Across 20 repeated splits, mean coverage differed by 0.007 (m=0) and 0.009 (m=5), with maximum absolute difference 0.044 in either case. The main analysis therefore retains 2000 draws. Full results are in `docs/MC_STABILITY.md` in the public repository.

### S-M5. MLE diagnostics, numerical safeguards and bootstrap p-values

The main study-MLE baseline is plug-in, p = σ(η + â). The asymptotic-normal integrated MLE sensitivity integrates the point prediction over the Wald sampling distribution N(â, v̂), E_{a~N(â,v̂)}[σ(η+a)]; it is not a Bayesian posterior. Numerical safeguards were a 1e-6 ridge with slope bounds [0,10] and intercept bounds [−10,10] for the global Platt fit, and an intercept clip of ±10 with a variance cap of 100 for the study MLE. At m=1 all same-period study-MLE fits reached the intercept bound, the variance cap or all-same calibration labels; the corresponding rates were 76.8%, 53.3% and 42.2% at m=2, 5 and 10 (Table S4f; the three events coincide in this cohort). At m=5 the intercept-at-bound rate was 56.4% in the temporal cohort and 49.3% in Bcipep. These diagnostics explain the small-budget instability of unpenalized MLE and its very wide intervals. Paired uncertainty is reported as study-cluster bootstrap 95% CIs; where p-values are shown, they use the finite-sample (k+1)/(B+1) correction and are not interpreted as exact zeros.

### S-M6. Reproducibility and code snapshot

The final analysis code is released at https://github.com/GitHubXsYy/calibration-budget-bcell (release v1.1.0), and the result metadata record `coverage_method='mc'`, `quantile_method='inverted_cdf'`, `n_draw=2000`, the number of splits and bootstrap replicates, the seed, the model/τ settings and script hashes. The main final commands are listed at the end of this supplement. The repository includes cleaned data, splits, summary result tables, figures and code; large ESM-2 embeddings and intermediate prediction files can be regenerated with the provided scripts. IEDB and Bcipep are publicly available from their repositories.

### S-M7. Proofs of Propositions 1–3

Write F_{s}(X) = σ(η(X) + b_{s}) under the observation model (1), with b_{s} ~ N(0, τ^{2}).

**Proposition 1 (unseen-study identifiability).** Let D_{train} be the training data and U the set of unlabeled features from the new study s_{new}. By the independence assumption in Section 2.1, p(X | b_{s}) = p(X); in particular, the distribution of X in model (1) does not depend on b_{new}. The likelihood of (D_{train}, U) factorizes as p(D_{train}) ∏_{i∈U} p(X_{i}). The posterior of b_{new} therefore equals its prior, N(0, τ^{2}), and the posterior-predictive probability of a new label is ∫ σ(η(X)+b) N(0, τ^{2}) db = p_{pop}(X). For a predictor f that uses only X, the squared-error risk under s_{new} is

$$ R_{new}(f) = E[(f(X) − F_{new}(X))^{2}] + E[F_{new}(X)(1 − F_{new}(X))]. $$

The second term is irreducible. The Bayes rule is F_{new}(X); among predictors that use only X, the best is p_{pop}(X), and its excess risk over the study-specific Bayes rule is E[(F_{new}(X) − p_{pop}(X))^{2}]. Because σ is strictly monotone and b_{new} ≠ 0, F_{new} and p_{pop} differ on a set of positive probability for a non-degenerate score distribution, so this excess risk is strictly positive. ∎

**Proposition 2 (shrinkage and label efficiency).** Differentiating the log posterior in (3) with respect to b_{s} gives the score equation

$$ ∑_{j∈C}(y_{j} − σ(η_{j}+b_{s})) − b_{s}/τ^{2} = 0. $$

The negative Hessian is J_{s}(m) + τ^{−2}, where J_{s}(m) = ∑_{j∈C} p_{j}(1−p_{j}), which is the Laplace posterior precision. As m → 0, J_{s}(m) → 0 and b̂_{s} → 0; as m → ∞, J_{s}(m) grows and b̂_{s} tends to the unpenalized study MLE. The Gaussian prior contributes a fixed precision of τ^{−2}. With average per-label Fisher information J_{s}(m)/m, this corresponds approximately to m_{prior} ≈ τ^{−2}m/J_{s}(m) equivalent calibration labels. ∎

**Proposition 3 (global calibration).** The best predictor that uses only study-invariant information is the ideal population-level calibration function p_{pop}(X) = E_{s}[F_{s}(X) | X]. For a study with b_{s} ≠ 0, replacing F_{s}(X) by p_{pop}(X) increases the squared-error risk by E[(F_{s}(X) − p_{pop}(X))^{2}] > 0 by the decomposition in the proof of Proposition 1. No function of study-invariant information can remove this study-specific term. The fitted global Platt scaling baseline is a parametric approximation to such a function, not p_{pop} itself; it can remove a population-level intercept or slope error but cannot remove the study-specific term. ∎

## Supplementary Tables

### Table S1. Datasets and protocols

| Dataset | Peptides | Studies | Positive rate | Role |
|---|---:|---:|---:|---|
| Internal binary (P1/P2) | 22 336 | 679 | 22.6% | P1: family+near-duplicate 5-fold; P2: study-held-out 5-fold |
| External IEDB sample | 6202 | 328 | 52.3% | Unseen studies; exact and near-duplicate peptide overlap removed. The strict subset additionally excludes antigen families observed during training. |
| External strict | 4590 | 201 | 45.3% | Also removes all training antigen families |
| Temporal training | 12 139 | 602 | 20.0% | Historical training, reference year ≤2015 |
| Temporal external | 4240 | 137 | 56.1% | Later-period IEDB sample, reference year >2015 |
| Temporal external strict | 3096 | 88 | 47.8% | Later-period; also removes training antigen families |
| Temporal sensitivity training | 14 708 | 649 | 27.5% | Reference year ≤2018 |
| Temporal sensitivity external | 2811 | 121 | 70.5% | Reference year >2018 |
| Bcipep (independent second database) | 815 | 289 citations | 78.5% | Curated B-cell epitope database; immunogenicity labels; budget exploratory |
| Quantitative resource | 147 441 peptide-study rows (143 507 peptides) | 1821 | k/n | Exploratory/future-work resource; not part of the submitted calibration-budget results |
| Classic peptide benchmarks | BCPreds 1313; Blind387 341; Chen 1625 | — | — | Sequence generalization stress test; no study/assay context |

### Table S2. Main table with 95% CIs

Point estimates and study-cluster bootstrap 95% CIs (B=1000, seed 917); primary metrics Brier/NLL/ECE/coverage. P1/P2 internal: 22 336 peptides; external: 6202 peptides / 328 studies.

#### P1

| Model | AUC | Brier | NLL | ECE | Coverage | n≥10 coverage |
|---|---:|---:|---:|---:|---:|---:|
| ESM-mean HBM | 0.850 [0.611, 0.908] | 0.130 [0.072, 0.285] | 0.432 [0.250, 0.918] | 0.051 [0.018, 0.197] | 0.905 [0.879, 0.930] | 0.550 [0.450, 0.670] |
| HAC-Net full | 0.892 [0.677, 0.942] | 0.110 [0.061, 0.244] | 0.355 [0.209, 0.735] | 0.041 [0.022, 0.144] | 0.923 [0.899, 0.948] | 0.617 [0.507, 0.743] |
| HAC-Net no-context | 0.856 [0.627, 0.910] | 0.124 [0.073, 0.262] | 0.383 [0.245, 0.754] | 0.040 [0.022, 0.162] | 0.899 [0.873, 0.925] | 0.592 [0.480, 0.713] |
| HAC-Net no-RE | 0.854 [0.630, 0.918] | 0.126 [0.071, 0.276] | 0.419 [0.246, 0.873] | 0.057 [0.027, 0.195] | 0.845 [0.816, 0.874] | 0.317 [0.229, 0.416] |

#### P2

| Model | AUC | Brier | NLL | ECE | Coverage | n≥10 coverage |
|---|---:|---:|---:|---:|---:|---:|
| ESM-mean HBM | 0.751 [0.478, 0.909] | 0.188 [0.096, 0.314] | 0.639 [0.361, 1.121] | 0.163 [0.055, 0.309] | 0.923 [0.903, 0.943] | 0.686 [0.590, 0.768] |
| HAC-Net full | 0.775 [0.530, 0.912] | 0.175 [0.092, 0.295] | 0.585 [0.348, 1.029] | 0.156 [0.048, 0.294] | 0.946 [0.928, 0.962] | 0.743 [0.660, 0.823] |
| HAC-Net no-context | 0.438 [0.346, 0.556] | 0.277 [0.250, 0.340] | 0.777 [0.709, 0.941] | 0.288 [0.209, 0.365] | 0.919 [0.898, 0.937] | 0.705 [0.616, 0.784] |
| HAC-Net no-RE | 0.777 [0.537, 0.910] | 0.181 [0.097, 0.313] | 0.632 [0.375, 1.162] | 0.162 [0.062, 0.299] | 0.811 [0.781, 0.840] | 0.305 [0.219, 0.388] |

#### External

| Model | AUC | Brier | NLL | ECE | Coverage | n≥10 coverage |
|---|---:|---:|---:|---:|---:|---:|
| ESM-mean HBM | 0.674 [0.542, 0.762] | 0.237 [0.189, 0.294] | 0.675 [0.565, 0.810] | 0.087 [0.041, 0.245] | 0.924 [0.890, 0.951] | 0.676 [0.567, 0.776] |
| HAC-Net full | 0.662 [0.532, 0.748] | 0.239 [0.200, 0.289] | 0.679 [0.589, 0.800] | 0.080 [0.041, 0.223] | 0.905 [0.872, 0.936] | 0.634 [0.523, 0.740] |
| HAC-Net no-context | 0.707 [0.576, 0.803] | 0.221 [0.180, 0.277] | 0.637 [0.539, 0.771] | 0.062 [0.042, 0.201] | 0.881 [0.845, 0.912] | 0.620 [0.506, 0.722] |
| HAC-Net no-RE | 0.662 [0.531, 0.751] | 0.249 [0.195, 0.317] | 0.718 [0.586, 0.897] | 0.114 [0.053, 0.262] | 0.802 [0.756, 0.845] | 0.338 [0.222, 0.453] |

### Table S3. Calibration budget (external, n≥20, 45 studies, 5217 peptides)

200 splits; calibration sets nested; model prior τ=1.44/1.45. Values are split mean [study-bootstrap 95% CI]. Coverage is study-level predictive-interval coverage (Monte Carlo, 2000 draws); width is (upper−lower)/n.

#### ESM-mean HBM

| m | Brier | NLL | ECE | macro \|bias\| | coverage | width |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.238 [0.174, 0.310] | 0.681 [0.531, 0.854] | 0.080 [0.048, 0.248] | 0.303 [0.246, 0.364] | 0.728 [0.600, 0.844] | 0.813 [0.784, 0.841] |
| 1 | 0.193 [0.141, 0.251] | 0.572 [0.448, 0.712] | 0.051 [0.031, 0.184] | 0.249 [0.202, 0.296] | 0.773 [0.644, 0.889] | 0.739 [0.708, 0.770] |
| 2 | 0.167 [0.122, 0.225] | 0.509 [0.402, 0.652] | 0.050 [0.032, 0.150] | 0.214 [0.176, 0.256] | 0.802 [0.689, 0.911] | 0.679 [0.648, 0.713] |
| 5 | 0.135 [0.093, 0.196] | 0.427 [0.322, 0.580] | 0.044 [0.024, 0.105] | 0.159 [0.131, 0.191] | 0.868 [0.778, 0.956] | 0.560 [0.528, 0.592] |
| 10 | 0.118 [0.076, 0.181] | 0.378 [0.270, 0.541] | 0.033 [0.022, 0.077] | 0.122 [0.098, 0.145] | 0.909 [0.822, 0.978] | 0.457 [0.426, 0.492] |

#### HAC-Net full

| m | Brier | NLL | ECE | macro \|bias\| | coverage | width |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.246 [0.191, 0.315] | 0.703 [0.576, 0.869] | 0.090 [0.053, 0.248] | 0.311 [0.255, 0.373] | 0.738 [0.600, 0.867] | 0.802 [0.760, 0.841] |
| 1 | 0.201 [0.151, 0.262] | 0.592 [0.474, 0.739] | 0.045 [0.033, 0.184] | 0.255 [0.209, 0.306] | 0.768 [0.644, 0.889] | 0.732 [0.692, 0.771] |
| 2 | 0.174 [0.129, 0.234] | 0.527 [0.417, 0.674] | 0.038 [0.029, 0.155] | 0.218 [0.177, 0.262] | 0.794 [0.667, 0.911] | 0.673 [0.634, 0.710] |
| 5 | 0.141 [0.097, 0.205] | 0.442 [0.330, 0.601] | 0.038 [0.024, 0.108] | 0.161 [0.130, 0.191] | 0.860 [0.756, 0.956] | 0.556 [0.517, 0.592] |
| 10 | 0.123 [0.080, 0.187] | 0.392 [0.278, 0.556] | 0.030 [0.022, 0.086] | 0.123 [0.099, 0.146] | 0.903 [0.800, 0.978] | 0.455 [0.422, 0.491] |

### Table S4a. Calibration-budget baselines: Brier (ESM-mean HBM)

Hierarchical = Gaussian prior; MLE = unpenalized plug-in study intercept; Global = one global Platt calibrator on all calibration peptides. Values are split mean [study-bootstrap 95% CI]. Integrated-MLE sensitivity is in Table S4e.

| m | Hierarchical | Study MLE | Global Platt |
|---:|---:|---:|---:|
| 0 | 0.238 [0.174,0.310] | 0.238 [0.174,0.310] | 0.238 [0.174,0.310] |
| 1 | 0.193 [0.141,0.251] | 0.198 [0.098,0.378] | 0.240 [0.173,0.292] |
| 2 | 0.167 [0.122,0.225] | 0.148 [0.080,0.259] | 0.238 [0.173,0.282] |
| 5 | 0.135 [0.093,0.196] | 0.117 [0.067,0.199] | 0.237 [0.173,0.279] |
| 10 | 0.118 [0.076,0.181] | 0.108 [0.063,0.182] | 0.236 [0.173,0.278] |

### Table S4b. Calibration-budget baselines: NLL (ESM-mean HBM)

MLE = unpenalized plug-in study intercept; integrated-MLE sensitivity is in Table S4e.

| m | Hierarchical | Study MLE | Global Platt |
|---:|---:|---:|---:|
| 0 | 0.681 [0.531,0.854] | 0.681 [0.531,0.854] | 0.681 [0.531,0.854] |
| 1 | 0.572 [0.448,0.712] | 1.918 [0.962,3.640] | 0.674 [0.530,0.793] |
| 2 | 0.509 [0.402,0.652] | 1.080 [0.552,2.024] | 0.670 [0.531,0.766] |
| 5 | 0.427 [0.322,0.580] | 0.537 [0.320,0.921] | 0.666 [0.531,0.753] |
| 10 | 0.378 [0.270,0.541] | 0.401 [0.259,0.648] | 0.665 [0.528,0.749] |

### Table S4c. Calibration-budget baselines: study-level predictive-interval coverage (ESM-mean HBM)

| m | Hierarchical | Study MLE | Global Platt |
|---:|---:|---:|---:|
| 0 | 0.728 [0.600,0.844] | 0.728 [0.600,0.844] | 0.728 [0.600,0.844] |
| 1 | 0.772 [0.644,0.889] | 1.000 [1.000,1.000] | 0.307 [0.177,0.511] |
| 2 | 0.803 [0.689,0.911] | 0.990 [0.956,1.000] | 0.303 [0.178,0.489] |
| 5 | 0.867 [0.778,0.956] | 0.977 [0.933,1.000] | 0.300 [0.178,0.489] |
| 10 | 0.910 [0.822,0.978] | 0.971 [0.911,1.000] | 0.301 [0.178,0.489] |

The hierarchical column is from the baselines run; Table S3 uses the dedicated calibration-budget CI run. Both use the same Monte Carlo definition; independent RNG streams can differ by ≤0.001.

<!-- pagebreak -->

### Table S4d. Paired differences (hierarchical − plug-in MLE), ESM-mean HBM

Coverage differences use the Monte Carlo definition.

| m | ΔBrier | ΔNLL | ΔECE | Δcoverage |
|---:|---:|---:|---:|---:|
| 1 | −0.005 [−0.137,+0.079] | −1.346 [−2.991,−0.464] | −0.131 [−0.246,+0.049] | −0.228 [−0.356,−0.111] |
| 2 | +0.019 [−0.048,+0.068] | −0.571 [−1.401,−0.100] | −0.078 [−0.162,+0.054] | −0.187 [−0.289,−0.089] |
| 5 | +0.018 [−0.008,+0.039] | −0.110 [−0.411,+0.039] | −0.035 [−0.087,+0.053] | −0.110 [−0.222,−0.022] |
| 10 | +0.010 [−0.002,+0.020] | −0.022 [−0.142,+0.040] | −0.025 [−0.061,+0.039] | −0.061 [−0.156,0.000] |

### Table S4e. Asymptotic-normal integrated MLE sensitivity (external n≥20; ESM-mean HBM)

The main MLE results in Tables S4a–S4d use the plug-in study intercept. This sensitivity table replaces the MLE point prediction by the asymptotic-normal integrated MLE, E_{a~N(â,v̂)}[σ(η+a)], which integrates over the Wald approximation to the sampling distribution of the estimated study intercept. It is not a Bayesian posterior. Coverage and width are identical to study MLE because the intervals are unchanged; the point predictions differ.

| m | MLE Brier | MLE-int Brier | MLE NLL | MLE-int NLL | MLE ECE | MLE-int ECE | coverage | width |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.238 [0.174, 0.310] | 0.238 [0.174, 0.310] | 0.681 [0.531, 0.854] | 0.681 [0.531, 0.854] | 0.080 [0.048, 0.248] | 0.080 [0.048, 0.248] | 0.728 [0.600, 0.844] | 0.813 [0.784, 0.841] |
| 1 | 0.198 [0.098, 0.378] | 0.153 [0.094, 0.252] | 1.918 [0.962, 3.640] | 0.479 [0.341, 0.718] | 0.182 [0.087, 0.350] | 0.057 [0.036, 0.180] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 2 | 0.148 [0.080, 0.259] | 0.136 [0.089, 0.210] | 1.080 [0.552, 2.024] | 0.439 [0.328, 0.615] | 0.128 [0.060, 0.236] | 0.076 [0.045, 0.135] | 0.990 [0.956, 1.000] | 0.971 [0.951, 0.987] |
| 5 | 0.117 [0.067, 0.199] | 0.127 [0.087, 0.192] | 0.537 [0.320, 0.921] | 0.421 [0.323, 0.576] | 0.078 [0.040, 0.142] | 0.086 [0.050, 0.129] | 0.977 [0.933, 1.000] | 0.852 [0.797, 0.897] |
| 10 | 0.108 [0.063, 0.182] | 0.122 [0.082, 0.183] | 0.401 [0.259, 0.648] | 0.408 [0.309, 0.567] | 0.059 [0.028, 0.112] | 0.083 [0.047, 0.121] | 0.971 [0.911, 1.000] | 0.731 [0.661, 0.801] |

### Table S4f. MLE numerical diagnostics (external n≥20; ESM-mean HBM)

"Intercept at bound" means the fitted study intercept reached ±10; "variance capped" means its asymptotic variance reached the cap (100); "all-same labels" means all calibration peptides in the study had the same label. In this cohort the three rates coincide because all-same calibration labels produce a boundary intercept and a capped variance.

| m | study-splits | intercept at bound | variance capped | all-same labels |
|---:|---:|---:|---:|---:|
| 1 | 9000 | 100.0% | 100.0% | 100.0% |
| 2 | 9000 | 76.8% | 76.8% | 76.8% |
| 5 | 9000 | 53.3% | 53.3% | 53.3% |
| 10 | 9000 | 42.2% | 42.2% | 42.2% |

<!-- pagebreak -->

### Table S4g. Interval widths for calibration-budget baselines (external n≥20; ESM-mean HBM)

Width is (upper−lower)/n, split mean [study-bootstrap 95% CI]. Integrated MLE uses the same intervals as study MLE.

| m | Hierarchical | Study MLE | MLE integrated | Global Platt |
|---:|---:|---:|---:|---:|
| 0 | 0.813 [0.784, 0.841] | 0.813 [0.784, 0.841] | 0.813 [0.784, 0.841] | 0.813 [0.784, 0.841] |
| 1 | 0.739 [0.708, 0.770] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.368 [0.309, 0.415] |
| 2 | 0.679 [0.647, 0.712] | 0.971 [0.951, 0.987] | 0.971 [0.951, 0.987] | 0.371 [0.318, 0.416] |
| 5 | 0.560 [0.528, 0.592] | 0.852 [0.797, 0.897] | 0.852 [0.797, 0.897] | 0.373 [0.323, 0.417] |
| 10 | 0.457 [0.425, 0.490] | 0.731 [0.661, 0.801] | 0.731 [0.661, 0.801] | 0.374 [0.324, 0.415] |

### Table S5. Ablations (P1/P2 point estimates)

| Model | P1 AUC | P1 Brier | P1 NLL | P1 coverage | P2 AUC | P2 Brier | P2 NLL | P2 coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ESM-mean HBM | 0.850 | 0.130 | 0.432 | 0.905 | 0.751 | 0.188 | 0.639 | 0.923 |
| Standard MLP | 0.858 | 0.138 | 0.529 | 0.824 | 0.372 | 0.510 | 5.068 | 0.807 |
| ESM-only MLP | 0.722 | 0.163 | 0.557 | — | 0.394 | 0.310 | 0.898 | — |
| ESM+ctx, no RE | 0.820 | 0.143 | 0.521 | 0.793 | 0.746 | 0.204 | 0.764 | 0.785 |
| ESM+ctx, study FE | 0.833 | 0.136 | 0.473 | — | 0.752 | 0.196 | 0.689 | — |
| Meta-only LR | 0.842 | 0.119 | 0.369 | 0.871 | 0.570 | 0.275 | 0.795 | 0.842 |
| HAC-Net full | 0.892 | 0.110 | 0.355 | 0.923 | 0.775 | 0.175 | 0.585 | 0.946 |
| HAC-Net no-context | 0.856 | 0.124 | 0.383 | 0.899 | 0.438 | 0.277 | 0.777 | 0.919 |
| HAC-Net no-RE | 0.854 | 0.126 | 0.419 | 0.845 | 0.777 | 0.181 | 0.632 | 0.811 |
| HAC-Net no-ctx/no-RE | 0.738 | 0.154 | 0.500 | 0.745 | 0.408 | 0.308 | 0.903 | 0.742 |
| HAC-Net length-only context | 0.857 | 0.124 | 0.382 | 0.903 | 0.457 | 0.256 | 0.721 | 0.926 |

Standard MLP uses concatenated ESM+context; HAC-Net variants use the token encoder with assay context and/or the study random effect as indicated.

### Table S6. Classic external peptide benchmarks (AUC; no study/assay context)

These sets were obtained from the public LBCE-ESM benchmark collection (https://github.com/wzzzzops/LBCE-ESM); the source peptide sets are not redistributed with our repository. BCPreds, Blind387 and Chen originate from the classical linear B-cell epitope benchmark literature.

| Benchmark | n | Full | No-context | No-RE | No-both | ESM-mean HBM |
|---|---:|---:|---:|---:|---:|---:|
| BCPreds | 1313 | 0.566 | 0.576 | 0.560 | 0.572 | 0.567 |
| Blind387 | 341 | 0.614 | **0.687** | 0.640 | 0.664 | 0.624 |
| Chen | 1625 | 0.536 | 0.550 | 0.522 | 0.542 | 0.557 |

These cohorts lack study/assay metadata; they cannot validate the calibration-budget claim and are reported as a sequence-generalization limitation.

### Table S7. Prior-variance sensitivity (ESM-mean HBM, external n≥20, 200 splits)

| tau | m=1 Brier | m=1 ECE | m=1 coverage | m=5 Brier | m=5 ECE | m=5 coverage | m=10 Brier | m=10 ECE | m=10 coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.44 | 0.193 | 0.051 | 0.773 | 0.135 | 0.044 | 0.868 | 0.118 | 0.033 | 0.909 |
| 2 | 0.179 | 0.060 | 0.901 | 0.125 | 0.039 | 0.938 | 0.112 | 0.032 | 0.938 |
| 3 | 0.168 | 0.077 | 0.962 | 0.119 | 0.038 | 0.959 | 0.109 | 0.034 | 0.964 |
| 5 | 0.162 | 0.090 | 0.991 | 0.117 | 0.042 | 0.974 | 0.108 | 0.037 | 0.968 |

Coverage is study-level predictive-interval coverage (Monte Carlo, 2000 draws).

### Table S8. Simulation (tau_prior=1.5; tau_true=1.5 and 3.0; 100 replicates)

#### tau_true=1.5

| m | p_{pop} Brier | Hier Brier | MLE Brier | Global Brier | p_{pop} NLL | Hier NLL | MLE NLL | Global NLL | p_{pop} cov | Hier cov | MLE cov | Global cov |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.201 | 0.201 | 0.201 | 0.201 | 0.586 | 0.586 | 0.586 | 0.586 | 0.963 | 0.963 | 0.963 | 0.963 |
| 1 | 0.201 | 0.188 | 0.401 | 0.206 | 0.586 | 0.555 | 3.690 | 0.602 | 0.962 | 0.962 | 1.000 | 0.524 |
| 2 | 0.201 | 0.181 | 0.282 | 0.203 | 0.586 | 0.537 | 2.057 | 0.592 | 0.962 | 0.962 | 0.995 | 0.539 |
| 5 | 0.201 | 0.168 | 0.192 | 0.201 | 0.586 | 0.506 | 0.849 | 0.587 | 0.962 | 0.965 | 0.984 | 0.544 |
| 10 | 0.201 | 0.159 | 0.166 | 0.201 | 0.586 | 0.483 | 0.560 | 0.586 | 0.961 | 0.970 | 0.977 | 0.546 |

#### tau_true=3.0

| m | p_{pop} Brier | Hier Brier | MLE Brier | Global Brier | p_{pop} NLL | Hier NLL | MLE NLL | Global NLL | p_{pop} cov | Hier cov | MLE cov | Global cov |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.229 | 0.229 | 0.229 | 0.229 | 0.653 | 0.653 | 0.653 | 0.653 | 0.769 | 0.769 | 0.769 | 0.769 |
| 1 | 0.229 | 0.191 | 0.286 | 0.228 | 0.653 | 0.561 | 2.626 | 0.649 | 0.770 | 0.806 | 1.000 | 0.313 |
| 2 | 0.229 | 0.169 | 0.199 | 0.226 | 0.653 | 0.507 | 1.445 | 0.642 | 0.770 | 0.845 | 0.991 | 0.314 |
| 5 | 0.229 | 0.141 | 0.142 | 0.224 | 0.653 | 0.436 | 0.691 | 0.639 | 0.770 | 0.907 | 0.984 | 0.309 |
| 10 | 0.229 | 0.125 | 0.123 | 0.223 | 0.653 | 0.394 | 0.470 | 0.637 | 0.773 | 0.950 | 0.980 | 0.310 |

Coverage is study-level predictive-interval coverage (Monte Carlo). With the integrated-MLE sensitivity, the m=1 NLL was 0.578 (Brier 0.198) with coverage 1.00, versus NLL 0.561 and coverage 0.806 for the hierarchical model (tau_true=3.0).

### Table S9. Strict external subset (unseen study + unseen family; 31 studies, 3908 peptides, n≥20)

| m | ESM Brier | ESM coverage | Full Brier | Full coverage |
|---:|---:|---:|---:|---:|
| 0 | 0.211 | 0.692 | 0.219 | 0.713 |
| 5 | 0.138 | 0.872 | 0.143 | 0.872 |
| 10 | 0.125 | 0.922 | 0.129 | 0.912 |

### Table S10. Nested-OOF scope

The main ESM-mean HBM is fitted end-to-end per outer fold; no OOF-score input or second-stage calibration model is used. The calibration budget is inference-time adaptation of the study intercept on m labeled peptides disjoint from the evaluation peptides. Nested-OOF is required only for the exploratory OOF-score branches, not for the main model.

### Table S11. Temporal external validation: main metrics

Train ≤2015 / evaluate >2015; 3-seed ESM-mean HBM. Future studies are unseen and predicted with p_{pop}. Point estimates with study-cluster bootstrap 95% CIs (B=1000, seed 917). The full-trained row is descriptive only (training includes later-period studies).

| Cohort / model | n (studies) | AUC | Brier | NLL | ECE | Coverage | n≥10 coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical-trained, >2015 | 4240 (137) | 0.737 [0.503, 0.855] | 0.254 [0.144, 0.389] | 0.766 [0.454, 1.164] | 0.206 [0.047, 0.407] | 0.876 [0.818, 0.927] | 0.636 [0.461, 0.794] |
| Historical-trained, >2015 strict | 3096 (88) | 0.772 [0.536, 0.870] | 0.215 [0.109, 0.335] | 0.657 [0.376, 1.018] | 0.141 [0.043, 0.375] | 0.886 [0.818, 0.955] | 0.667 [0.471, 0.857] |
| Full-trained descriptive, >2015 | 4240 (137) | 0.703 [0.505, 0.811] | 0.233 [0.164, 0.319] | 0.667 [0.505, 0.868] | 0.124 [0.053, 0.352] | 0.912 [0.869, 0.956] | 0.667 [0.500, 0.824] |

### Table S12. Temporal calibration budget (future n≥20: 23 studies, 3858 peptides)

200 random 50/50 splits; values are split mean [study-bootstrap 95% CI]. Coverage is study-level predictive-interval coverage (Monte Carlo, 2000 draws); width is (upper−lower)/n.

| m | Brier | NLL | ECE | macro \|bias\| | coverage | width |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.253 [0.140, 0.410] | 0.776 [0.458, 1.239] | 0.202 [0.059, 0.417] | 0.292 [0.203, 0.392] | 0.731 [0.565, 0.913] | 0.694 [0.628, 0.761] |
| 1 | 0.206 [0.116, 0.340] | 0.630 [0.383, 1.017] | 0.157 [0.044, 0.339] | 0.241 [0.174, 0.333] | 0.746 [0.565, 0.913] | 0.644 [0.581, 0.708] |
| 2 | 0.179 [0.103, 0.298] | 0.555 [0.340, 0.890] | 0.130 [0.038, 0.286] | 0.211 [0.149, 0.285] | 0.752 [0.565, 0.913] | 0.600 [0.536, 0.661] |
| 5 | 0.142 [0.080, 0.244] | 0.452 [0.284, 0.741] | 0.084 [0.030, 0.201] | 0.161 [0.117, 0.215] | 0.782 [0.609, 0.913] | 0.501 [0.446, 0.559] |
| 10 | 0.120 [0.066, 0.224] | 0.388 [0.237, 0.682] | 0.055 [0.021, 0.144] | 0.121 [0.087, 0.162] | 0.831 [0.652, 0.957] | 0.412 [0.358, 0.464] |

### Table S13. Temporal calibration-budget baselines (future n≥20; ESM-mean HBM)

Hierarchical = Gaussian prior; MLE = unpenalized plug-in study intercept; Global = one global Platt calibrator fitted on all calibration peptides. Point estimates (split means); CIs are in the result files. Coverage is study-level predictive-interval coverage (Monte Carlo, 2000 draws). The hierarchical column is from the baseline run; Table S12 uses the dedicated CI run. Independent RNG streams can differ by ≤0.002.

| m | Hier Brier | MLE Brier | Global Brier | Hier NLL | MLE NLL | Global NLL | Hier cov | MLE cov | Global cov |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.253 | 0.253 | 0.253 | 0.776 | 0.776 | 0.776 | 0.731 | 0.731 | 0.731 |
| 1 | 0.206 | 0.158 | 0.222 | 0.630 | 1.524 | 0.644 | 0.747 | 1.000 | 0.252 |
| 2 | 0.179 | 0.129 | 0.218 | 0.555 | 0.935 | 0.630 | 0.752 | 0.987 | 0.241 |
| 5 | 0.142 | 0.107 | 0.215 | 0.452 | 0.486 | 0.620 | 0.783 | 0.965 | 0.227 |
| 10 | 0.120 | 0.099 | 0.214 | 0.388 | 0.381 | 0.617 | 0.829 | 0.958 | 0.227 |

### Table S14. Temporal sensitivity cohorts and 2018 cutoff

| Cohort | m=0 Brier | m=5 Brier | m=10 Brier | m=0 coverage | m=5 coverage | m=10 coverage |
|---|---:|---:|---:|---:|---:|---:|
| 2015 cutoff, n≥20 (23 studies) | 0.253 | 0.142 | 0.120 | 0.731 | 0.782 | 0.831 |
| 2015 cutoff, n≥10 (33 studies) | 0.257 | 0.141 | 0.121 | 0.707 | 0.841 | 0.877 |
| 2015 cutoff, strict n≥20 (13 studies) | 0.207 | 0.140 | 0.126 | 0.698 | 0.820 | 0.878 |
| 2018 cutoff, n≥20 (19 studies) | 0.199 | 0.152 | 0.141 | 0.833 | 0.912 | 0.947 |

For the 2018 cutoff, the historical-trained model's main metrics were AUC 0.743, Brier 0.204, NLL 0.595, ECE 0.150 and coverage 0.934; the strict subset gave AUC 0.715, Brier 0.217, NLL 0.625, ECE 0.162 and coverage 0.909.

### Table S15. Bcipep second-database external validation

IEDB-trained ESM-mean HBM; 815 peptides / 289 citation-defined studies. Labels are Bcipep immunogenicity categories (immunogenic/immunodominant vs null-immunogenic). Study-cluster bootstrap 95% CIs (B=1000, seed 917).

| Model | AUC | Brier | NLL | ECE | Coverage | n≥10 coverage | within-study AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ESM-mean HBM | 0.616 [0.457, 0.686] | 0.229 [0.207, 0.253] | 0.661 [0.600, 0.725] | 0.216 [0.133, 0.320] | 0.990 [0.976, 1.000] | 0.846 [0.636, 1.000] | 0.591 |
| ESM-only MLP | 0.521 [0.391, 0.614] | 0.410 [0.362, 0.458] | 1.164 [1.035, 1.302] | 0.433 [0.335, 0.555] | — | — | 0.644 |
| ESM+context, no RE | 0.617 [0.481, 0.682] | 0.261 [0.234, 0.295] | 0.758 [0.678, 0.856] | 0.248 [0.171, 0.351] | — | — | 0.657 |
| Standard MLP | 0.632 [0.513, 0.735] | 0.216 [0.169, 0.259] | 0.693 [0.546, 0.834] | 0.180 [0.132, 0.256] | — | — | 0.648 |
| Meta-only LR | 0.637 [0.419, 0.738] | 0.208 [0.179, 0.237] | 0.606 [0.534, 0.679] | 0.201 [0.167, 0.298] | — | — | 0.534 |

Standard MLP uses concatenated ESM+context.

### Table S16. Bcipep calibration budget (n≥10: 13 citations, 305 peptides)

200 random 50/50 splits; values are split mean [study-bootstrap 95% CI]. Coverage is study-level predictive-interval coverage (Monte Carlo, 2000 draws); width is (upper−lower)/n. NLL values are from the hierarchical baseline run.

| m | Brier | NLL | ECE | macro \|bias\| | coverage | width |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.272 [0.232, 0.329] | 0.783 [0.667, 0.949] | 0.164 [0.110, 0.299] | 0.367 [0.282, 0.460] | 0.843 [0.615, 1.000] | 0.862 [0.741, 0.949] |
| 1 | 0.235 [0.184, 0.291] | 0.689 [0.557, 0.853] | 0.123 [0.078, 0.249] | 0.290 [0.201, 0.379] | 0.919 [0.769, 1.000] | 0.806 [0.700, 0.890] |
| 2 | 0.214 [0.159, 0.270] | 0.635 [0.498, 0.801] | 0.113 [0.072, 0.224] | 0.249 [0.171, 0.331] | 0.940 [0.769, 1.000] | 0.755 [0.671, 0.831] |
| 5 | 0.188 [0.125, 0.246] | 0.563 [0.402, 0.719] | 0.100 [0.062, 0.190] | 0.190 [0.129, 0.263] | 0.953 [0.846, 1.000] | 0.652 [0.581, 0.721] |

Within the 9 citations with n≥10 and both labels, the direction was consistent (m=5 Brier 0.218, ECE 0.138, coverage 0.947); CIs were wider.

### Table S17. Bcipep calibration-budget baselines (n≥10; ESM-mean HBM)

Hierarchical = Gaussian prior; MLE = unpenalized plug-in study intercept; Global = one global Platt calibrator. Point estimates (split means). Coverage is study-level predictive-interval coverage (Monte Carlo). The hierarchical column is from the baseline run; Table S16 uses the dedicated CI run. Independent RNG streams can differ by ≤0.002.

| m | Hier Brier | MLE Brier | Global Brier | Hier NLL | MLE NLL | Global NLL | Hier cov | MLE cov | Global cov |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.272 | 0.272 | 0.272 | 0.783 | 0.783 | 0.783 | 0.843 | 0.843 | 0.843 |
| 1 | 0.235 | 0.280 | 0.268 | 0.689 | 2.755 | 0.755 | 0.919 | 1.000 | 0.447 |
| 2 | 0.214 | 0.218 | 0.257 | 0.635 | 1.593 | 0.711 | 0.938 | 0.993 | 0.447 |
| 5 | 0.188 | 0.179 | 0.255 | 0.563 | 0.842 | 0.704 | 0.953 | 0.981 | 0.443 |

Integrated-MLE sensitivity was similar in the temporal and Bcipep cohorts. At m=1 it reduced NLL from 1.524 to 0.422 (temporal) and from 2.755 to 0.617 (Bcipep) but gave coverage 1.00; the hierarchical prior gave NLL 0.630/0.689 and coverage 0.747/0.919. At m=5, integrated MLE NLL was 0.399/0.539 versus 0.452/0.563 for the hierarchical prior, with coverage 0.965/0.980 versus 0.782/0.953. The intercept-at-bound rate at m=1 was 100% in both cohorts; at m=5 it was 56.4% (temporal) and 49.3% (Bcipep).

### Table S18. Paired calibration-budget differences vs m=0 (temporal and Bcipep)

Paired differences use the same resampled studies and splits. Values are point estimates [study-bootstrap 95% CI] for the hierarchical model.

| Cohort | m | ΔBrier | ΔNLL | ΔECE | Δcoverage |
|---|---:|---:|---:|---:|---:|
| Temporal >2015 (n≥20) | 5 | −0.111 [−0.219, −0.030] | −0.325 [−0.656, −0.097] | −0.117 [−0.257, −0.010] | +0.050 [−0.087, +0.175] |
| Temporal >2015 (n≥20) | 10 | −0.133 [−0.262, −0.038] | −0.389 [−0.756, −0.122] | −0.147 [−0.313, −0.015] | +0.100 [−0.043, +0.261] |
| Bcipep (n≥10) | 5 | −0.084 [−0.163, −0.030] | −0.220 [−0.424, −0.079] | −0.064 [−0.186, −0.001] | +0.110 [−0.077, +0.308] |

### Table S19. Key calibration-budget baseline contrasts (temporal and Bcipep)

Contrasts are hierarchical minus study MLE or hierarchical minus global Platt. Values are point estimates [study-bootstrap 95% CI].

| Cohort | Contrast | m | Metric | Difference [95% CI] |
|---|---|---:|---|---:|
| Temporal >2015 | Hier − MLE | 1 | NLL | −0.894 [−2.931, +0.012] |
| Temporal >2015 | Hier − MLE | 1 | coverage | −0.253 [−0.435, −0.087] |
| Temporal >2015 | Hier − MLE | 5 | Brier | +0.034 [−0.012, +0.079] |
| Temporal >2015 | Hier − Global | 5 | coverage | +0.555 [0.304, 0.696] |
| Temporal >2015 | Hier − Global | 10 | Brier | −0.094 [−0.139, −0.019] |
| Temporal >2015 | Hier − Global | 10 | NLL | −0.230 [−0.344, −0.003] |
| Bcipep | Hier − MLE | 1 | NLL | −2.066 [−3.801, −0.761] |
| Bcipep | Hier − MLE | 5 | Brier | +0.009 [−0.023, +0.042] |
| Bcipep | Hier − Global | 5 | coverage | +0.510 [0.077, 0.769] |

### Table S20. Motivating audit of the IEDB-derived binary benchmark

Descriptive audit used to motivate the calibration problem; these values are not part of the primary analyses. Source: benchmark construction audit (2026-12-13).

| Quantity | Value | Notes |
|---|---:|---|
| Within-antigen AUC, frozen ESM-2 mean | 0.601 [0.565, 0.635] | 180 antigens |
| Within-antigen AUC gain from antigen context | +0.045 [0.006, 0.085] | 154 antigens |
| Pooled AUC, meta-only vs ESM-only | 0.866 vs 0.722 | Study metadata only vs ESM |
| Studies all-positive | 74.7% | 679 studies |
| Studies all-negative | 5.6% | 679 studies |
| Peptides appearing in >1 study | 1.2% | 22 336 peptides |
| Median peptides per study | 2 | 679 studies |

## Supplementary figures

The images for Figs. S1–S4 are provided in the separate `CBAC_Supplementary_Figures` file and correspond one-to-one with the legends below.

- **Fig. S1.** Study heterogeneity and the P1-versus-study-held-out gap. (a) Distribution of study positive rates across 679 studies; 74.7% all-positive, 5.6% all-negative; median 2 peptides per study. (b) P1 (family/near-duplicate-held-out) versus P2 (study-held-out) AUC for the standard MLP, ESM-mean HBM and HAC-Net full. (c) Study label composition.
- **Fig. S2.** Controlled simulation of the calibration budget under study shift (model prior τ=1.5; target τ_{true}=1.5 in the top row and 3.0 in the bottom row; 100 replicates; 60 studies × 50 peptides). The bottom row is the prior-mismatch scenario; global Platt fails and unpenalized plug-in study MLE is unstable at small m.
- **Fig. S3.** Prior-variance sensitivity (ESM-mean HBM, external n≥20; 200 splits). (a) Brier, (b) ECE and (c) study-level predictive-interval coverage for τ=1.44, 2, 3 and 5 as a function of the calibration budget m.
- **Fig. S4.** HAC-Net ablations and classic external benchmarks. (a) P1/P2 AUC and (b) P1/P2 study-level coverage for full, no-context, no study-RE, neither and length-only context; (c) AUC on BCPreds, Blind387 and Chen (3-seed ensemble). ESM-mean HBM is shown as a comparator.

## Reproducibility

All numbers in the main manuscript and this supplement are generated from the saved result directories under `methods_results/`. The full data-preparation, ESM-feature extraction and main-model training commands are in the repository README; the commands below regenerate the final tables from the saved predictions. The main commands are:

```powershell
# Recompute saved study-level intervals with the final discrete-count quantile rule,
# then rebuild the main table and the stability summary.
python tools\w4_recompute_coverage.py
python tools\w4_main_table.py --bootstrap 1000
python tools\w4_calib_mc_stability.py
python tools\w4_calib_budget_ci.py --splits 200 --boot 1000 --min-n 20 --coverage mc --out methods_results\w4_calib_budget_ci_mc
python tools\w4_calib_budget_ci.py --splits 200 --boot 1000 --min-n 10 --coverage mc --out methods_results\w4_calib_budget_ci_min10_mc
python tools\w4_calib_budget_ci.py --splits 200 --boot 1000 --min-n 20 --subset-col clean_study_family --coverage mc --out methods_results\w4_calib_budget_ci_strict_mc
python tools\w4_calib_budget_baselines.py --splits 200 --boot 1000 --min-n 20 --coverage mc --out methods_results\w4_calib_budget_baselines_mc
python tools\w4_calib_budget_simulation.py --reps 100 --studies 60 --peptides 50 --taus 0.5,1.5,3.0 --tau-prior 1.5 --coverage mc --out methods_results\w4_calib_simulation_prior15_mc
python tools\w4_calib_budget_simulation.py --reps 100 --studies 60 --peptides 50 --taus 0.5,1.5,3.0 --coverage mc --out methods_results\w4_calib_simulation_mc
python tools\w4_calib_budget_ci.py --splits 200 --boot 1000 --min-n 20 --tau-full 2 --tau-esm 2 --coverage mc --out methods_results\w4_calib_tau2_mc
python tools\w4_calib_budget_ci.py --splits 200 --boot 1000 --min-n 20 --tau-full 3 --tau-esm 3 --coverage mc --out methods_results\w4_calib_tau3_mc
python tools\w4_calib_budget_ci.py --splits 200 --boot 1000 --min-n 20 --tau-full 5 --tau-esm 5 --coverage mc --out methods_results\w4_calib_tau5_mc
python tools\w4_temporal_external.py --cutoff 2015 --seeds 917,1234,2026
python tools\w4_temporal_summary.py
python tools\w4_calib_budget_ci.py --predictions methods_results\w4_temporal_external\predictions.csv --out methods_results\w4_calib_budget_ci_temporal_mc --models esm_hbm --tau-esm 1.479 --min-n 20 --splits 200 --boot 1000 --coverage mc
python tools\w4_calib_budget_ci.py --predictions methods_results\w4_temporal_external\predictions.csv --out methods_results\w4_calib_budget_ci_temporal_min10_mc --models esm_hbm --tau-esm 1.479 --min-n 10 --splits 200 --boot 1000 --coverage mc
python tools\w4_calib_budget_ci.py --predictions methods_results\w4_temporal_external\predictions.csv --out methods_results\w4_calib_budget_ci_temporal_strict_mc --models esm_hbm --tau-esm 1.479 --min-n 20 --subset-col clean_study_family --splits 200 --boot 1000 --coverage mc
python tools\w4_calib_budget_baselines.py --predictions methods_results\w4_temporal_external\predictions.csv --out methods_results\w4_calib_budget_baselines_temporal_mc --models esm_hbm --tau-esm 1.479 --min-n 20 --splits 200 --boot 1000 --coverage mc
python tools\w4_temporal_external.py --cutoff 2018 --seeds 917,1234,2026 --out methods_results\w4_temporal_external_2018 --data-out data\w4_pep_temporal_2018
python tools\w4_calib_budget_ci.py --predictions methods_results\w4_temporal_external_2018\predictions.csv --out methods_results\w4_calib_budget_ci_temporal_2018_mc --models esm_hbm --tau-esm 1.403 --min-n 20 --splits 200 --boot 1000 --coverage mc
python tools\w4_calib_budget_baselines.py --predictions methods_results\w4_temporal_external_2018\predictions.csv --out methods_results\w4_calib_budget_baselines_temporal_2018_mc --models esm_hbm --tau-esm 1.403 --min-n 20 --splits 200 --boot 1000 --coverage mc
python tools\w4_bcipep_prepare.py
python src\w4_pep_esm.py --csv data\w4_bcipep\peptides_bcipep_clean.csv --out data\w4_bcipep\esm2_650m_mean.npy --meta-out data\w4_bcipep\esm2_meta.json --batch 64
python tools\w4_bcipep_external.py
python tools\w4_bcipep_summary.py
python tools\w4_calib_budget_ci.py --predictions methods_results\w4_bcipep_external\predictions_n10.csv --out methods_results\w4_calib_budget_ci_bcipep_n10_mc --models esm_hbm --tau-esm 1.450 --min-n 10 --ms 0,1,2,5 --splits 200 --boot 1000 --coverage mc
python tools\w4_calib_budget_ci.py --predictions methods_results\w4_bcipep_external\predictions_both_n10.csv --out methods_results\w4_calib_budget_ci_bcipep_both_n10_mc --models esm_hbm --tau-esm 1.450 --min-n 10 --ms 0,1,2,5 --splits 200 --boot 1000 --coverage mc
python tools\w4_calib_budget_baselines.py --predictions methods_results\w4_bcipep_external\predictions_n10.csv --out methods_results\w4_calib_budget_baselines_bcipep_n10_mc --models esm_hbm --tau-esm 1.450 --min-n 10 --ms 0,1,2,5 --splits 200 --boot 1000 --coverage mc
python tools\w4_calib_coverage_validation.py --splits 50 --stability-splits 10
python report\make_cbac_figure1_pipeline.py
python report\make_cbac_figures_arial.py
python report\make_cbac_figure3_baselines.py
python report\make_cbac_graphical_abstract_flow.py
python report\cbac_qa_counts.py
```

Tables S18 and S19 are derived from the `metrics.json` files of the temporal and Bcipep baseline runs; Table S20 reports the descriptive audit used in the Introduction. NLL paired differences in Table S18 are from the hierarchical baseline run. Paired differences in Tables S4d, S18 and S19 are computed from unrounded split means; subtracting the rounded point estimates in the corresponding tables can differ by 0.001. The internal project prefix (`w4_`) in file names is retained for reproducibility and is not a study-arm label.

All final commands use `--coverage mc` and the default `--n-draw 2000`; each `metrics.json` records `coverage_method`, `quantile_method='inverted_cdf'`, `n_draw`, the number of splits and bootstrap replicates, the seed, the model/τ settings and script hashes. `tools/w4_quant_calib_budget.py` contains the legacy exploratory experiment and is not part of the final results; it is marked as legacy and writes to a separate `*_legacy` directory. `tools/w4_hacnet_calib_budget_external.py` is an early normal-approximation experiment and is also marked legacy. `tools/w4_quant_hbm.py` is an exploratory quantitative-resource script and is not used for the submitted tables.

**Mini-batch prior normalization.** In the training loss, the Gaussian prior term is added to the mean negative log-likelihood of each mini-batch with a `1/N_tri` scaling (`N_tri` = number of inner-training peptides). This is the per-observation MAP normalization for an average-NLL minibatch; it was checked against the training code and is documented in `docs/MINI_BATCH_PRIOR.md` in the public repository.
