# Calibration budget: model-agnostic hierarchical calibration of B-cell peptide assay predictions under study shift

**Author:** Siyu Xiong

**Affiliation:** Guangxi University, Nanning 530004, China

**Corresponding author:** Siyu Xiong, Guangxi University, Nanning 530004, China; email: [to be completed]

<!-- pagebreak -->

## Abstract

B-cell peptide assay datasets pool studies with different hosts, assays and base rates. Pooled AUC can remain high while absolute probabilities and study-level intervals fail for a new study. We introduce a model-agnostic hierarchical calibration layer and a calibration budget: the number of labeled peptides from a new study needed for calibrated probabilities. We combined a frozen ESM-2 mean representation with assay context and a study random intercept. The study intercept is updated with m labeled peptides. We evaluated internal protocols (22 336 peptides, 679 studies), a separate Immune Epitope Database (IEDB) sample (6202 peptides, 328 unseen studies), a later-period IEDB cohort (4240 peptides, 137 unseen studies), and the independent Bcipep dataset (815 peptides, 289 citations; different immunogenicity endpoint). Externally, the ESM-mean hierarchical model achieved AUC 0.674, Brier 0.237, NLL 0.675, ECE 0.087 and study-level coverage 0.924, 0.676 for studies with at least 10 peptides. In the 45-study n≥20 cohort, five peptides per study reduced Brier from 0.238 to 0.135 and raised coverage from 0.728 to 0.868; ten gave 0.118 and 0.909, below 95%. Global Platt coverage was near 0.30; plug-in study MLE was unstable at m=1 (NLL 1.92 vs 0.57) and less calibrated at m≥5. Temporal and exploratory Bcipep analyses were directionally consistent (m=5 Brier 0.142 and 0.188; coverage 0.782 and 0.953). Under study shift, calibration requires study-specific labels; global calibration is insufficient. Five labels per study recover most of the gain. Report Brier, NLL, ECE and coverage alongside AUC.

**Keywords:** B-cell epitope prediction; peptide assay positivity; probability calibration; hierarchical model; study heterogeneity; calibration budget

## 1. Introduction

Peptide-level B-cell epitope predictors are trained on binding-assay records aggregated from many laboratories. A dataset can combine enzyme-linked immunosorbent assays (ELISA), microarray assays and other binding readouts, performed in different host species, with different peptide lengths and very different positive rates. The resulting labels are useful, but they are not exchangeable samples from one population. Modern predictors based on protein language models and deep architectures improve pooled discrimination [1–4], yet their evaluation is usually dominated by a single question: how well does the model rank peptides when all studies are pooled?

This evaluation choice hides a second, more practical question. If a new study supplies peptides from a new antigen or a new assay, what is the probability that a particular peptide will be positive in that study, and how uncertain is that probability? A model can rank peptides well inside a study and still produce probabilities that are systematically too high or too low for another study, because the study's baseline response rate is an unobserved effect. The problem is not unique to epitope prediction: calibration is a known weak point of clinical prediction models [5,6], and dataset shift is a central concern for reliable machine learning [7–10]. In B-cell assay prediction, however, the shift is structured: studies, host species and assay methods are observed, but the study-specific baseline is not observed for a new study.

**B-cell epitope prediction.** Sequence-based B-cell epitope prediction has moved from k-mer and physicochemical features to protein language models [13–15]. BepiPred-2.0 and BepiPred-3.0 [1,2] are widely used sequence-based baselines; BepiPred-3.0 uses ESM representations and a convolutional head. Structure-based methods such as DiscoTope-3.0 [3] and B-EPIC [4] exploit structural or language-model representations, and phylogeny-informed transfer learning has also been explored [16]. Reviews emphasize the growth of data and models but also the difficulty of comparing predictors trained on overlapping IEDB records [17,18]. Our work does not replace these predictors; it adds a calibration layer and an evaluation protocol that can be applied on top of their scores.

**Calibration, hierarchy and uncertainty.** Platt scaling, isotonic regression, beta calibration and temperature scaling are standard post-hoc calibrators [19–23]. They assume that calibration and test data are exchangeable; under study shift, a single global map cannot represent study-specific base rates, and the same peptide score can correspond to different absolute probabilities in different studies. Calibrated regression extends this idea to continuous outcomes [24]; here the target is a binary study-level probability. Proper scoring rules [25,26], calibration diagnostics such as ECE [27,28] and clinical reporting guidance [5,6,29] motivate our primary metrics. Mixed-effects logistic models with study random intercepts borrow strength across studies [30–32]; a Gaussian prior shrinks small studies [33], and Laplace approximation and expectation–maximization are standard computational tools [34–37]. Our contribution is not the mixed-effects model itself, but the identifiability result, the calibration-budget formulation and the evaluation protocol that makes the study effect visible. Conformal prediction provides distribution-free coverage under exchangeability [38,39] and handles covariate shift by weighting [40,41]; it has been used for protein mining [42] and calibrated abstention in T-cell epitope prediction [43]. Our intervals are model-based and tied to the study effect, which is the object of the calibration budget.

**Study shift and evaluation.** Dataset shift has been studied extensively in machine learning [7–10,44], and calibration under shift is a recognized failure mode in biomedical prediction [9,45]. Our protocol follows the principle that the validation unit must match the deployment unit: a new study is evaluated with studies (and, as a sensitivity, antigen families) held out, not with individual peptides. The strict subset and the external cohort are designed around this principle.

Our earlier audit of a large Immune Epitope Database (IEDB)-derived benchmark [11,12] made this concrete. Within antigen families, the frozen ESM-2 representation carried a real but modest signal (within-antigen AUC 0.601, 95% CI 0.565–0.635; 180 antigens). Adding antigen context improved within-antigen ranking by a small amount (AUC +0.045, 95% CI 0.006–0.085). In contrast, a model using only study metadata achieved a pooled AUC of 0.866, versus 0.722 for ESM alone; 74.7% of studies were all-positive and only about 1.2% of peptides appeared in more than one study. The pooled ranking is therefore dominated by study composition, not by peptide-intrinsic discrimination. These observations motivate a different target: calibrated absolute probabilities and empirically evaluated uncertainty under study shift.

We make five contributions. (i) We formulate study-shift calibration as a risk problem: for a predictor f, R(f) = E[(f(X,S)−Y)²] decomposes into an irreducible term and a conditional probability estimation error, and we show that an unseen study's intercept is not identified from unlabeled data, so the study-specific probability has strictly positive excess risk relative to the population-average rule. (ii) We introduce the calibration budget, a label-efficiency frontier that reports how Brier, NLL, ECE and study-level coverage change as m labeled peptides are added to a new study. (iii) We derive a model-agnostic hierarchical layer: a Gaussian study prior is updated by the m labels, and the Laplace posterior precision shows how the prior stabilizes small budgets while vanishing as m grows. (iv) We define a de-confounded evaluation protocol with study-held-out and antigen-family-held-out splits, unseen-study external validation, temporal validation and a second database, all reporting study-level predictive-interval coverage with a study-cluster bootstrap. (v) We provide a comprehensive empirical test across two backbones, strict subsets, calibration baselines, a controlled simulation, two independent IEDB cohorts and Bcipep. The main model is deliberately simple (frozen ESM-2 mean representation + assay context + study random intercept); a token-encoder variant is treated as an ablation.

## 2. Methods

### 2.1 Problem formulation

Let D = {(x_{i}, c_{i}, s_{i}, y_{i})}_{i=1}^{N} denote the training data, where x_{i} is a peptide sequence, c_{i} an assay-context vector, s_{i} a study index and y_{i} ∈ {0,1} a binary label. Write X_{i} = (x_{i}, c_{i}) and S_{i} = s_{i}. A predictor is a map f: X × S → [0,1]. The **study-invariant score** is η_{i} = s_{θ}(x_{i}) + g_{γ}(c_{i}), where s_{θ} is a peptide-score function and g_{γ} is a context encoder. The observation model is

$$ logit F_{s}(X_{i}) = η_{i} + b_{s},   b_{s} ~ N(0, τ^{2}),   (1) $$

where F_{s}(X) = P(Y = 1 | X, S = s) and σ is the logistic function. We assume that the study-specific random intercept is independent of the peptide and assay-context feature distribution, such that p(X | b_{s}) = p(X) and the marginal distribution of X does not depend on the study effect. The **population-average probability** is p_{pop,i} = E_{b}[σ(η_{i} + b)], with b ~ N(0, τ^{2}), and the **seen-study probability** is p_{study,i} = σ(η_{i} + b̂_{s}). For an unseen study, the likelihood of unlabeled (x, c) does not depend on b_{s}; the posterior of b_{s} therefore equals the prior and p_{pop} is the only identified probability. Labeled peptides from the study identify b_{s}. This identifiability boundary is the formal reason for a calibration budget.

### 2.2 Theoretical analysis

Calibration under study shift is a risk problem, not only a ranking problem. Let F_{S}(X) = P(Y = 1 | X, S). For any predictor f,

$$ R(f) = E[(f(X,S) − Y)^{2}] = E[(f(X,S) − F_{S}(X))^{2}] + E[F_{S}(X)(1 − F_{S}(X))].   (2) $$

The second term is irreducible; the first is the conditional probability estimation error. A predictor is **study-shift calibrated** when f(X, s) = F_{s}(X) for every study s in the deployment population.

**Proposition 1 (unseen-study identifiability).** Suppose study s_{new} is absent from training and only unlabeled peptides from s_{new} are available. Then (i) the posterior of b_{new} equals its prior; (ii) the identified probability is p_{pop}; and (iii) if τ > 0 and b_{new} ≠ 0, the best predictor that uses only X has excess Brier risk E[(F_{new}(X) − p_{pop}(X))^{2}] over the study-specific Bayes rule. The proof is given in Supplementary Methods S-M7.

**Proposition 2 (shrinkage and label efficiency).** Given a calibration set C of m labeled peptides from study s, the Laplace posterior mode of b_{s} satisfies

$$ b̂_{s}(m) = argmax_{b} [ ∑_{j∈C} ( y_{j} log σ(η_{j}+b) + (1−y_{j}) log(1−σ(η_{j}+b)) ) − b^{2}/(2τ^{2}) ],   (3) $$

with posterior precision τ^{−2} + J_{s}(m), where J_{s}(m) = ∑_{j∈C} p_{j}(1−p_{j}). Hence b̂_{s}(m) → 0 as m → 0 and b̂_{s}(m) → b_{MLE} as m → ∞. The Gaussian prior contributes a fixed precision of τ^{−2}. With average per-label Fisher information J_{s}(m)/m, this corresponds approximately to m_{prior} ≈ τ^{−2}m/J_{s}(m) equivalent calibration labels; the budget m is the number of labels needed to overcome the prior.

**Definition 1 (calibration budget).** Let f_{m} be the predictor obtained after m labels from a new study, and let E^{eval}_{s} denote the held-out evaluation peptides of study s (disjoint from the calibration set C). Define the theoretical excess Brier risk

$$ B_{m} = E_{s}[∑_{i∈E^{eval}_{s}}(f_{m}(X_{i},s) − F_{s}(X_{i}))^{2}] / E_{s}[n^{eval}_{s}],   C_{m} = E_{s}[1{∑_{i∈E^{eval}_{s}}Y_{i} ∈ I^{95}_{s,m}}].   (4) $$

Here the numerator is the expected total squared error over the held-out evaluation peptides of a study and the denominator is the expected evaluation-set size, n^{eval}_{s}=|E^{eval}_{s}|, so B_{m} is the row-weighted excess Brier risk. In the second expression, I^{95}_{s,m} is the study-level 95% predictive interval for the positive count in study s. Its empirical counterpart, the **empirical held-out Brier risk**, is the Brier score of Eq. (7) on held-out evaluation peptides; in expectation, it differs from B_{m} by the irreducible term in Eq. (2). B_{m} uses the unknown conditional probabilities F_{s} and is therefore not directly identifiable from finite binary labels. In practice, we estimate this empirical held-out Brier risk B̂_{m} by that Brier score, averaged over repeated 50/50 splits. Under the same evaluation distribution, the paired difference B̂_{m} − B̂_{m'} is an unbiased estimate of B_{m} − B_{m'} up to sampling noise; the irreducible term (the second term of Eq. (2)) cancels in the paired difference, so a reduction in the empirical held-out Brier risk corresponds to a reduction in excess Brier risk. For tolerance ε and coverage level 1 − α, the **label-efficiency frontier** is m_{opt}(ε,α) = min{m: B_{m} ≤ ε and C_{m} ≥ 1 − α}. We estimate this frontier from B̂_{m} and the empirical coverage, using repeated 50/50 splits and a study-cluster bootstrap, and report the empirical curve without assuming monotonicity.

**Proposition 3 (global calibration).** Let p_{pop}(X) = E_{s}[F_{s}(X) | X] be the ideal population-level calibration function, i.e. the best predictor that uses only study-invariant information. For a study with b_{s} ≠ 0, using p_{pop} in place of F_{s} incurs excess Brier risk E[(F_{s}(X) − p_{pop}(X))^{2}] > 0. Hence no function of study-invariant information can remove the study-specific term. The fitted global Platt scaling baseline in Section 3.4 is a parametric approximation to such a study-invariant function, not p_{pop} itself; its empirical failure is consistent with, but not a direct test of, this population-level result.

Proposition 1 establishes why labels from the new study are necessary; Proposition 2 explains why a hierarchical prior is useful when m is small; Definition 1 makes the budget a label-efficiency frontier that is estimated empirically; and Proposition 3 explains why no study-invariant recalibration can remove the study-specific term.

### 2.3 Data and evaluation cohorts

The internal binary benchmark contains 22 336 unique peptides from 679 studies, derived from IEDB B-cell binding assays [11,46,47]. Labels are peptide-level majority votes over assays (ties discarded); assays are restricted to binding, peptides to 8–30 amino acids and standard amino acids. The IEDB endpoint is binding-assay positivity, not in vivo immunogenicity. Cleaning, near-duplicate and overlap rules are detailed in Supplementary Methods. Two 5-fold protocols were used: **P1**, which keeps antigen-family and near-duplicate components together (primary), and **P2**, which also keeps study components together (stress test). P2 tests the unseen-study regime.

The external cohort is a separate IEDB `bcell_search` sample (60 pages of 1000 rows, seed 20261217). After the same cleaning and a strict overlap audit (exact peptide match, same-length Hamming near-duplicate, and any shared reference/study), it contains 6202 peptides from 328 studies not present in training (positive rate 52.3%); a stricter subset removes all antigen families seen in training (4590 peptides / 201 studies; 45.3% positive). The external cohort is a same-period sample, not a different database. A **temporal external cohort** uses the maximum reference publication year: training uses studies published in or before 2015 (12 139 peptides / 602 studies; positive rate 20.0%) and evaluation uses the subset of the clean external cohort published after 2015 (4240 peptides / 137 unseen studies; positive rate 56.1%; strict 3096 / 88). A 2018-cutoff sensitivity (train ≤2018: 14 708 / 649; external >2018: 2811 / 121) is reported in the supplement. This is a later-period IEDB sample, not an independent database.

To add an independent second database, we used the non-redundant **Bcipep** release [48] (Zenodo DOI 10.5281/zenodo.20117401). From 1230 unique sequences, standard amino acids, 8–30 aa and the same overlap audit against IEDB training and external data left **815 peptides from 289 citation-defined studies**: 640 positive (immunogenic or immunodominant) and 175 negative (null-immunogenic; positive rate 78.5%). Study is the citation; host (`Model_studied`) and method (`Method`) were mapped into the IEDB context vocabulary. Bcipep is a 2005 curated database with an immunogenicity endpoint, not IEDB binding-assay positivity; its positive rate is much higher and citation groups are small (13 with n≥10, 7 with n≥20, 12 with both labels), so the budget analysis is exploratory.

### 2.4 Hierarchical calibration layer

The layer takes any peptide score. In the main model (ESM-mean HBM), the score is a frozen ESM-2 650M representation [13] averaged over the real residues, followed by a 1280→256→1 MLP with ReLU and dropout 0.2. The context encoder is a linear map on top-10 host and method indicators (plus an "other" category) and log length. Fixed effects are fitted by maximum a posteriori with AdamW (batch 256, learning rate 1e-3, weight decay 1e-4, 30 epochs; early stopping on an inner 10%-component validation AUC). The objective is mean negative log-likelihood plus ∑_{s} b_{s}^{2}/(2N_{train} τ^{2}), with N_{train} the inner-training size. The prior variance τ is estimated by one Laplace-EM update [37]:

$$ v_{s} = (∑_{i∈s} p_{i}(1−p_{i}) + τ^{−2})^{−1},   τ^{2} ← (1/|S|)∑_{s∈S}(b̂_{s}^{2} + v_{s}),   (5) $$

clipped to [0.25, 5.0], after which the model is refitted. p_{pop} is computed with Gauss–Hermite quadrature. For each study, b_{s} is drawn from its posterior (or N(0,τ²) for unseen studies), Bernoulli outcomes are sampled, and the 2.5th/97.5th quantiles of the simulated positive count over 2000 draws are taken using the inverted CDF; width is (upper−lower)/n. The same definition is used in the main table, external validation and calibration-budget tables. The token-encoder ablation (HAC-Net) applies the same layer to a token representation with mean pooling; the main model does not use it.

### 2.5 Calibration budget

Suppose a new study provides m labeled peptides, collected in the calibration set C, and the remaining peptides are unlabeled. With the fixed effects and τ estimated once from the training set and held fixed, the study intercept is updated by

$$ p(b_{s} | C) ∝ N(b_{s}; 0, τ^{2}) exp{ ∑_{j∈C} [ y_{j} log σ(η_{j}+b_{s}) + (1−y_{j}) log(1−σ(η_{j}+b_{s})) ] }.   (6) $$

We use a Gaussian posterior approximation (Laplace) or Gauss–Hermite quadrature. For an unlabeled peptide i in the same study, the calibrated probability is E_{b|C}[σ(η_{i}+b)]; the study-level interval is computed from the same posterior. The **calibration budget curve** repeats this for m=0,1,2,5,10. At m=0 the method reduces to p_{pop}. Calibration and evaluation peptides are disjoint, and the budget is measured within each study. This is an inference-time adaptation of the study intercept, not a second-stage model fitted on out-of-fold predictions.

### 2.6 Baselines and ablations

The main comparison rows are ESM-mean HBM (primary), HAC-Net full, HAC-Net no-context and HAC-Net no-RE; supplementary rows include a standard MLP, ESM-only MLP, ESM+context without study random effect, study fixed effects, a meta-only logistic regression and length-only context variants (Table S5). Calibration-budget baselines are: (i) uncalibrated p_{pop}; (ii) an unpenalized study intercept fitted on the same m peptides (study MLE), with plug-in point prediction p=σ(η+â); (iii) one global Platt calibrator (intercept and slope) fitted across studies and applied to logit(p_{pop}); and (iv) the hierarchical prior. As a sensitivity analysis, we evaluate an asymptotic-normal integrated MLE, E_{a~N(â,v̂)}[σ(η+a)], which is not a Bayesian posterior; main MLE results use the plug-in intercept. Platt used a 1e-6 ridge and slope/intercept bounds [0,10]/[−10,10]; MLE used a variance cap of 100. We record the proportions of MLE fits at the intercept bound, at the variance cap or with all-same labels. These baselines separate study-specific adaptation from simply having more labels.

### 2.7 Metrics and statistical analysis

The primary metrics are Brier score, negative log-likelihood (NLL), expected calibration error (ECE) with 10 equal-frequency bins, and study-level predictive-interval coverage. For predictions p_{i},

$$ Brier = (1/N)∑_{i=1}^{N}(p_{i}−y_{i})^{2},   NLL = −(1/N)∑_{i=1}^{N}[y_{i} log p_{i} + (1−y_{i}) log(1−p_{i})],   (7) $$

$$ ECE = ∑_{b=1}^{B}(n_{b}/N)|mean_{i∈b} p_{i} − mean_{i∈b} y_{i}|,   Cov = (1/|S|)∑_{s∈S}1{L_{s} ≤ ∑_{i∈s}y_{i} ≤ U_{s}},   (8) $$

where n_{b} is the number of peptides in bin b and [L_{s}, U_{s}] is the 95% interval from 2000 Monte Carlo draws. Coverage is marginal across studies, not conditional on a fixed study effect. Secondary metrics are AUC, average precision [49], calibration slope and within-study AUC.

Uncertainty is summarized by a study-cluster bootstrap (B=1000, seed 917) [50–52]: studies are resampled with replacement and a random split is drawn per study; paired differences use the same resamples. Paired comparisons are reported as 95% CIs; p-values, where shown, use the finite-sample (k+1)/(B+1) correction and are not interpreted as exact zeros. For the calibration budget, 200 random 50/50 splits are drawn per study; calibration sets are nested across m=1,2,5,10 and shared by the two backbones. Result files record the split SD; main tables report split means with study-bootstrap intervals.

For the temporal cohort, the ESM-mean HBM is trained only on studies published in or before the cutoff, with context categories, τ and early stopping taken from that historical training set; three seeds (917/1234/2026) are averaged and all future studies use p_{pop}. The same three seeds were averaged for the same-period external cohort and the Bcipep analyses. For Bcipep, the IEDB-trained model is applied to all citations as unseen studies; host and method map to the IEDB vocabulary, coverage uses citation groups, and the budget analysis is restricted to the 13 citations with n≥10 (9 with both labels) and is exploratory.

### 2.8 Simulation

To examine the mechanism, we simulated 60 studies with 50 peptides per study, 100 replicates, s_{ij} ~ N(0,1.5²), b_{s} ~ N(0,τ_{true}²) and y_{ij} ~ Bernoulli(σ(s_{ij}+b_{s})). The model prior was fixed at τ=1.5; the target τ_{true} was 0.5, 1.5 or 3.0. The fixed part s_{ij} was treated as known, so the simulation isolates the calibration layer. The calibration/evaluation split and the methods were the same as in the real-data analysis.

### 2.9 Implementation and reproducibility

All analyses use Python (NumPy, pandas, PyTorch, SciPy, scikit-learn); scripts, paths and reproduction commands are in the supplement. Splits, predictions and bootstrap outputs are saved. The main model is fitted end-to-end per outer fold; the calibration budget is inference-time adaptation on m labeled peptides disjoint from evaluation, not a second-stage model. Nested-OOF applies only to exploratory OOF-score branches.

## 3. Results

### 3.1 Study heterogeneity and the pooled–within-study gap

The audit motivates the calibration problem (Section 1): within-antigen AUC is modest (0.601 [0.565, 0.635]), while a meta-only model reaches pooled AUC 0.866 and 74.7% of studies are all-positive (Fig. S1; Table S20). Most of the pooled discrimination therefore reflects study composition. The P2 stress test makes the same point directly: the standard MLP drops to AUC 0.372 and Brier 0.510 on study-held-out folds, whereas the hierarchical model remains usable (Table S5; main model in Table 1). The external cohort has a positive rate of 52.3%, far from the 22.6% internal rate, so external Brier/ECE values are not directly comparable to internal values; within the external cohort, calibration and coverage are the relevant endpoints.

### 3.2 Main model performance

Table 1 reports the main comparison and Fig. 1 the pipeline. On P1, HAC-Net full has the best internal AUC (0.892) and Brier (0.110); ESM-mean HBM is weaker on these ranking metrics (AUC 0.850; Brier 0.130) but has coverage 0.905 and ECE 0.051. On P2, ESM-mean HBM has AUC 0.751, Brier 0.188, NLL 0.639 and coverage 0.923; HAC-Net full is similar (0.775/0.175; coverage 0.946), while no-context collapses (AUC 0.438). On the external cohort, ESM-mean HBM has the best overall coverage (0.924 vs 0.905) and higher n≥10 coverage (0.676 vs 0.634); both models' n≥10 coverage is much lower than their overall coverage, highlighting residual uncertainty in larger studies. Full HAC-Net has no external AUC or Brier advantage. Within-study AUC is 0.52–0.62 across the four main-table models, confirming weak peptide-intrinsic signal. A later-period validation is reported in Section 3.5 and a second-database validation in Section 3.6.

**Table 1.** Main results for the internal protocols (P1, P2) and the separate IEDB external cohort.

| Cohort | Model | AUC | Brier | NLL | ECE | Coverage |
|---|---|---:|---:|---:|---:|---:|
| P1 | **ESM-mean HBM** | 0.850 | 0.130 | 0.432 | 0.051 | 0.905 |
| P1 | HAC-Net full | 0.892 | 0.110 | 0.355 | 0.041 | 0.923 |
| P1 | HAC-Net no-context | 0.856 | 0.124 | 0.383 | 0.040 | 0.899 |
| P1 | HAC-Net no-RE | 0.854 | 0.126 | 0.419 | 0.057 | 0.845 |
| P2 | **ESM-mean HBM** | 0.751 | 0.188 | 0.639 | 0.163 | 0.923 |
| P2 | HAC-Net full | 0.775 | 0.175 | 0.585 | 0.156 | 0.946 |
| P2 | HAC-Net no-context | 0.438 | 0.277 | 0.777 | 0.288 | 0.919 |
| P2 | HAC-Net no-RE | 0.777 | 0.181 | 0.632 | 0.162 | 0.811 |
| External | **ESM-mean HBM** | 0.674 | 0.237 | 0.675 | 0.087 | 0.924 |
| External | HAC-Net full | 0.662 | 0.239 | 0.679 | 0.080 | 0.905 |
| External | HAC-Net no-context | 0.707 | 0.221 | 0.637 | 0.062 | 0.881 |
| External | HAC-Net no-RE | 0.662 | 0.249 | 0.718 | 0.114 | 0.802 |

*Notes.* P1 keeps antigen-family and near-duplicate components together; P2 also holds out studies. External: 6202 peptides / 328 unseen studies. Higher AUC and coverage, lower Brier/NLL/ECE are better. Full CIs and n≥10 coverage are in Table S2.

### 3.3 Calibration budget on the external IEDB cohort

With five calibration peptides per study on the external n≥20 cohort (45 studies, 5217 peptides), ESM-mean HBM improved Brier from 0.238 [0.174, 0.310] to 0.135 [0.093, 0.196] and coverage from 0.728 [0.600, 0.844] to 0.868 [0.778, 0.956]; ten peptides gave Brier 0.118 [0.076, 0.181] and coverage 0.909 [0.822, 0.978] (Fig. 2; Table S3). NLL fell from 0.681 to 0.427 (m=5) and 0.378 (m=10); ECE fell from 0.080 to 0.044 and 0.033. The HAC-Net full backbone showed the same curve (m=5 Brier 0.141, coverage 0.860; m=10 Brier 0.123, coverage 0.903). The n≥10 sensitivity cohort (71 studies, 5560 peptides) gave the same direction; the strict unseen study+family subset (31 studies, 3908 peptides, n≥20) gave ESM-mean HBM m=0 Brier 0.211/coverage 0.692, m=5 0.138/0.872 and m=10 0.125/0.922. The paired m=5 improvements for ESM-mean HBM were Brier −0.103 [−0.160, −0.049], coverage +0.140 [+0.022, +0.267] and macro |bias| −0.144 [−0.193, −0.095]. Mean interval width fell from 0.813 to 0.560 (m=5) and 0.457 (m=10).

### 3.4 Calibration-budget baselines

A global Platt calibrator was essentially flat (Fig. 3): coverage fell from 0.728 to 0.300 while Brier and NLL barely changed, because one map cannot represent study-specific base rates. Unpenalized plug-in study MLE was severely overconfident at m=1 (NLL 1.918, ECE 0.182) and stabilized at larger m, whereas the hierarchical prior was stable at m=1 and m=5 (Table 2). Paired hierarchical-minus-MLE differences at m≥5 were small and not significant (m=5 Brier +0.018 [−0.008,+0.039], NLL −0.110 [−0.411,+0.039]), but hierarchical intervals were less over-conservative (coverage −0.110 [−0.222,−0.022]). At m=1 the NLL difference was large (hierarchical minus MLE −1.346 [−2.991,−0.464]). The hierarchical model was clearly better than global Platt at m=5 (Brier −0.102 [−0.149,−0.030], NLL −0.239 [−0.348,−0.062], coverage +0.567 [+0.378,+0.711]).

We also evaluated an asymptotic-normal integrated MLE sensitivity (Tables S4e–S4g). At m=1 it reduced NLL from 1.918 to 0.479 and Brier from 0.198 to 0.153, but intervals were extremely wide (coverage 1.00, width 1.00); the intercept hit its numerical bound in all fits. At m=5 it had Brier 0.127 and NLL 0.421 versus 0.135 and 0.427 for the hierarchical model, while hierarchical intervals were narrower (0.560 vs 0.852) and less over-covering (0.867 vs 0.977). MLE failures were dominated by separation and boundary fits (Table S4f); these sensitivity results do not replace the plug-in MLE.

**Table 2.** Calibration-budget baselines for ESM-mean HBM on the external n≥20 cohort (45 studies, 5217 peptides; 200 splits).

| m | Hier Brier | MLE Brier | Global Brier | Hier NLL | MLE NLL | Global NLL | Hier cov | MLE cov | Global cov |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.238 | 0.238 | 0.238 | 0.681 | 0.681 | 0.681 | 0.728 | 0.728 | 0.728 |
| 1 | 0.193 | 0.198 | 0.240 | 0.572 | 1.918 | 0.674 | 0.772 | 1.000 | 0.307 |
| 2 | 0.167 | 0.148 | 0.238 | 0.509 | 1.080 | 0.670 | 0.803 | 0.990 | 0.303 |
| 5 | 0.135 | 0.117 | 0.237 | 0.427 | 0.537 | 0.666 | 0.867 | 0.977 | 0.300 |
| 10 | 0.118 | 0.108 | 0.236 | 0.378 | 0.401 | 0.665 | 0.910 | 0.971 | 0.301 |

*Notes.* Hierarchical = Gaussian study prior; MLE = unpenalized plug-in study intercept; Global = one global Platt calibrator. Coverage is study-level predictive-interval coverage (Monte Carlo). Point estimates are split means. Full CIs, integrated-MLE sensitivity, interval widths and paired differences vs study MLE are in Tables S4a–S4g; the other paired contrasts are in the result files. Coverage differs by ≤0.001 from Fig. 2 because the baseline and dedicated CI runs use independent RNG streams (Table S4c).

### 3.5 Temporal external validation

The historical-trained model transferred to the later-period cohort with usable ranking but sharply shifted absolute probabilities (Table 3; Fig. 4). AUC was 0.737 [0.503, 0.855], Brier 0.254, ECE 0.206 and coverage 0.876; n≥10 coverage was 0.636. The strict subset and full-trained descriptive model are in Table 3; the full-trained model had better calibration but similar or lower AUC with overlapping CIs. The future positive rate was 56.1% versus 20.0% in historical training, and mean predicted probability was 0.358 versus observed 0.561, so the temporal gap is mainly a prevalence/calibration shift rather than a collapse of ranking.

The calibration budget reproduced the same-period pattern. In the future n≥20 cohort (23 studies, 3858 peptides), five calibration peptides reduced Brier from 0.253 to 0.142, NLL from 0.776 to 0.452 and ECE from 0.202 to 0.084, and raised coverage from 0.731 to 0.782; ten peptides gave Brier 0.120, NLL 0.388, ECE 0.055 and coverage 0.831. Paired m=5 differences were Brier −0.111 [−0.219, −0.030], NLL −0.325 [−0.656, −0.097] and ECE −0.117 [−0.257, −0.010]; the coverage difference +0.050 [−0.087, +0.175] was not significant with 23 studies. Sensitivity analyses (n≥10, strict, 2018 cutoff) gave the same direction (Table S14). Plug-in study MLE was again unstable at m=1 (NLL 1.524 vs 0.630) and over-conservative in coverage (1.000 vs 0.747); global Platt coverage stayed near 0.23 even at m=10. At m=5 the hierarchical-minus-MLE Brier difference was not significant (+0.034 [−0.012, +0.079]). This is a separate later-period IEDB sample, not an independent database.

### 3.6 Bcipep external validation (second database)

To test transfer beyond IEDB, we applied the IEDB-trained ESM-mean HBM to Bcipep (Table 3; Fig. 5). It reached AUC 0.616 [0.457, 0.686], AP 0.844, Brier 0.229, NLL 0.661, ECE 0.216 and coverage 0.990 (n≥10 0.846); within-study AUC was 0.591. ESM-only MLP was much worse (AUC 0.521, NLL 1.164), but meta-only LR (0.637), standard MLP (0.632) and ESM+context without RE (0.617) were similar or better on pooled AUC; the main model is therefore not the best ranker on Bcipep. Calibration was shifted: mean predicted probability 0.584 versus observed 0.785, calibration slope 0.306. Bcipep's label is immunogenicity, not IEDB binding-assay positivity, and the positive rate is much higher (78.5% vs 22.6%).

The Bcipep calibration budget (13 citations with n≥10, 305 peptides; exploratory) moved in the same direction: five peptides reduced Brier from 0.272 to 0.188, NLL from 0.783 to 0.563 and ECE from 0.164 to 0.100, and raised coverage from 0.843 to 0.953. Paired m=5 differences were Brier −0.084 [−0.163, −0.030], ECE −0.064 [−0.186, −0.001] and coverage +0.110 [−0.077, +0.308] (not significant with 13 studies). At m=1 plug-in study MLE had NLL 2.755 vs 0.689; global Platt coverage stayed near 0.44; at m=5 the hierarchical-minus-MLE Brier difference was +0.009 [−0.023, +0.042] (not significant). Bcipep's citation groups are small and its label differs from IEDB, so this budget result is secondary to the IEDB cohorts.

**Table 3.** External validation: temporal IEDB sample (train ≤2015 / evaluate >2015; 3-seed ESM-mean HBM) and the independent Bcipep database.

| Cohort / model | AUC | Brier | NLL | ECE | Coverage | n≥10 coverage |
|---|---:|---:|---:|---:|---:|---:|
| Temporal >2015, historical-trained | 0.737 | 0.254 | 0.766 | 0.206 | 0.876 | 0.636 |
| Temporal >2015, strict | 0.772 | 0.215 | 0.657 | 0.141 | 0.886 | 0.667 |
| Temporal >2015, full-trained descriptive | 0.703 | 0.233 | 0.667 | 0.124 | 0.912 | 0.667 |
| Bcipep, **ESM-mean HBM** | 0.616 | 0.229 | 0.661 | 0.216 | 0.990 | 0.846 |
| Bcipep, ESM-only MLP | 0.521 | 0.410 | 1.164 | 0.433 | — | — |
| Bcipep, ESM+context no RE | 0.617 | 0.261 | 0.758 | 0.248 | — | — |
| Bcipep, standard MLP (ESM+context) | 0.632 | 0.216 | 0.693 | 0.180 | — | — |
| Bcipep, meta-only LR | 0.637 | 0.208 | 0.606 | 0.201 | — | — |

*Notes.* The full-trained temporal row is descriptive only; its training set includes later-period studies. Bcipep rows apply the IEDB-trained model. Full CIs are in Tables S11 and S15. The Bcipep budget (13 citations, n≥10) is exploratory.

### 3.7 Simulation

The simulation reproduced the real-data pattern (Fig. S2; Table S8). With τ_{true}=3.0 and model prior 1.5, no-budget coverage was 0.769; the hierarchical model reached 0.907 at m=5 and 0.950 at m=10, while global Platt stayed near 0.309. NLL at m=5 was 0.436 for the hierarchical model, 0.691 for study MLE and 0.639 for global Platt; Brier at m=5 was 0.141, 0.142 and 0.224, respectively. An asymptotic-normal integrated MLE sensitivity reduced the m=1 NLL from 2.63 to 0.58 but gave over-covering intervals (coverage 1.00). With correctly specified τ_{true}=1.5, the no-budget coverage was already 0.963; the hierarchical model improved Brier/NLL while the plug-in MLE remained badly calibrated at m=1. The simulation supports the interpretation that study labels, not merely more labels, are the active ingredient, and that the hierarchical prior matters most at very small budgets.

### 3.8 Prior-variance sensitivity

Prior variance is a bias–variance knob (Fig. S3; Table S7). At m=1, increasing τ from 1.44 to 2, 3, 5 improved ESM-mean HBM Brier (0.193→0.179→0.168→0.162) and coverage (0.773→0.901→0.962→0.991), but worsened ECE (0.051→0.060→0.077→0.090). At m=5, Brier improved (0.135→0.117) and coverage rose (0.868→0.974), with ECE similar (0.044→0.042). The training Laplace-EM estimate (τ≈1.44) prioritizes small-budget calibration stability over sharpness. We report this sensitivity and do not tune τ on the external labels; a cohort-level empirical-Bayes prior is left for future work.

### 3.9 Ablations and the role of context and study random effects

Removing assay context from HAC-Net is catastrophic on P2 (AUC 0.438) and leaves coverage high only because the intervals are wide; removing the study random effect reduces coverage from 0.923 to 0.845 on P1 and from 0.946 to 0.811 on P2, without a meaningful AUC improvement. On the external cohort, no-RE reduces coverage from 0.905 to 0.802. The full token-encoder model (HAC-Net full) improves internal ranking but shows no external AUC or Brier advantage over the simpler ESM-mean HBM; the no-context ablation has better external AUC/Brier (0.707/0.221 vs 0.674/0.237) but collapses on P2 (AUC 0.438) and has lower coverage. Thus the main gains come from the hierarchical study effect and context, not from a more complex token encoder. Full ablations are in Table S5 and Fig. S4.

### 3.10 Sequence-generalization external benchmarks

On the classic peptide benchmarks (BCPreds, Blind387 and Chen), all models were weak: AUC was 0.52–0.69, and the HAC-Net token encoder did not consistently improve over ESM-mean HBM (Table S6). These cohorts lack study/assay context, so they cannot validate the calibration-budget claim; they mainly show that current sequence-only generalization to classic epitope sets remains limited. We include them as a limitation/stress test rather than a primary result.

## 4. Discussion

### 4.1 Principal findings

The main finding is that under study shift, absolute probabilities and study-level coverage need study-specific labels. A global recalibrator cannot fix study-specific base rates: externally its coverage stayed near 0.30 even with ten labels per study. Five labeled peptides per study improved Brier from 0.238 to 0.135 and coverage from 0.728 to 0.868, consistently across two backbones, a strict subset, an n≥10 cohort, a simulation, a temporal cohort and Bcipep. Bcipep's different label, positive rate and small groups make that result supportive rather than primary; the main model was not its best ranker.

The second finding is nuanced: plug-in study MLE is unstable at m=1 (NLL 1.92 vs 0.57 with the hierarchical prior), but at m≥5 it is competitive on Brier. Integrating the MLE over its asymptotic variance removes much of the m=1 instability but yields wide, over-covering intervals. The hierarchical layer is therefore preferable when interval calibration matters, and we do not claim universal superiority at larger budgets.

The third finding concerns the model: frozen ESM-2 mean with assay context and a study random intercept is competitive with the token-encoder variant and has slightly higher point-estimate external coverage (0.924 vs 0.905; CIs overlap). The contribution is the calibration/evaluation framework, not a new sequence encoder.

### 4.2 Relationship to prior work

Our method is a mixed-effects model with an empirical-Bayes prior, which is not new in statistics [30–36]. The novelty is the problem framing and the calibration budget: quantifying how many study-specific labels are needed for calibrated probabilities and coverage under study shift, and evaluating this with a de-confounded protocol. Conformal methods offer distribution-free coverage under exchangeability [38–41]; our model-based intervals are complementary and tied to the study effect. Global post-hoc calibrators [19–22] assume exchangeability between calibration and deployment; our results show why this fails when the deployment unit is a new study. The layer is model-agnostic; broader model families remain future work.

### 4.3 Practical guidance

- **Report calibration and coverage, not only AUC.** Pooled AUC is dominated by study composition; Brier, NLL, ECE and coverage show whether probabilities are usable for a new study.
- **Plan a calibration budget.** About five labels per new study recovered most of the gain; ten gave further improvement but not nominal coverage. The budget follows from the desired coverage and label cost.
- **Use a hierarchical prior for small budgets.** It stabilizes m=1–2 and gives model-based intervals; with m≥5, a study-specific MLE is reasonable if Brier is the only target.
- **Do not use a single global calibrator for study-shifted deployment.** It cannot represent study-specific base rates.
- **Keep the backbone simple unless ranking is the primary target.** The full token encoder improved internal ranking but not external calibration/coverage.

### 4.4 Limitations

First, external and temporal evaluations are IEDB samples from the same database and curation pipeline; IEDB labels are binding-assay positivity, not in vivo immunogenicity. Bcipep adds an independent database, but it is a 2005 immunogenicity database with a different label, a higher positive rate and small citation groups; primary evidence remains IEDB. Second, internal P1/P2 use a single seed (917) while external, temporal and Bcipep use three seeds, so internal and external point estimates are not directly comparable. Third, labels are peptide-level majority votes over assays; assay-level heterogeneity is not modeled. Fourth, coverage at m=5 and m=10 remained below 95% (0.868 and 0.909 externally); in the temporal n≥20 cohort the coverage gain has a CI including zero. Fifth, τ is fixed from training; cohort-level priors are future work. Sixth, external AUC is modest (0.674 on IEDB and 0.616 on Bcipep); this is a calibration/reliability contribution, not a state-of-the-art predictor. Seventh, classic sequence-only benchmarks are weak and cannot validate study-level calibration without study metadata. Eighth, the budget is evaluated by repeated random splits. Ninth, the calibration-budget findings primarily apply to studies with sufficient peptide records for a disjoint calibration/evaluation split; the primary external budget cohort required at least 20 peptides per study, whereas the internal benchmark has a median of 2 peptides per study (Fig. S1). Their applicability to very small studies remains uncertain.

### 4.5 Future work

Future work includes a modern independent assay database with study metadata; a quantitative k/n budget; empirical-Bayes or heavy-tailed priors for the study effect; model-agnostic application with nested calibration; assay-level hierarchies; prospective evaluation; and active selection of calibration peptides to maximize information per label.

## 5. Conclusions

B-cell peptide assay models are usually evaluated by pooled ranking, but deployment to a new study requires calibrated absolute probabilities and empirically evaluated uncertainty. We introduced a model-agnostic hierarchical calibration layer and a calibration budget, and evaluated them with study-held-out splits, an external IEDB cohort, a later-period temporal IEDB cohort, an independent Bcipep database and study-level predictive-interval coverage. A few labeled peptides from a new study—about five—recovered most of the calibration and coverage, while a global calibrator failed and unpenalized plug-in study MLE was unstable at very small budgets; the direction was consistent in the temporal cohort and in the exploratory Bcipep analysis. The hierarchical study prior is most valuable when the budget is small; at larger budgets it is a stable but not universally superior alternative. We recommend reporting Brier, NLL, ECE and study-level predictive-interval coverage alongside AUC, and planning a calibration budget for any model intended for new studies.

## CRediT authorship contribution statement

Siyu Xiong: Conceptualization, Methodology, Software, Formal analysis, Data curation, Writing – original draft, Writing – review & editing.

## Declaration of Competing Interest

The author declares no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Data availability

The cleaned peptide-level datasets, study-level splits, final summary result tables, figure-generation scripts and analysis code generated in this study are available at https://github.com/GitHubXsYy/calibration-budget-bcell (release v1.1.0). The repository includes an MIT license and a CITATION.cff file. IEDB data are publicly available from the Immune Epitope Database (https://www.iedb.org); Bcipep is available from Zenodo (https://doi.org/10.5281/zenodo.20117401). Large ESM-2 embeddings and intermediate prediction files are not redistributed; the repository provides scripts and instructions to regenerate them.

## Ethics approval and consent to participate

This study used publicly available, de-identified data; no ethical approval or informed consent was required.

## Consent for publication

Not applicable.

## Appendix A. Supplementary data

Supplementary Tables S1–S20, Supplementary Figures S1–S4 and Supplementary Methods are provided in the separate supplement file. The supplement contains full confidence intervals, paired differences, sensitivity analyses, ablations, data-processing rules and reproduction commands.

## Declaration of generative AI and AI-assisted technologies in the writing process

During the preparation of this work the author used a DeepSeek coding assistant (DeepSeek Harness) to assist with code review, verification of the analysis pipeline, reference checking, manuscript formatting and language editing. The tool was not used to generate the research data or the primary analysis results. The author reviewed and edited all content, verified the reported results, and takes full responsibility for the content of the publication.

## Acknowledgments

The author thanks the research group for helpful discussions and feedback.

## References

1. Jespersen MC, Peters B, Nielsen M, Marcatili P. BepiPred-2.0: improving sequence-based B-cell epitope prediction using conformational epitopes. *Nucleic Acids Res.* 2017;45(W1):W24–W29.
2. Clifford JN, Høie MH, Deleuran S, et al. BepiPred-3.0: Improved B-cell epitope prediction using protein language models. *Protein Sci.* 2022;31(12):e4497.
3. Høie MH, Gade FS, Johansen JM, Würtzen C, Winther O, Nielsen M, Marcatili P. DiscoTope-3.0: improved B-cell epitope prediction using inverse folding latent representations. *Front Immunol.* 2024;15:1322712. doi:10.3389/fimmu.2024.1322712.
4. Liang JZ, Wang Y, Sun C, et al. B-EPIC: a transformer-based language model for decoding B cell immunodominance patterns. *Adv Sci (Weinh).* 2025;12(47):e08896. doi:10.1002/advs.202508896.
5. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Med.* 2019;17:230.
6. Steyerberg EW. *Clinical Prediction Models: A Practical Approach to Development, Validation, and Updating.* 2nd ed. Springer; 2019.
7. Ben-David S, Blitzer J, Crammer K, Kulesza A, Pereira F, Vaughan JW. A theory of learning from different domains. *Mach. Learn.* 2010;79:151–175.
8. Sugiyama M, Krauledat M, Müller KR. Direct importance estimation with model selection and its application to covariate shift adaptation. *NeurIPS.* 2007.
9. Ovadia Y, Fertig E, Ren J, et al. Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS.* 2019.
10. Quiñonero-Candela J, Sugiyama M, Schwaighofer A, Lawrence ND. *Dataset Shift in Machine Learning.* MIT Press; 2009.
11. Vita R, Blazeski A, Addy RS, et al. The Immune Epitope Database (IEDB): 2018 update. *Nucleic Acids Res.* 2019;47(D1):D339–D343. doi:10.1093/nar/gky1006.
12. Fleri W, Paul S, Dhanda SK, et al. The Immune Epitope Database and analysis resource in epitope discovery and synthetic vaccine design. *Front Immunol.* 2017;8:278.
13. Lin Z, Akin H, Rao R, et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science.* 2023;379(6637):1123–1130.
14. Elnaggar A, Heinzinger M, Dallago C, et al. ProtTrans: toward understanding the language of life through self-supervised learning. *IEEE Trans. Pattern Anal. Mach. Intell.* 2022;44(10):7112–7127.
15. Rives A, Meier J, Sercu T, et al. Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences. *PNAS.* 2021;118(15):e2016239118.
16. Leite LP, de Campos TE, Lobo FP, Campelo F. Phylogeny-informed transfer learning with protein language models for epitope prediction. *bioRxiv.* 2025. doi:10.1101/2025.04.17.649425.
17. Ibrahim MA, Zaib A, Asif T, et al. Computational identification of B- and T-cell epitopes: a unified task taxonomy and review of databases, datasets, predictive pipelines, and gaps. *Front Immunol.* 2026;17:1873135. doi:10.3389/fimmu.2026.1873135.
18. Gabellieri F, Singh A, Gupta S, Bensmail H, Castiglione F, Mall R. B-cell epitope prediction in the age of machine learning: advancements and challenges. *J Transl Med.* 2026;24(1):248. doi:10.1186/s12967-025-07673-y.
19. Platt JC. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: *Advances in Large Margin Classifiers.* MIT Press; 1999:61–74.
20. Zadrozny B, Elkan C. Transforming classifier scores into accurate multiclass probability estimates. In: *Proceedings of KDD.* 2002:694–699.
21. Niculescu-Mizil A, Caruana R. Predicting good probabilities with supervised learning. In: *ICML.* 2005:625–632.
22. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. In: *ICML.* 2017:1321–1330.
23. Kull M, Silva Filho T, Flach P. Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers. In: *AISTATS.* 2017:804–813.
24. Kuleshov V, Fenner N, Ermon S. Accurate uncertainties for deep learning using calibrated regression. In: *ICML.* 2018:2796–2804.
25. Brier GW. Verification of forecasts expressed in terms of probability. *Mon. Weather Rev.* 1950;78(1):1–3.
26. Hand DJ. Measuring classifier performance: a coherent alternative to the area under the ROC curve. *Mach. Learn.* 2009;77:103–123.
27. Naeini MP, Cooper GF, Hauskrecht M. Obtaining well calibrated probabilities using Bayesian binning. In: *AAAI.* 2015.
28. Nixon J, Dusenberry M, Zhang L, Jerfel G, Tran D. Measuring calibration in deep learning. In: *CVPR Workshops.* 2019.
29. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ.* 2024;385:e078378.
30. Gelman A, Hill J. *Data Analysis Using Regression and Multilevel/Hierarchical Models.* Cambridge University Press; 2007.
31. Bates D, Mächler M, Bolker B, Walker S. Fitting linear mixed-effects models using lme4. *J. Stat. Softw.* 2015;67(1):1–48.
32. Breslow NE, Clayton DG. Approximate inference in generalized linear mixed models. *J. Am. Stat. Assoc.* 1993;88(421):9–25.
33. Efron B, Morris C. Data analysis using Stein's estimator and its generalizations. *J. Am. Stat. Assoc.* 1975;70(350):311–319.
34. Rue H, Martino S, Chopin N. Approximate Bayesian inference for latent Gaussian models using integrated nested Laplace approximations. *J. R. Stat. Soc. B.* 2009;71(2):319–392.
35. MacKay DJC. *Information Theory, Inference, and Learning Algorithms.* Cambridge University Press; 2003.
36. Gelman A, Carlin JB, Stern HS, Dunson DB, Vehtari A, Rubin DB. *Bayesian Data Analysis.* 3rd ed. CRC Press; 2013.
37. Dempster AP, Laird NM, Rubin DB. Maximum likelihood from incomplete data via the EM algorithm. *J. R. Stat. Soc. B.* 1977;39(1):1–38.
38. Vovk V, Gammerman A, Shafer G. *Algorithmic Learning in a Random World.* Springer; 2005.
39. Angelopoulos AN, Bates S. A gentle introduction to conformal prediction and distribution-free uncertainty quantification. *arXiv:2107.07511.* 2021.
40. Tibshirani RJ, Foygel Barber R, Candès EJ, Ramdas A. Conformal prediction under covariate shift. In: *NeurIPS.* 2019.
41. Jin Y, Candès EJ. Model-free selective inference under covariate shift via weighted conformal p-values. *Biometrika.* 2026;113(1):asaf066. doi:10.1093/biomet/asaf066.
42. Boger RS, Chithrananda S, Angelopoulos AN, Yoon PH, Jordan MI, Doudna JA. Functional protein mining with conformal guarantees. *Nat Commun.* 2025;16:85. doi:10.1038/s41467-024-55676-y.
43. Bekov A, Bekzhanov T, Sadykov B. Calibrated abstention for reliable TCR–pMHC binding prediction under epitope shift. *arXiv:2604.13254.* 2026.
44. Recht B, Roelofs R, Schmidt L, Shankar V. Do ImageNet classifiers generalize to ImageNet? *ICML.* 2019.
45. Steyerberg EW, Vickers AJ, Cook NR, et al. Assessing the performance of prediction models: a framework for traditional and novel measures. *Epidemiology.* 2010;21(1):128–138.
46. Peters B, Sidney J, Bourne P, et al. The immune epitope database and analysis resource: from vision to blueprint. *PLoS Biol.* 2005;3(3):e91.
47. Dhanda SK, Mahajan S, Paul S, et al. IEDB-AR: immune epitope database—analysis resource in 2019. *Nucleic Acids Res.* 2019;47(W1):W502–W506.
48. Saha S, Bhasin M, Raghava GPS. Bcipep: a database of B-cell epitopes. *BMC Genomics.* 2005;6:79. doi:10.1186/1471-2164-6-79.
49. Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS One.* 2015;10(3):e0118432.
50. Efron B, Tibshirani RJ. *An Introduction to the Bootstrap.* Chapman & Hall; 1993.
51. Field CA, Welsh AH. Bootstrapping clustered data. *J. R. Stat. Soc. B.* 2007;69(3):369–390.
52. Cameron AC, Miller DL. A practitioner's guide to cluster-robust inference. *J. Hum. Resour.* 2015;50(2):317–372.

## Figure legends

**Fig. 1.** Study design, input branches, model logic and evaluation. (a) Data preprocessing from IEDB assay records to study-aware cohorts: sequence and label cleaning, majority-vote aggregation, duplicate and overlap audits, study grouping, and the P1, P2, same-period external, temporal and Bcipep cohorts. IEDB labels are binding-assay positivity; Bcipep labels are immunogenicity, a different endpoint from IEDB binding-assay positivity. (b) Three input branches (peptide sequence, structured assay-context metadata and study identity) are encoded separately. Stage 1 (feature fusion) combines the peptide score with the assay-context contribution into a study-invariant score; Stage 2 (hierarchical fusion) combines that score with the study-specific random intercept. The prior variance is estimated on training studies, and the intercept is updated with calibration labels at inference. The token-encoder variant is an ablation, not the main path. (c) Calibration budget: m labeled calibration peptides from a new study update the study effect (m = 0, 1, 2, 5, 10; m = 0 uses the prior and gives population-average probabilities); the inset shows the prior-to-posterior contraction as m grows. Comparison methods are external baselines, not model components: a global calibrator (no study-specific effect), unpenalized study MLE (unpooled study intercept), and the hierarchical layer (prior-shrunk intercept). The right panel summarizes the de-confounded evaluation protocol and metrics.

**Fig. 2.** External calibration-budget curves (n≥20: 45 studies, 5217 peptides; 200 random 50/50 splits; study-cluster bootstrap 95% bands). Panels show Brier, study-level predictive-interval coverage (Monte Carlo, 2000 draws), study-macro absolute bias and ECE as a function of the number of calibration peptides per study. Dotted lines are the n≥10 sensitivity cohort.

**Fig. 3.** Calibration-budget baselines for the external n≥20 cohort (45 studies, 5217 peptides): hierarchical prior vs unpenalized plug-in study MLE and a global Platt calibrator, for ESM-mean HBM and HAC-Net full. The m=0 point is the uncalibrated population-average baseline; NLL is shown on a log scale. Coverage is study-level predictive-interval coverage (Monte Carlo). HAC-Net full curves are shown for comparison; exact values are in the result files (Table 2 and Tables S4a–S4g).

**Fig. 4.** Temporal external validation (train ≤2015 / evaluate >2015; 3-seed ESM-mean HBM). (a) Study-level mean predicted p_{pop} versus observed positive rate in the future cohort; the dashed line is identity. (b) Brier and (c) study-level predictive-interval coverage as a function of the calibration budget m, with study-cluster bootstrap 95% bands (n≥20); the dashed red line is the 2018-cutoff sensitivity. (d) Brier and study-level predictive-interval coverage for the historical-trained, strict, descriptive full-trained and 2018-cutoff models. In (d) the 2018 bar is the main 2018 cohort (Brier 0.204, coverage 0.934); the red dashed line in (b)/(c) is the n≥20 2018 sensitivity (Brier 0.199, coverage 0.833; Table S14).

**Fig. 5.** Bcipep second-database external validation. (a) AUC with study-cluster bootstrap 95% CIs for the IEDB-trained main model and comparators. (b) Calibration of the main model (decile means; dashed line is identity). (c) Brier and (d) study-level predictive-interval coverage as a function of the Bcipep calibration budget (13 citations with n≥10); hierarchical prior, plug-in study MLE and global Platt are compared.
