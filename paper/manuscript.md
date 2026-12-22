# Calibration budget: model-agnostic hierarchical calibration of B-cell peptide assay predictions under study shift

**Authors:** Siyu Xiong

**Affiliations:** Guangxi University, Nanning, China

**Corresponding author:** Siyu Xiong, Guangxi University, Nanning, China; email: [to be completed]

**Running title:** Calibration budget for B-cell peptide assay prediction

**Article type:** Original Research

**Target journal:** Journal of Biomedical Informatics

**Word count:** 5,996 (body, including the Statement of Significance; excluding abstract, references, tables and figure legends)

**Figures:** 5; **Tables:** 3; **Supplementary:** Supplementary Methods, Tables S1–S20, Figures S1–S4

<!-- pagebreak -->

## Abstract

**Objective.** B-cell peptide assay datasets pool studies with different hosts, assays and base rates. Pooled AUC can remain high while absolute probabilities and study-level intervals fail for a new study. We introduce a model-agnostic hierarchical calibration layer and a calibration budget: the number of labelled peptides from a new study needed for calibrated probabilities.

**Methods.** We combined a frozen ESM-2 mean representation with assay context and a study random intercept. The study intercept is updated with m labelled peptides from that study. We evaluated internal protocols (22,336 peptides, 679 studies), a separate Immune Epitope Database (IEDB) sample (6,202 peptides, 328 unseen studies), a later-period IEDB cohort (4,240 peptides, 137 unseen studies), and the independent Bcipep dataset (815 peptides, 289 citations; different immunogenicity endpoint). We used 200 random splits and a study-cluster bootstrap. Comparators were uncalibrated population-average probabilities, plug-in study MLE, and global Platt calibration.

**Results.** Externally, the ESM-mean hierarchical model achieved AUC 0.674, Brier 0.237, NLL 0.675, ECE 0.087 and study-level interval coverage 0.924 overall, 0.676 for studies with at least 10 peptides. Five calibration peptides per study reduced Brier to 0.135 and raised coverage to 0.868; ten gave 0.118 and 0.909, still below 95%. Global Platt coverage stayed near 0.30; plug-in study maximum likelihood had NLL 1.92 vs 0.57 for the hierarchical prior at m=1 and was competitive on Brier but worse on NLL/ECE at m≥5. Temporal and Bcipep cohorts replicated the direction (m=5 Brier 0.142 and 0.188; coverage 0.782 and 0.953).

**Conclusion.** Under study shift, calibration requires study-specific labels; global calibration is insufficient. Five labels per study recover most of the gain. The layer is model-agnostic; report Brier, NLL, ECE and coverage alongside AUC.

**Keywords:** B-cell epitope prediction; peptide assay positivity; probability calibration; hierarchical model; study heterogeneity; calibration budget

## 1. Introduction

Peptide-level B-cell epitope predictors are trained on binding-assay records aggregated from many laboratories. A dataset can combine enzyme-linked immunosorbent assays (ELISA), microarray assays and other binding readouts, performed in different host species, with different peptide lengths and very different positive rates. The resulting labels are useful, but they are not exchangeable samples from one population. Modern predictors based on protein language models and deep architectures improve pooled discrimination [1–4], yet their evaluation is usually dominated by a single question: how well does the model rank peptides when all studies are pooled?

This evaluation choice hides a second, more practical question. If a new study supplies peptides from a new antigen or a new assay, what is the probability that a particular peptide will be positive in that study, and how uncertain is that probability? A model can rank peptides well inside a study and still produce probabilities that are systematically too high or too low for another study, because the study's baseline response rate is an unobserved effect. The problem is not unique to epitope prediction: calibration is a known weak point of clinical prediction models [5,6], and dataset shift is a central concern for reliable machine learning [7–10]. In B-cell assay prediction, however, the shift is structured: studies, host species and assay methods are observed, but the study-specific baseline is not observed for a new study.

Our earlier audit of a large Immune Epitope Database (IEDB)-derived benchmark [11,12] made this concrete. Within antigen families, the frozen ESM-2 representation carried a real but modest signal (within-antigen AUC 0.601, 95% CI 0.565–0.635; 180 antigens). Adding antigen context improved within-antigen ranking by a small amount (AUC +0.045, 95% CI 0.006–0.085). In contrast, a model using only study metadata achieved a pooled AUC of 0.866, versus 0.722 for ESM alone; 74.7% of studies were all-positive and only about 1.2% of peptides appeared in more than one study. The pooled ranking is therefore dominated by study composition, not by peptide-intrinsic discrimination. These observations motivate a different target: calibrated absolute probabilities and empirically evaluated uncertainty under study shift.

We make four contributions. (i) We formulate a model-agnostic hierarchical calibration layer that separates a peptide score, assay context and a study random intercept, and we state the resulting identifiability problem for an unseen study. (ii) We introduce a calibration budget: given m labelled peptides from a new study, how well can the study intercept be recovered, and how many labels are needed? (iii) We define a de-confounded evaluation protocol based on study-held-out splits, unseen-study external validation and study-level predictive-interval coverage, with Brier, NLL, ECE and coverage as primary metrics. (iv) We evaluate the layer across two backbones, a strict unseen-study/family subset, a global-calibration baseline, an unpenalised study-MLE baseline, a controlled simulation, a later-period temporal cohort (train ≤2015 / evaluate >2015), and an independent second database (Bcipep). The main model is deliberately simple (frozen ESM-2 mean representation + assay context + study random intercept); a token-encoder variant is treated as an ablation.

**Table: Statement of Significance.**

| | |
|---|---|
| **Problem or Issue** | Peptide datasets mix studies with different hosts, assays and base rates. Pooled AUC can be high while absolute probabilities fail for a new study. |
| **What is Already Known** | Calibration and dataset shift are known failure modes. Mixed-effects models can represent study effects; global calibrators assume exchangeable data. |
| **What this Paper Adds** | We introduce a model-agnostic hierarchical calibration layer and a calibration budget: the number of labelled peptides from a new study needed for calibrated probabilities and coverage. Five labels per study recover most of the gain; a global Platt calibrator fails, and unpenalised plug-in study MLE is unstable at very small budgets. The pattern replicates in a later-period IEDB cohort and the independent Bcipep database. |
| **Who would benefit from the new knowledge in this paper** | Researchers and practitioners deploying these predictors to new studies, and reviewers evaluating models under study shift. |

## 2. Related work

**B-cell epitope prediction.** Sequence-based B-cell epitope prediction has moved from k-mer and physicochemical features to protein language models [13–15]. BepiPred-2.0 and BepiPred-3.0 [1,2] are widely used sequence-based baselines; BepiPred-3.0 uses ESM representations and a convolutional head. Structure-based methods such as DiscoTope-3.0 [3] and B-EPIC [4] exploit structural or language-model representations. Phylogeny-informed transfer learning has also been explored for epitope prediction [16]. Reviews emphasize the growth of data and models but also the difficulty of comparing predictors trained on overlapping IEDB records [17,18]. Our work does not aim to replace these predictors; it adds a calibration layer and an evaluation protocol that can be applied on top of their scores.

**Probability calibration.** Platt scaling, isotonic regression, beta calibration and temperature scaling are standard post-hoc calibrators [19–23]. They are usually fitted on a held-out set that is exchangeable with the test set. When studies differ, a single global map cannot remove study-specific shifts: the same peptide score can correspond to different absolute probabilities in different studies. Calibrated regression methods extend this idea to continuous outcomes [24]; here the target is a binary study-level probability. Proper scoring rules such as Brier score and log loss [25,26] and calibration diagnostics such as ECE [27,28] are well established; clinical prediction methodology also stresses calibration and reporting guidance [5,6,29]. Our calibration layer instead estimates a study-specific intercept with a hierarchical prior, so the calibration budget is a label-efficiency question rather than a global post-hoc fit.

**Hierarchical and empirical-Bayes models.** Mixed-effects logistic models with study random intercepts are a natural way to borrow strength across studies [30–32]. The Gaussian prior on the study intercept shrinks small studies and stabilises estimation when the likelihood is weak—an empirical-Bayes idea with a long history [33]. Laplace approximation and expectation–maximisation are standard computational tools for such models [34–37]. Our contribution is not the mixed-effects model itself, but the calibration-budget formulation, the identifiability argument for unseen studies and the evaluation protocol that makes the study effect visible.

**Uncertainty and coverage.** Conformal prediction provides distribution-free coverage under exchangeability [38,39]; extensions handle covariate shift by weighting [40,41]. Conformal methods have been used for protein mining [42] and for calibrated abstention in T-cell epitope prediction [43]. Here we use model-based study-level predictive intervals from the hierarchical model, because the object of interest is the count of positives in a new study and the study effect is explicitly modelled. The calibration budget asks how many labels are needed before those intervals become useful.

**Study shift and evaluation.** Dataset shift has been studied extensively in machine learning [7–10,44]. In biomedical prediction, calibration under shift is a recognised failure mode [9,45]. Our protocol follows the principle that validation units must match the deployment unit: when deploying to a new study, the validation split should hold out studies (and, as a sensitivity, antigen families), not individual peptides. The strict subset and the external cohort are designed around this principle.

## 3. Methods

### 3.1 Problem formulation and identifiability

Let peptide i belong to study s(i), with binary label y_i, peptide score s_i and assay context vector c_i. We model

logit P(y_i = 1) = s_i + g_γ(c_i) + b_{s(i)},   b_s ~ N(0, τ²),   (1)

where σ is the logistic function. The **study-invariant score** is η_i = s_i + g_γ(c_i). The **population-average probability** is

p_pop,i = E_{b~N(0,τ²)}[σ(η_i + b)],   (2)

and the **seen-study probability** is p_study,i = σ(η_i + b̂_{s}), where b̂_{s} is estimated from training data.

For an unseen study with no labels, the likelihood of the observed peptide scores and context does not depend on b_s; its posterior equals the prior. Consequently p_pop is identified under the model, but the study-specific probability and the study-level count interval depend on an unobserved b_s. If τ is non-zero, a new study can have a baseline far from the training average; a narrow interval based on η_i alone will under-cover, while a wide prior-predictive interval may be uninformative. Labelled peptides from the new study identify b_s. The calibration budget quantifies this trade-off. This is a simple but important point: reporting a pooled AUC is not enough when the deployment target is a new study with its own base rate.

### 3.2 Data and evaluation cohorts

The internal binary benchmark contains 22,336 unique peptides from 679 studies, derived from IEDB B-cell binding assays [11,46,47]. Labels are peptide-level majority votes over assays (ties discarded); assays are restricted to binding, peptides to 8–30 amino acids and standard amino acids. The IEDB endpoint is binding-assay positivity, not in vivo immunogenicity. Cleaning, near-duplicate and overlap rules are detailed in Supplementary Methods. Two 5-fold protocols were used: **P1**, which keeps antigen-family and near-duplicate components together (primary), and **P2**, which also keeps study components together (stress test). P2 tests the unseen-study regime.

The external cohort is a separate IEDB `bcell_search` sample (60 pages of 1,000 rows, seed 20261217). After the same cleaning and a strict overlap audit (exact peptide match, same-length Hamming near-duplicate, and any shared reference/study or antigen family), it contains 6,202 peptides from 328 studies not present in training (positive rate 52.3%). A stricter subset additionally removes all antigen families seen in training (4,590 peptides / 201 studies; 45.3% positive). The external cohort is a different sample from the same IEDB table, not a different database; it is a same-period sample. To probe temporal transfer, we built a **temporal external cohort** from IEDB reference publication years (the maximum year across a component's references). Training uses peptides from studies published in or before 2015 (12,139 peptides / 602 studies; positive rate 20.0%) and evaluation uses the subset of the clean external cohort published after 2015 (4,240 peptides / 137 unseen studies; positive rate 56.1%); the strict subset has 3,096 peptides / 88 studies. A 2018-cutoff sensitivity (train ≤2018: 14,708 / 649; external >2018: 2,811 / 121) is reported in the supplement. This is a separate later-period IEDB sample, not an independent database.

To add a genuinely independent second B-cell epitope database, we used the non-redundant release of **Bcipep** (Saha et al. [48]; Zenodo DOI 10.5281/zenodo.20117401). Starting from 1,230 unique sequences, we retained standard amino acids and 8–30 aa, then applied the same overlap audit against both the IEDB training set and the existing IEDB external cohort (exact matches, Hamming ≤2 at equal length, and containment in either direction). The clean benchmark contains **815 peptides from 289 citation-defined studies**: 640 positive (immunogenic or immunodominant) and 175 negative (null-immunogenic; positive rate 78.5%). Study is the Bcipep citation; host (`Model_studied`) and method (`Method`) were mapped into the IEDB context vocabulary. Bcipep is an independent 2005 curated database, but its label is immunogenicity (immunogenic/immunodominant vs null-immunogenic) rather than IEDB binding-assay positivity; the two are different endpoints. Its positive rate is much higher, and its citation groups are small (13 with n≥10, 7 with n≥20, and only 12 with both labels). These differences make the Bcipep calibration-budget analysis exploratory.

### 3.3 Hierarchical calibration layer

The layer takes any peptide score. In the main model (ESM-mean HBM, hierarchical Bayesian model), the score is obtained from a frozen ESM-2 650M representation [13] averaged over the real residues, followed by a 1280→256→1 MLP with ReLU and dropout 0.2. The context encoder is a linear map on top-10 host and method one-hot indicators (plus an "other" category) and log peptide length. The score and context are added as fixed effects, and the study random intercept is added as a latent effect. The model is fitted by maximum a posteriori with AdamW, batch size 256, learning rate 1e-3, weight decay 1e-4, 30 epochs and early stopping on an inner 10%-component validation AUC. The objective is the mean negative log-likelihood plus ∑_s b_s²/(2N_train τ²), with N_train the inner-training size and the same normalization at mini-batch level. The prior variance τ is estimated by one Laplace-EM update [37]:

v_s = (Σ_{i∈s} p_i(1−p_i) + τ^{−2})^{−1},   τ² ← (1/|S|) Σ_{s∈S}(b̂_{s}² + v_s),   (3)

clipped to [0.25, 5.0], after which the model is refitted. The population-average probability is computed with Gauss–Hermite quadrature. For each study, we draw b_s from its posterior (or N(0,τ²) for unseen studies), sample Bernoulli peptide outcomes, and take the 2.5th/97.5th empirical quantiles of the simulated positive count over 2,000 draws using the inverted CDF; width is (upper−lower)/n. The same definition is used for the main table, external evaluation and all calibration-budget tables. The token-encoder ablation (HAC-Net) applies the same layer to a token representation with mean pooling; the main model does not use the token encoder.

### 3.4 Calibration budget

Suppose a new study provides m labelled peptides C_s and the remaining peptides are unlabelled. With the fixed effects and τ estimated once from the training set and held fixed, the study intercept is updated by

p(b_s | C_s) ∝ N(b_s;0,τ²) ∏_{j∈C_s} σ(η_j+b_s)^{y_j}[1−σ(η_j+b_s)]^{1−y_j}.   (4)

We use a Gaussian posterior approximation (Laplace) or Gauss–Hermite quadrature. For an unlabelled peptide i in the same study, the calibrated probability is E_{b|C_s}[σ(η_i+b)]; the study-level interval is computed from the same posterior. The **calibration budget curve** repeats this for m=0,1,2,5,10. At m=0 the method reduces to p_pop. Calibration and evaluation peptides are disjoint, and the budget is measured within each study. This is an inference-time adaptation of the study intercept, not a second-stage model fitted on out-of-fold predictions.

### 3.5 Baselines and ablations

The main comparison rows are ESM-mean HBM (primary), HAC-Net full, HAC-Net no-context and HAC-Net no-RE. Supplementary rows include a standard MLP on concatenated ESM+context, ESM-only MLP, ESM+context without study random effect, study fixed effects, a meta-only logistic regression, HAC-Net without context and study effect, and HAC-Net with a length-only context. Calibration-budget baselines are: (i) uncalibrated p_pop; (ii) an unpenalised study intercept fitted on the same m peptides (study MLE), with point prediction p=σ(η+â); (iii) one global Platt calibrator (intercept and slope) fitted on all calibration peptides across studies and applied to logit(p_pop), with no study-specific adaptation; and (iv) the hierarchical prior (the proposed layer). As a sensitivity analysis, we evaluate an asymptotic-normal integrated MLE that integrates the point prediction over the Wald distribution N(â,v̂), E_{a~N(â,v̂)}[σ(η+a)]; it is not a Bayesian posterior, and the main MLE results use the plug-in intercept. Numerically, Platt used a 1e-6 ridge and slope/intercept bounds [0,10]/[−10,10], and MLE a variance cap of 100. We record the proportions of MLE fits at the intercept bound, at the variance cap or with all-same labels. These baselines separate the effect of study-specific adaptation from the effect of simply having more labelled peptides.

### 3.6 Metrics and statistical analysis

The primary metrics are Brier score, negative log-likelihood (NLL), expected calibration error (ECE) with 10 equal-frequency bins and study-level predictive-interval coverage (the proportion of studies whose observed positive count lies in the 95% interval, not per-peptide coverage). Secondary metrics are the area under the receiver operating characteristic curve (AUC), average precision [49], calibration slope and intercept, within-study AUC and macro-family AUC. NLL is included because it exposes overconfident extreme predictions that Brier can hide under study heterogeneity. Uncertainty is summarized by a study-cluster bootstrap (B=1000, seed 917) [50–52]: studies are resampled with replacement and a random split is drawn per study, and paired differences use the same resamples. The resampling unit is the study cluster. Paired comparisons are reported as 95% CIs; p-values, where shown, use the finite-sample (k+1)/(B+1) correction and are not interpreted as exact zeros. Coverage is empirical marginal coverage across studies, not conditional on a fixed study effect; its uncertainty is summarized by this study-cluster bootstrap, not by a peptide-level binomial CI. For the calibration budget, 200 random 50/50 splits are drawn per study; calibration sets are nested across m=1,2,5,10 and shared by the two backbones. We report both the split SD and the study-bootstrap CI.

For the temporal cohort, the ESM-mean HBM is trained only on studies published in or before the cutoff, with context categories, τ and early stopping taken from that historical training set; three seeds (917/1234/2026) are averaged and all future studies use p_pop. The same study-cluster bootstrap and calibration-budget design are used. For Bcipep, the full IEDB-trained model is applied to all citations as unseen studies; host and method are mapped into the IEDB context vocabulary, study-level coverage uses citation groups, and the calibration-budget analysis is restricted to the 13 citations with n≥10 (9 with both labels) and is reported as exploratory.

### 3.7 Simulation

To examine the mechanism, we simulated 60 studies with 50 peptides per study, 100 replicates, s_ij ~ N(0,1.5²), b_s ~ N(0,τ_true²) and y_ij ~ Bernoulli(σ(s_ij+b_s)). The model prior was fixed at τ=1.5; the target τ_true was 0.5, 1.5 or 3.0. The fixed part s_ij was treated as known, so the simulation isolates the calibration layer. The calibration/evaluation split and the methods were the same as in the real-data analysis.

### 3.8 Implementation and reproducibility

All analyses use Python (NumPy, pandas, PyTorch, SciPy, scikit-learn); scripts, paths and reproduction commands are in the supplement. Splits, predictions and bootstrap outputs are saved. The main model is fitted end-to-end per outer fold; the calibration budget is inference-time adaptation on m labelled peptides disjoint from evaluation, not a second-stage model. Nested-OOF applies only to exploratory OOF-score branches.

## 4. Results

### 4.1 Study heterogeneity and the pooled–within-study gap

The audit motivates the calibration problem (Section 1): within-antigen AUC is modest (0.601 [0.565, 0.635]), while a meta-only model reaches pooled AUC 0.866 and 74.7% of studies are all-positive (Figure S1; Table S20). Most of the pooled discrimination therefore reflects study composition. The P2 stress test makes the same point causally: the standard MLP drops to AUC 0.372 and Brier 0.510 on study-held-out folds, whereas the hierarchical model remains usable (Table 1). The external cohort has a positive rate of 52.3%, far from the 22.6% internal rate, so external Brier/ECE values are not directly comparable to internal values; within the external cohort, calibration and coverage are the relevant endpoints.

### 4.2 Main model performance

Table 1 reports the main comparison; Figure 1 summarises the model framework. On P1, HAC-Net full has the best internal AUC (0.892) and Brier (0.110); ESM-mean HBM is lower on those ranking metrics (AUC 0.850, Brier 0.130) but has good coverage (0.905) and ECE (0.051). On P2 (study-held-out stress test), ESM-mean HBM has AUC 0.751, Brier 0.188, NLL 0.639 and coverage 0.923; HAC-Net full is similar on AUC/Brier (0.775/0.175) and coverage (0.946), while no-context collapses (AUC 0.438). On the external cohort, ESM-mean HBM has the best coverage (0.924 vs 0.905 for HAC-Net full); coverage was lower among studies with at least 10 evaluation peptides (0.676 vs 0.634), highlighting residual uncertainty in larger studies. Full HAC-Net has no external AUC or Brier advantage. Within-study AUC is only 0.52–0.62 across models, confirming the weak peptide-intrinsic signal. A separate later-period temporal validation is reported in Section 4.5 and a second-database validation in Section 4.6.

**Table 1.** Main results for the internal protocols (P1, P2) and the separate IEDB external cohort. P1 keeps antigen-family and near-duplicate components together; P2 also holds out studies. External: 6,202 peptides / 328 unseen studies. Higher AUC and coverage, lower Brier/NLL/ECE are better. Full CIs and n≥10 coverage are in Table S2.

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

### 4.3 Calibration budget on the external IEDB cohort

With five calibration peptides per study on the external n≥20 cohort (45 studies, 5,217 peptides), ESM-mean HBM improved Brier from 0.238 [0.174, 0.310] to 0.135 [0.093, 0.196] and coverage from 0.728 [0.600, 0.844] to 0.868 [0.778, 0.956]; ten peptides gave Brier 0.118 [0.076, 0.181] and coverage 0.909 [0.822, 0.978] (Figure 2; Table S3). NLL fell from 0.681 to 0.427 (m=5) and 0.378 (m=10); ECE fell from 0.080 to 0.044 and 0.033. The HAC-Net full backbone showed the same curve (m=5 Brier 0.141, coverage 0.860; m=10 Brier 0.123, coverage 0.903). The n≥10 sensitivity cohort (71 studies, 5,560 peptides) gave the same direction; the strict unseen study+family subset (31 studies, 3,908 peptides) gave ESM-mean HBM m=0 Brier 0.211/coverage 0.692, m=5 0.138/0.872 and m=10 0.125/0.922. The paired m=5 improvements for ESM-mean HBM were Brier −0.103 [−0.160, −0.049], coverage +0.140 [+0.022, +0.267] and macro |bias| −0.144 [−0.193, −0.095]. Mean interval width fell from 0.813 to 0.560 (m=5) and 0.457 (m=10).

### 4.4 Calibration-budget baselines

A global Platt calibrator was essentially flat (Figure 3): its coverage fell from 0.728 to 0.300 while Brier and NLL barely changed, because a single global map cannot represent study-specific base rates. Unpenalised plug-in study MLE was severely overconfident at m=1 (NLL 1.918, ECE 0.182) and stabilised at larger m (Table 2). The hierarchical prior was stable at m=1 and m=5 (Table 2). Paired differences between the hierarchical model and plug-in MLE at m≥5 were small for Brier and NLL and not statistically significant (m=5 Brier +0.018 [−0.008,+0.039], NLL −0.110 [−0.411,+0.039]), but the hierarchical intervals were less over-conservative (coverage difference −0.110 [−0.222,−0.022]). At m=1, the NLL difference was large and significant (hierarchical minus MLE −1.346 [−2.991,−0.464]). The hierarchical model was clearly better than global Platt at m=5 (Brier −0.102 [−0.149,−0.030], NLL −0.239 [−0.348,−0.062], coverage +0.567 [+0.378,+0.711]).

Because the study-MLE baseline is plug-in, we also evaluated an asymptotic-normal integrated MLE sensitivity (Tables S4e–S4g). At m=1, it reduced NLL from 1.918 to 0.479 and Brier from 0.198 to 0.153, but intervals were extremely wide (coverage 1.00, width 1.00); the intercept hit its numerical bound in all fits. At m=5, it had Brier 0.127 and NLL 0.421 versus 0.135 and 0.427 for the hierarchical model, while hierarchical intervals were narrower (0.560 vs 0.852) and less over-covering (0.867 vs 0.977). MLE failures were dominated by separation and boundary fits (Table S4f). These sensitivity results do not replace the plug-in MLE in Table 2.

**Table 2.** Calibration-budget baselines for ESM-mean HBM on the external n≥20 cohort (45 studies, 5,217 peptides; 200 splits). Hierarchical = Gaussian study prior; MLE = unpenalised plug-in study intercept; Global = one global Platt calibrator. Coverage is study-level predictive-interval coverage (Monte Carlo). Point estimates are split means. Full CIs, integrated-MLE sensitivity, interval widths and paired differences are in Tables S4a–S4g.

| m | Hier Brier | MLE Brier | Global Brier | Hier NLL | MLE NLL | Global NLL | Hier cov | MLE cov | Global cov |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.238 | 0.238 | 0.238 | 0.681 | 0.681 | 0.681 | 0.728 | 0.728 | 0.728 |
| 1 | 0.193 | 0.198 | 0.240 | 0.572 | 1.918 | 0.674 | 0.772 | 1.000 | 0.307 |
| 2 | 0.167 | 0.148 | 0.238 | 0.509 | 1.080 | 0.670 | 0.803 | 0.990 | 0.303 |
| 5 | 0.135 | 0.117 | 0.237 | 0.427 | 0.537 | 0.666 | 0.867 | 0.977 | 0.300 |
| 10 | 0.118 | 0.108 | 0.236 | 0.378 | 0.401 | 0.665 | 0.910 | 0.971 | 0.301 |

### 4.5 Temporal external validation

The historical-trained model transferred to the later-period cohort with usable ranking but clearly shifted absolute probabilities (Table 3; Figure 4). AUC was 0.737 [0.503, 0.855], Brier 0.254, ECE 0.206 and study-level coverage 0.876; coverage for studies with n≥10 was only 0.636. The strict subset and the descriptive full-trained model are in Table 3; the full-trained model had better calibration but similar or lower AUC with overlapping CIs. The future cohort's positive rate was 56.1% versus 20.0% in historical training, and the mean predicted probability was 0.358 versus an observed 0.561. The temporal gap is therefore mainly a prevalence/calibration shift rather than a collapse of ranking signal.

The calibration budget reproduced the same-period pattern. In the future n≥20 cohort (23 studies, 3,858 peptides), five calibration peptides reduced Brier from 0.253 to 0.142, NLL from 0.776 to 0.452 and ECE from 0.202 to 0.084, and raised coverage from 0.731 to 0.782; ten peptides gave Brier 0.120, NLL 0.388, ECE 0.055 and coverage 0.831. Paired differences at m=5 were Brier −0.111 [−0.219, −0.030], NLL −0.325 [−0.656, −0.097] and ECE −0.117 [−0.257, −0.010]; the coverage difference +0.050 [−0.087, +0.175] was not statistically significant with 23 studies. Sensitivity analyses (n≥10, strict, 2018 cutoff) gave the same direction (Table S14). Unpenalised plug-in study MLE was again unstable at m=1 (NLL 1.524 vs 0.630 for the hierarchical prior) and over-conservative in coverage (1.000 vs 0.747); global Platt coverage stayed near 0.23 even at m=10. At m=5 the hierarchical-minus-MLE Brier difference was not significant (+0.034 [−0.012, +0.079]), matching the same-period external analysis. This is a separate later-period IEDB sample, not an independent database.

### 4.6 Bcipep external validation (second database)

To test transfer beyond IEDB, we applied the IEDB-trained ESM-mean HBM to the Bcipep database (Table 3; Figure 5). The model reached AUC 0.616 [0.457, 0.686], AP 0.844, Brier 0.229, NLL 0.661, ECE 0.216 and study-level coverage 0.990 (n≥10 coverage 0.846); within-study AUC was 0.591. ESM-only MLP was much worse (AUC 0.521, NLL 1.164), showing that the context/study-aware layer matters, but meta-only LR (AUC 0.637), standard MLP (0.632) and ESM+context without RE (0.617) were similar or slightly better on pooled AUC. The main model is therefore not the best ranker on Bcipep; the calibration-budget protocol is the contribution. Calibration was shifted: the mean predicted probability was 0.584 versus an observed 0.785, and the calibration slope was 0.306. Bcipep's label is immunogenicity (immunogenic/immunodominant vs null-immunogenic), not IEDB binding-assay positivity, and its positive rate is much higher (78.5% vs 22.6%).

The Bcipep calibration budget (13 citations with n≥10, 305 peptides; exploratory) moved in the same direction: five calibration peptides reduced Brier from 0.272 to 0.188, NLL from 0.783 to 0.563 and ECE from 0.164 to 0.100, and raised coverage from 0.843 to 0.953. Paired m=5 differences were Brier −0.084 [−0.163, −0.030], ECE −0.064 [−0.186, −0.001] and coverage +0.110 [−0.077, +0.308] (not significant with 13 studies). The baseline pattern replicated: at m=1 plug-in study MLE had NLL 2.755 vs 0.689 for the hierarchical prior; global Platt coverage stayed near 0.44 even at m=5; and at m=5 the hierarchical-minus-MLE Brier difference was +0.009 [−0.023, +0.042] (not significant). Bcipep's citation groups are small and its label definition differs from IEDB, so this budget result is secondary to the IEDB cohorts.

**Table 3.** External validation: temporal IEDB sample (train ≤2015 / evaluate >2015; 3-seed ESM-mean HBM) and the independent Bcipep database. The full-trained temporal row is descriptive only; its training set includes later-period studies. Bcipep rows apply the IEDB-trained model. Full CIs are in Tables S11 and S15. The Bcipep budget (13 citations, n≥10) is exploratory.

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

### 4.7 Simulation

The simulation reproduced the real-data pattern (Figure S2; Table S8). With τ_true=3.0 and model prior 1.5, no-budget coverage was 0.769; the hierarchical model reached 0.907 at m=5 and 0.950 at m=10, while global Platt stayed near 0.309. NLL at m=5 was 0.436 for the hierarchical model, 0.691 for study MLE and 0.639 for global Platt; Brier at m=5 was 0.141, 0.142 and 0.224, respectively. An asymptotic-normal integrated MLE sensitivity reduced the m=1 NLL from 2.63 to 0.58 but gave over-covering intervals (coverage 1.00). With correctly specified τ_true=1.5, the no-budget coverage was already 0.963; the hierarchical model improved Brier/NLL while the plug-in MLE remained badly calibrated at m=1. The simulation supports the interpretation that study labels, not merely more labels, are the active ingredient, and that the hierarchical prior matters most at very small budgets.

### 4.8 Prior-variance sensitivity

Prior variance is a bias–variance knob (Figure S3; Table S7). At m=1, increasing τ from 1.44 to 2, 3, 5 improved ESM-mean HBM Brier (0.193→0.179→0.168→0.162) and coverage (0.773→0.901→0.962→0.991), but worsened ECE (0.051→0.060→0.077→0.090). At m=5, Brier improved (0.135→0.117) and coverage rose (0.868→0.974), with ECE similar (0.044→0.042). The training Laplace-EM estimate (τ≈1.44) is therefore conservative: it prioritises small-budget calibration stability over sharpness. We report this sensitivity and do not tune τ on the external labels; a cohort-level empirical-Bayes prior is left for future work.

### 4.9 Ablations and the role of context and study random effects

Removing assay context from HAC-Net is catastrophic on P2 (AUC 0.438) and leaves coverage high only because the intervals are wide; removing the study random effect reduces coverage from 0.923 to 0.845 on P1 and from 0.946 to 0.811 on P2, without improving AUC. On the external cohort, no-RE reduces coverage from 0.905 to 0.802. The token encoder improves internal ranking but shows no external AUC or Brier advantage over the simpler ESM-mean HBM. Thus the main gains come from the hierarchical study effect and context, not from a more complex token encoder. Full ablations are in Table S5 and Figure S4.

### 4.10 Sequence-generalization external benchmarks

On the classic peptide benchmarks (BCPreds, Blind387 and Chen), all models were weak: AUC was 0.52–0.69, and the HAC-Net token encoder did not consistently improve over ESM-mean HBM (Table S6). These cohorts lack study/assay context, so they cannot validate the calibration-budget claim; they mainly show that current sequence-only generalization to classic epitope sets remains limited. We include them as a limitation/stress test rather than a primary result.

## 5. Discussion

### 5.1 Principal findings

The main finding is that, under study shift, absolute probabilities and study-level coverage need study-specific labels. A global recalibrator cannot fix study-specific base rates: externally its coverage stayed near 0.30 even with ten labels per study. Five labelled peptides per study improved Brier from 0.238 to 0.135 and coverage from 0.728 to 0.868, with consistent direction across two backbones, a strict subset, an n≥10 cohort, a simulation, a later-period temporal cohort and the independent Bcipep database. Bcipep's different label, positive rate and small citation groups make that result supportive rather than primary; the main model was not its best pooled ranker.

The second finding is a nuance: the plug-in study MLE is unstable at m=1 (NLL 1.92 vs 0.57 with the hierarchical prior), but at m≥5 it is a competitive alternative on Brier. Integrating the MLE over its asymptotic variance removes much of the m=1 point-score instability but yields very wide, over-covering intervals. The hierarchical layer therefore remains preferable when interval calibration matters, and we do not claim universal superiority at larger budgets.

The third finding is about the model itself. The frozen ESM-2 mean representation with assay context and a study random intercept is competitive with a token-encoder variant on the external cohort and has slightly higher point-estimate external coverage (0.924 vs 0.905; CIs overlap). The paper's contribution is the calibration/evaluation framework, not a new sequence encoder.

### 5.2 Relationship to prior work

Our method is a mixed-effects model with an empirical-Bayes prior, which is not new in statistics [30–36]. The novelty is the problem framing and the calibration budget: quantifying how many study-specific labels are needed for calibrated probabilities and study-level coverage under study shift, and evaluating this with a de-confounded protocol. Conformal methods offer distribution-free coverage under exchangeability [38–41]; our model-based intervals are complementary and are directly tied to the study effect. Global post-hoc calibrators [19–22] address a different problem: they assume exchangeability between calibration and deployment. Our results show why that assumption fails when the deployment unit is a new study. The calibration layer is model-agnostic in formulation, but the empirical evidence here comes from two ESM-derived peptide backbones; broader model families remain future work.

### 5.3 Practical guidance

- **Report calibration and coverage, not only AUC.** Pooled AUC can be dominated by study composition; Brier, NLL, ECE and study-level coverage reveal whether probabilities are usable for a new study.
- **Plan a calibration budget.** About five labelled peptides per new study recovered most of the calibration/coverage gain; ten gave further improvement but not nominal coverage. The budget can be chosen from the desired coverage/calibration and the cost of labels.
- **Use a hierarchical prior for small budgets.** The Gaussian study prior stabilises m=1–2 and yields model-based predictive intervals with empirically evaluated coverage; with m≥5, a simple study-specific MLE is a reasonable alternative if Brier is the only target.
- **Do not use a single global calibrator for study-shifted deployment.** It cannot represent study-specific base rates.
- **Keep the backbone simple unless ranking is the primary target.** The token encoder improved internal ranking but did not improve external calibration/coverage.

### 5.4 Limitations

First, the main external and temporal evaluations are separate same-period and later-period IEDB samples from the same database and curation pipeline; IEDB labels are binding-assay positivity, not in vivo immunogenicity. The Bcipep validation adds an independent second database, but Bcipep is a 2005 curated immunogenicity database with a different label definition, a much higher positive rate and small citation-level groups; the primary calibration-budget evidence therefore remains the IEDB cohorts. Second, the internal P1/P2 main model is a single seed (917), while the external, temporal and Bcipep results use a three-seed ensemble, so internal and external point estimates are not directly comparable. Third, labels are peptide-level majority votes over assays; assay-level heterogeneity within a study is not modelled. Fourth, empirical coverage at m=5 and m=10 remained below the nominal 95% (0.868 and 0.909 externally), and larger studies had lower coverage; the calibration budget closes much but not all of the gap, and in the temporal n≥20 cohort the primary coverage gain has a CI that includes zero. Fifth, the prior variance is fixed from training; the sensitivity analysis shows the bias–variance trade-off, and a cohort-level empirical-Bayes τ may be preferable in future work. Sixth, the external AUC is modest (0.674 on IEDB external and 0.616 on Bcipep); the paper should be read as a calibration/reliability contribution, not a state-of-the-art predictor. On Bcipep the main model is not the best pooled ranker. Seventh, classic sequence-only peptide benchmarks show weak generalization; study-level calibration cannot be validated on cohorts without study/assay metadata. Eighth, the calibration budget is evaluated by repeated random splits, not by a prospective deployment. These statistical calibration results do not establish clinical, vaccine-development or experimental-success utility.

### 5.5 Future work

Future work includes: (i) a modern independent assay database with study/assay metadata; (ii) calibration-budget evaluation on the quantitative k/n benchmark with proper interval calibration; (iii) empirical-Bayes or heavy-tailed priors for the study effect; (iv) model-agnostic application to published predictors with proper nested calibration; (v) assay-level rather than peptide-level hierarchies; (vi) prospective evaluation in a vaccine or antibody-discovery pipeline; and (vii) active selection of calibration peptides to maximise information per label.

## 6. Conclusion

B-cell peptide assay models are usually evaluated by pooled ranking, but deployment to a new study requires calibrated absolute probabilities and empirically evaluated uncertainty. We introduced a model-agnostic hierarchical calibration layer and a calibration budget, and evaluated them with study-held-out splits, an external IEDB cohort, a later-period temporal IEDB cohort, an independent Bcipep database and study-level predictive-interval coverage. A few labelled peptides from a new study—about five—recovered most of the calibration and coverage, while a global calibrator failed and unpenalised plug-in study MLE was unstable at very small budgets; the same pattern replicated in the temporal cohort and in Bcipep. The hierarchical study prior is most valuable when the budget is small; at larger budgets it is a stable but not universally superior alternative. We recommend reporting Brier, NLL, ECE and study-level predictive-interval coverage alongside AUC, and planning a calibration budget for any model intended for new studies.

## Declarations

**Ethics approval and consent to participate.** This study used publicly available, de-identified data; no ethical approval or informed consent was required.

**Consent for publication.** Not applicable.

**CRediT authorship contribution statement.** Siyu Xiong: Conceptualization, Methodology, Software, Formal analysis, Data curation, Writing – original draft, Writing – review & editing.

**Declaration of competing interest.** The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

**Funding.** This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

**Data and code availability.** The cleaned peptide-level datasets, study-level splits, final summary result tables, figure-generation scripts and analysis code generated in this study are available at https://github.com/GitHubXsYy/calibration-budget-bcell (release v1.0.0). The repository includes an MIT license and a CITATION.cff file. IEDB data are publicly available from the Immune Epitope Database (https://www.iedb.org); Bcipep is available from Zenodo (https://doi.org/10.5281/zenodo.20117401). Large ESM-2 embeddings and intermediate prediction files are not redistributed; the repository provides scripts and instructions to regenerate them.

**Acknowledgments.** The author thanks the research group for helpful discussions and feedback.

**Supplementary material.** Supplementary Tables S1–S20, Supplementary Figures S1–S4 and Supplementary Methods are provided in separate files. The supplement contains full confidence intervals, paired differences, sensitivity analyses, ablations, data-processing rules and reproduction commands.

**Declaration of generative AI and AI-assisted technologies in the writing process.** During the preparation of this work the author used a DeepSeek coding assistant (DeepSeek Harness) to assist with code review, verification of the analysis pipeline, reference checking, manuscript formatting and language editing. The tool was not used to generate the research data or the primary analysis results. The author reviewed and edited all content, verified the reported results, and takes full responsibility for the content of the publication.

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

**Figure 1.** Model framework. (a) Overall structure: frozen ESM-2 mean representation + assay context + study random intercept; (b) main backbone (frozen ESM-2 mean → MLP) with the HAC-Net token encoder shown as an optional ablation branch; (c) model-agnostic hierarchical calibration layer with the study random intercept and calibration budget. The main model uses only the ESM-mean path.

**Figure 2.** External calibration-budget curves (n≥20: 45 studies, 5,217 peptides; 200 random 50/50 splits; study-cluster bootstrap 95% bands). Panels show Brier, study-level predictive-interval coverage (Monte Carlo, 2,000 draws), study-macro absolute bias and ECE as a function of the number of calibration peptides per study. Dotted lines are the n≥10 sensitivity cohort.

**Figure 3.** Calibration-budget baselines: hierarchical prior vs unpenalised plug-in study MLE and a global Platt calibrator, for ESM-mean HBM and HAC-Net full. The m=0 point is the uncalibrated population-average baseline; NLL is shown on a log scale. Coverage is study-level predictive-interval coverage (Monte Carlo).

**Figure 4.** Temporal external validation (train ≤2015 / evaluate >2015; 3-seed ESM-mean HBM). (a) Study-level mean predicted p_pop versus observed positive rate in the future cohort; the dashed line is identity. (b) Brier and (c) study-level predictive-interval coverage as a function of the calibration budget m, with study-cluster bootstrap 95% bands (n≥20); the dashed red line is the 2018-cutoff sensitivity. (d) Brier and study-level predictive-interval coverage for the historical-trained, strict, descriptive full-trained and 2018-cutoff models.

**Figure 5.** Bcipep second-database external validation. (a) AUC with study-cluster bootstrap 95% CIs for the IEDB-trained main model and comparators. (b) Calibration of the main model (decile means; dashed line is identity). (c) Brier and (d) study-level predictive-interval coverage as a function of the Bcipep calibration budget (13 citations with n≥10); hierarchical prior, plug-in study MLE and global Platt are compared.
