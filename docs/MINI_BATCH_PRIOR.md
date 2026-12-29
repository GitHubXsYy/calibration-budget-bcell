# Mini-batch prior penalty / training-loss normalization check (2026-12-20)

Scope: main ESM-mean HBM training (`tools/w4_hier_model.py::train_additive`),
the token-encoder ablation (`tools/w4_hacnet_pilot.py`), and the quantitative
HBM trainer (`tools/w4_quant_hbm.py`).  This check was requested in
`PROGRESS.md` §9.40 and by the user on 2026-12-20.

## Code facts

- `w4_hier_model.py` L98: `nn.BCEWithLogitsLoss()` (default reduction = mean).
- L109–L111: one epoch is a random permutation of the inner-training rows
  `tri`, split into batches of `batch=256` (last batch can be smaller).
- L116: `loss = loss + 0.5 * (model.b.weight ** 2).sum() / (tau ** 2) / len(tri)`.
- `tri` is the inner training set after the 10%-component validation split;
  for the full peptide benchmark `N=22,336`, `N_tri ~ 20,868` (82 batches).
- The same `/len(training rows)` convention is used by
  `w4_hacnet_pilot.py` L200 (`/len(perm)`), `w4_bepic_calib.py` L97,
  `w4_hier_probe*.py`, and `w4_quant_hbm.py` L119 (`/len(yt)`).

## Derivation

For a full-data MAP objective with N observations one usually minimises

    J(b) = (1/N) * sum_i NLL_i + (1/N) * 0.5 * ||b||^2 / tau^2.

The per-batch stochastic objective used in the code is

    j_B(b) = (1/B) * sum_{i in batch} NLL_i + (1/N) * 0.5 * ||b||^2 / tau^2.

Because E[(1/B) sum_{i in batch} NLL_i] = (1/N) sum_i NLL_i, we have
E[j_B] = J.  Thus the prior term is **not** missing a factor of B: the
`/len(tri)` is the correct normalization for an average-NLL minibatch
objective.  If the prior had been divided by the batch size B instead, the
expected objective would have been

    (1/N) sum_i NLL_i + (1/B) * 0.5 * ||b||^2 / tau^2,

i.e. the prior would be over-weighted by N/B (~80x for batch 256 and
N_tri=20,868).  The current code therefore matches the intended MAP objective.

## Caveats that are documented rather than changed

1. The last batch has fewer than 256 rows; PyTorch still returns the mean over
   those rows.  With ~82 batches this is a small, fixed design effect and is the
   same convention used in standard minibatch training.
2. The prior sums over all study embeddings in `model.b.weight`, including
   studies absent from a given batch (and possibly absent from the inner
   training split after the component split).  That is the correct Gaussian
   prior; it does not depend on the batch composition.
3. AdamW has decoupled weight decay; the explicit prior term is an additional
   gradient-based penalty.  The default `weight_decay=1e-4` applies to all
   parameters (including embeddings) and is separate from the prior.  It is
   unchanged here.
4. Early stopping uses inner-validation AUC, not the penalized objective; this
   is a model-selection convention, not a loss-normalization error.

## Conclusion

No training-loss normalization bug was found.  The current `/len(tri)`
scaling is the correct MAP normalization for mean-NLL minibatches and is
consistent across all current trainers.  We did **not** silently reinterpret
all training results as affected; the training objectives and their scaling
are internally consistent.  This check does not change any main-model,
temporal, or Bcipep numbers.
