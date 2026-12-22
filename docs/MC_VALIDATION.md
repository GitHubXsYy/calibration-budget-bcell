# Calibration-budget Monte Carlo coverage validation after the inverted-CDF change (2026-12-21)

This report updates the 2026-12-20 validation (`W4_CALIB_MC_VALIDATION_2026-12-20.md`)
after the final discrete-count quantile rule was changed to the inverted
empirical CDF (`numpy.quantile(..., method='inverted_cdf')`).

## Implementation self-checks (passed)

1. `coverage_normal()` still equals the inline pre-change formula for random
   inputs and three `(mu, var)` settings, including `var=0`.
2. For a one-study synthetic example, `study_interval(..., method="mc",
   n_draw=2000, rng=default_rng(917))` returns exactly the same lo/hi as the
   main-table `w4_hacnet_cohort_external.coverage_groups()`.
3. The new count-interval helper uses the inverted empirical CDF and returns
   endpoints on the integer count support.

## Primary comparison: 50 splits, n>=20 (45 studies, 5,217 peptides)

Same splits, same calibration sets, same point predictions (`gh_expit`); only
the interval algorithm differs. Values are means over 50 splits.

| Model | m | Normal coverage | MC coverage | Normal width | MC width |
|---|---:|---:|---:|---:|---:|
| ESM-mean HBM | 0 | 0.784 | 0.732 | 0.891 | 0.812 |
| ESM-mean HBM | 1 | 0.840 | 0.773 | 0.792 | 0.739 |
| ESM-mean HBM | 5 | 0.931 | 0.869 | 0.587 | 0.560 |
| ESM-mean HBM | 10 | 0.955 | 0.917 | 0.478 | 0.456 |
| HAC-Net full | 0 | 0.789 | 0.735 | 0.877 | 0.802 |
| HAC-Net full | 1 | 0.839 | 0.764 | 0.784 | 0.733 |
| HAC-Net full | 5 | 0.932 | 0.868 | 0.584 | 0.558 |
| HAC-Net full | 10 | 0.948 | 0.910 | 0.477 | 0.456 |

The normal approximation overstates study-level coverage by roughly 4–7
percentage points at these study sizes; MC intervals are slightly narrower on
average. This is the magnitude of the definition change, not MC noise.

## Monte Carlo stability (10 splits; n_draw = 1000/2000/5000; seeds 917/1234)

Across all six draw/seed settings and both models, the maximum range of mean
coverage for a given `(model, m)` was 0.014 (0.860–0.873 for ESM-mean HBM at
m=5; 0.867–0.880 for HAC-Net full at m=5). The default `n_draw=2000`, seed 917
was retained. The larger 2,000 vs 20,000 nested-draw check (45 studies, m=0/5,
plus 20 repeated splits) is in `W4_CALIB_MC_STABILITY_2026-12-21.md`.

## Decision

The final 200-split calibration-budget, temporal and Bcipep results use the
same MC definition; the legacy normal-approximation results remain in the
original `w4_calib_*` directories for comparison.
