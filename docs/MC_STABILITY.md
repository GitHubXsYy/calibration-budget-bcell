# Monte Carlo draw stability check for study-level intervals

Same-period external n>=20 cohort (45 studies), one deterministic 50/50 split per study, hierarchical study intercept (tau=1.45) fitted for m=0 and m=5, nested RNG stream: the 2,000-draw interval uses the first 2,000 draws of the 20,000-draw stream.

| m | studies | lower endpoint changed | upper endpoint changed | coverage flipped | max endpoint change | max width difference | coverage 2k | coverage 20k |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 45 | 20.0% | 24.4% | 2.2% | 7 | 0.1000 | 0.7111 | 0.6889 |
| 5 | 45 | 17.8% | 24.4% | 2.2% | 3 | 0.0667 | 0.8667 | 0.8889 |

Across 20 repeated splits, the average 2,000-draw and 20,000-draw coverage were similar (each split uses 45 studies):

| m | splits | mean coverage 2k | mean coverage 20k | mean abs difference | max abs difference |
|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 0.7278 | 0.7211 | 0.0067 | 0.0444 |
| 5 | 20 | 0.8811 | 0.8722 | 0.0089 | 0.0444 |

Endpoint changes are almost always 0 or 1 count; coverage decisions are stable at the analysis level. The main analysis therefore retains 2,000 draws.