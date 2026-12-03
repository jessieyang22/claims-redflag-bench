# Results

Mean ± std over 5 random stratified 60/20/20 splits (train / calibration / test). Every number is measured on the test split.

## auto_claims_us

1,000 claims, fraud rate 24.7%. Test split has about 200 claims and 49 fraud cases.

| Model | ROC-AUC | PR-AUC | p@5% | p@10% | p@20% | lift@10% | recall@20% |
|---|---|---|---|---|---|---|---|
| random | 0.486 ± 0.090 | 0.261 ± 0.040 | 24.0% ± 13.6% | 25.0% ± 11.4% | 22.5% ± 6.5% | 1.02x | 18.4% ± 5.3% |
| rules | 0.548 ± 0.043 | 0.277 ± 0.027 | 18.0% ± 7.5% | 23.0% ± 8.7% | 30.0% ± 4.2% | 0.94x | 24.5% ± 3.4% |
| logit | 0.793 ± 0.023 | 0.496 ± 0.035 | 48.0% ± 7.5% | 52.0% ± 8.7% | 53.5% ± 1.2% | 2.12x | 43.7% ± 1.0% |
| gbm | 0.845 ± 0.013 | 0.571 ± 0.013 | 54.0% ± 10.2% | 56.0% ± 7.3% | 59.0% ± 3.4% | 2.29x | 48.2% ± 2.8% |

Calibration (test split):

| Model | Brier raw | Brier isotonic | ECE raw | ECE isotonic |
|---|---|---|---|---|
| logit | 0.152 ± 0.008 | 0.159 ± 0.010 | 0.080 ± 0.024 | 0.088 ± 0.036 |
| gbm | 0.130 ± 0.005 | 0.125 ± 0.010 | 0.091 ± 0.015 | 0.082 ± 0.009 |

Cost-weighted view (review cost $400 per claim; loss avoided = the claim amount of each caught fraud). Review share k* is chosen on the calibration split, then scored on test. Dollars are per test split.

| Policy | k* | Net benefit |
|---|---|---|
| review everything | 100% | $2,873,462 ± 110,322 |
| random | 99% | $2,847,124 ± 105,423 |
| rules | 99% | $2,848,700 ± 91,471 |
| logit | 84% | $2,792,340 ± 91,335 |
| gbm | 81% | $2,775,720 ± 168,706 |

Ablation (gbm, columns removed):

| Removed | ROC-AUC | p@10% |
|---|---|---|
| no hobbies | 0.737 ± 0.018 | 47.0% ± 4.0% |
| no hobbies, no severity | 0.544 ± 0.021 | 30.0% ± 8.4% |

Net benefit when the review budget is fixed at the top 10% of claims (same cost assumptions, dollars per test split):

| Policy | Net at 10% |
|---|---|
| random | $288,132 ± 160,186 |
| rules | $319,980 ± 124,447 |
| logit | $657,058 ± 131,815 |
| gbm | $698,344 ± 102,831 |

Shuffled-label check (logit AUC when labels are randomly permuted, should be near 0.5): 0.470 ± 0.032.

Flag lift (all claims, descriptive):

| Flag | Evidence | Flagged | Fraud rate | Lift |
|---|---|---|---|---|
| SHORT_TENURE | heuristic | 42 (4.2%) | 33.3% | 1.35x |
| HIGH_CLAIM_TO_PREMIUM | heuristic | 238 (23.8%) | 27.7% | 1.12x |
| INJURY_NO_POLICE | scheme-linked | 449 (44.9%) | 27.6% | 1.12x |
| NO_POLICE_REPORT | scheme-linked | 686 (68.6%) | 25.5% | 1.03x |
| CLAIM_PADDING | scheme-linked | 4 (0.4%) | 25.0% | 1.01x |
| ODD_HOUR | heuristic | 333 (33.3%) | 23.4% | 0.95x |
| NO_WITNESS | scheme-linked | 249 (24.9%) | 20.1% | 0.81x |
| SEVERE_NO_RESPONDER | heuristic | 0 | n/a | n/a |

## vehicle_claims

15,420 claims, fraud rate 6.0%. Test split has about 3,084 claims and 185 fraud cases.

| Model | ROC-AUC | PR-AUC | p@5% | p@10% | p@20% | lift@10% | recall@20% |
|---|---|---|---|---|---|---|---|
| random | 0.491 ± 0.020 | 0.061 ± 0.005 | 4.9% ± 1.9% | 4.8% ± 1.3% | 5.4% ± 0.6% | 0.80x | 17.9% ± 2.0% |
| rules | 0.518 ± 0.012 | 0.064 ± 0.003 | 6.5% ± 1.2% | 6.4% ± 0.8% | 5.5% ± 0.3% | 1.07x | 18.4% ± 1.1% |
| logit | 0.791 ± 0.011 | 0.165 ± 0.008 | 19.2% ± 1.4% | 16.5% ± 0.8% | 14.8% ± 0.6% | 2.75x | 49.4% ± 1.9% |
| gbm | 0.828 ± 0.009 | 0.240 ± 0.012 | 25.8% ± 1.0% | 21.0% ± 0.8% | 17.2% ± 0.3% | 3.51x | 57.4% ± 1.0% |

Calibration (test split):

| Model | Brier raw | Brier isotonic | ECE raw | ECE isotonic |
|---|---|---|---|---|
| logit | 0.053 ± 0.000 | 0.053 ± 0.000 | 0.014 ± 0.002 | 0.012 ± 0.004 |
| gbm | 0.050 ± 0.001 | 0.051 ± 0.001 | 0.007 ± 0.001 | 0.009 ± 0.003 |

Cost-weighted view (review cost $400 per claim; loss avoided = assumed $8,000 per caught fraud). Review share k* is chosen on the calibration split, then scored on test. Dollars are per test split.

| Policy | k* | Net benefit |
|---|---|---|
| review everything | 100% | $246,400 ± 0 |
| random | 88% | $193,680 ± 55,396 |
| rules | 87% | $351,600 ± 21,512 |
| logit | 46% | $819,840 ± 23,983 |
| gbm | 42% | $861,200 ± 46,348 |

Net benefit when the review budget is fixed at the top 10% of claims (same cost assumptions, dollars per test split):

| Policy | Net at 10% |
|---|---|
| random | $-4,800 ± 32,946 |
| rules | $35,200 ± 20,490 |
| logit | $283,200 ± 19,855 |
| gbm | $395,200 ± 19,855 |

Shuffled-label check (logit AUC when labels are randomly permuted, should be near 0.5): 0.483 ± 0.018.

Flag lift (all claims, descriptive):

| Flag | Evidence | Flagged | Fraud rate | Lift |
|---|---|---|---|---|
| NEW_POLICY_CLAIM | heuristic | 78 (0.5%) | 11.5% | 1.93x |
| RECENT_ADDRESS_CHANGE | heuristic | 174 (1.1%) | 8.0% | 1.34x |
| AT_FAULT_INSURED | heuristic | 11230 (72.8%) | 7.9% | 1.32x |
| NO_POLICE_REPORT | scheme-linked | 14992 (97.2%) | 6.0% | 1.01x |
| NO_WITNESS | scheme-linked | 15333 (99.4%) | 6.0% | 1.00x |
| CLAIM_PADDING | scheme-linked | 5884 (38.2%) | 5.0% | 0.83x |
| REPEAT_CLAIMANT | scheme-linked | 7495 (48.6%) | 4.8% | 0.81x |

