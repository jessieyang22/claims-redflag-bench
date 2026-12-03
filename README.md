# claims-redflag-bench

An open, reproducible benchmark and baseline for claim fraud triage, built on free public data. It is an independent side project. It is not affiliated with Hesper AI and I have not contacted them.

## What Hesper AI does

- Y Combinator Fall 2026, New York City. YC one-liner: "AI agents for Insurance Claims Investigation". Source: https://www.ycombinator.com/companies/hesper-ai
- Property and casualty claims. The agents read claim files, detect tampered documents, verify facts, check coverage, flag inconsistencies, and produce audit-ready case files. Each flag links to its source and a human adjuster decides. Source: same YC page.
- Buyers are claims and SIU teams at carriers, MGAs and TPAs. Their site (https://www.gethesperai.com) lists auto, property, homeowners, workers' comp, general liability and pet. It says triage includes fraud scoring, and flagged claims get a fraud investigation with evidence files. It says the product supports SIU teams and does not replace them.

## The problem

SIU investigators can open only a small share of claims. Which claims go to the front of the queue decides how much fraud they catch. A queue needs a ranking that is better than chance, an honest probability, and a reason a human can check. Plain accuracy hides this, because most claims are not fraud. So this repo reports top-k metrics.

## What I built

1. A red-flag taxonomy (`src/claimsbench/flags.py`). 12 flags, each mapped to a scheme, with a source, a next investigator step, and an evidence level. "scheme-linked" means a cited public source describes the scheme. "heuristic" means a common rule of thumb with no cited page.
2. Two datasets behind one loader, with licenses and checksums in `data/SOURCES.md`.
3. Baselines: a plain flag count, logistic regression, and gradient boosting. Isotonic calibration is fit on a separate calibration split.
4. Honest validation. Stratified 60/20/20 train, calibration, test split, repeated over 5 seeds. Metrics are ROC-AUC, PR-AUC, precision, lift and recall at the top 5%, 10%, 20%, Brier score, calibration error, a shuffled-label check, and a cost-weighted score.
5. A memo per flagged claim (`samples/memos_*.txt`): rank, calibrated likelihood against the base rate, the red flags that fired with the next step for each, and the biggest model drivers.

## Run it

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONPATH=src
.venv/bin/python -m claimsbench.fetch        # downloads the CSVs, checks SHA-256
.venv/bin/python -m claimsbench.run          # writes samples/
.venv/bin/python -m pytest -q                # 12 tests
```

Output of the real run is in `samples/`: `results.md`, `results.json`, `flag_lift_*.csv`, `memos_*.txt`, `run_stdout.txt`.

## Results

All numbers are on the held-out test split, mean over 5 random splits (std in `samples/results.md`). The test split is 200 claims for the small set and 3,084 claims for the large set.

| Dataset | Model | ROC-AUC | Precision at top 10% | Lift at 10% | Recall at 20% |
|---|---|---|---|---|---|
| vehicle_claims (15,420 claims, 6.0% fraud) | random | 0.49 | 4.8% | 0.80x | 17.9% |
| | flag count | 0.52 | 6.4% | 1.07x | 18.4% |
| | logistic | 0.79 | 16.5% | 2.75x | 49.4% |
| | gradient boosting | 0.83 | 21.0% | 3.51x | 57.4% |
| auto_claims_us (1,000 claims, 24.7% fraud) | random | 0.49 | 25.0% | 1.02x | 18.4% |
| | flag count | 0.55 | 23.0% | 0.94x | 24.5% |
| | logistic | 0.79 | 52.0% | 2.12x | 43.7% |
| | gradient boosting | 0.85 | 56.0% | 2.29x | 48.2% |

Basis: lift is precision in the top 10% divided by the base rate of the full data. Recall at 20% is the share of all fraud found by reviewing the top 20%.

What the numbers say:

- The models beat a random queue by a wide margin. On the large set, reviewing the top 10% finds 21% fraud against a 6% base rate.
- My taxonomy flag count alone is close to useless as a ranker (AUC 0.52 and 0.55). The flags I mapped from cited schemes mostly do not separate fraud in these labels. On the large set, NO_POLICE_REPORT fires on 97% of claims and has lift 1.01x. REPEAT_CLAIMANT and CLAIM_PADDING have lift below 1 (0.81x and 0.83x). The best flags are NEW_POLICY_CLAIM (1.93x, 78 claims) and AT_FAULT_INSURED (1.32x). Full table in `samples/results.md`.
- The small set's signal sits in two columns. Gradient boosting AUC is 0.845 with everything, 0.737 without `insured_hobbies`, and 0.544 without hobbies and `incident_severity`. In this file chess players are 83% fraud and cross-fit players 74%. That is not a real-world pattern. This file looks synthetic, so treat its results as a plumbing test and not as evidence about real fraud.
- Calibration: isotonic calibration did not help much because raw probabilities were already close. On the large set, expected calibration error is 0.007 to 0.014 raw and 0.009 to 0.012 after. On the small set isotonic can output 100% for a claim, which is overconfident given 49 fraud cases in test.
- Shuffled-label check: AUC is 0.48 (large) and 0.47 (small) when labels are shuffled, so the pipeline is not leaking.
- Cost view. I assume $400 per review (my assumption, not Hesper's or any carrier's number). On the large set, the label has no claim amount, so I assume $8,000 avoided per caught fraud. The review share k* is chosen on the calibration split and then scored on test. Gradient boosting at k* = 42% nets about $861,000, logistic at 46% about $820,000, review everything $246,000, random at its chosen share $194,000. On the small set I use each claim's real amount. There the average claim is large enough that reviewing nearly everything wins at $400 per review (k* is 81% to 99%). That is a result of the assumption, and it says review cost, not model quality, is the constraint. At a fixed 10% budget, gradient boosting nets about $698,000 and random about $288,000.
- The flag count wins little: its net at k* on the large set is about $352,000, more than random but far below the models.

## Limits

- Public data is not Hesper's claim files. Hesper reads documents, photos and statements. These tables have none of that. This benchmark tests triage on structured fields only.
- Label noise. "Fraud" here is whatever the data owner recorded. Confirmed fraud, suspected fraud and denied claims are not separated, and nothing says how labels were made.
- Base rates differ. 24.7% and 6.0% are far above the share of claims that are fraud in practice. The Insurance Information Institute page cites Coalition Against Insurance Fraud estimates (2022) of $45B a year for P&C and $34B for workers comp, which are dollar totals and not claim shares. Precision at k will not carry over. Lift is the more portable number and still will not carry over.
- Licenses. Neither CSV has a license in its GitHub repo. One has a Mendeley record labeled CC BY 4.0. I do not commit the raw files. See `data/SOURCES.md`.
- The DOJ pages I cite blocked my fetch with a bot challenge. I used search summaries of them for scheme mechanics. Re-read them before quoting.
- Auto only. Two auto-claims files. Nothing here covers property, workers comp or pet.
- Cost numbers use assumed review cost and assumed avoided loss, and they assume a reviewed fraud claim is always stopped.
- The small test split has about 49 fraud cases, so its precision numbers move by 7 to 10 points between splits.
- I chose the ablation columns after looking at the data, so that part is exploratory.

## How it could plug into Hesper's workflow

- Triage stage: the calibrated score and the "why" memo format map onto their fraud scoring step. Each memo line already pairs a flag with a next check, the same pattern as their flags that link to sources.
- Benchmarks: the split, the top-k metrics and the shuffled-label check can be run on their own labeled outcomes from SIU referrals, which would replace the public tables.
- The taxonomy is a starting list for staged-accident and phantom-passenger flags. The finding that most of my flags lack lift is a prompt to measure each flag in their data before showing it to an adjuster.
