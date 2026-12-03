# Datasets

Raw CSVs are not committed. Run `python -m claimsbench.fetch` to download them and check SHA-256.

| Name | Rows | Fraud label | Source URL | License | SHA-256 |
|---|---|---|---|---|---|
| auto_claims_us (insurance_claims.csv) | 1,000 | `fraud_reported` = Y, 24.7% | https://raw.githubusercontent.com/mwitiderrick/insurancedata/master/insurance_claims.csv | The GitHub repo has no license file (GitHub API returns none). The Mendeley Data record that points to it (DOI 10.17632/992mh7dk9y.2, Abdelrahim Aqqad, v2, 22 Aug 2023) is labeled CC BY 4.0. | 309dae61bc98a5b3f5d137d922fe47ecf1aef1f522e0a2de373b2b21eb2b7b36 |
| vehicle_claims (data.csv) | 15,420 | `FraudFound_P` = 1, 6.0% | https://raw.githubusercontent.com/rezamosavi8740/Vehicle-Insurance-Claim-Fraud-Detection/main/data.csv | No license on the GitHub mirror (API returns none). It is a widely used academic sample (often called carclaims). The original owner and terms are not stated there. Treated as "research use, do not redistribute", so the file is downloaded, not committed. | 914d6c63a0d5e19b81f3ac0f2e2a45c8284b0a75c87233c3e5a7dcbeb806ac23 |

No login or API key is needed for either file.

# Taxonomy and base-rate sources

| Source | URL | Used for |
|---|---|---|
| Insurance Information Institute, Background on insurance fraud | https://www.iii.org/article/background-on-insurance-fraud | Scheme list (staged accidents, claim padding, billing for services not performed, disaster and contractor fraud); cost estimates (Coalition Against Insurance Fraud 2022: P&C $45B a year, workers comp $34B) |
| DOJ EDNY, "Eight Indicted in Two Million Dollar Staged Accident Conspiracy" (July 2015) | https://www.justice.gov/usao-edny/pr/eight-indicted-two-million-dollar-staged-accident-conspiracy | Staged collision mechanics with rented vehicles and conspirator passengers, over $2M claimed, over $1M paid |
| DOJ NDNY, "Utica area man sentenced in insurance fraud case" | https://www.justice.gov/usao-ndny/pr/utica-area-man-sentenced-insurance-fraud-case | Phantom passengers in a staged crash |
| DOJ SDNY, "Four defendants charged in multi-million dollar no-fault insurance fraud scheme" | https://www.justice.gov/usao-sdny/pr/four-defendants-charged-multi-million-dollar-no-fault-insurance-fraud-scheme-and-money | Billing for medical services not performed (no-fault) |

Note on the DOJ pages: justice.gov served a bot challenge to my fetch, so I did not read the full releases. The mechanics above come from search-result summaries of those pages. Re-read them before quoting.
