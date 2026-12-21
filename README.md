# Long COVID and Frequent Mental Distress in US Adults: A Doubly Robust Analysis of BRFSS 2023

Code and aggregated results of the study **Long COVID and Frequent Mental Distress in US Adults: A Doubly Robust Analysis of BRFSS 2023** (MS-2026-019).

Author: Moayad Hussain Khataibeh (ORCID 0000-0001-5796-8280; m.khataibeh@aau.edu.jo), Department of Medical Sciences, College of Applied Medical Sciences, Amman Arab University, Amman, Jordan.

## Contents
- `code/` — the analysis code that produced the results.
- `results/tables/` — the frozen result tables reported in the paper (aggregated numbers only; no individual-level records).
- `SHA256SUMS.json` — SHA-256 fingerprint of every file in this repository.

## Data
CDC Behavioral Risk Factor Surveillance System (BRFSS) public annual files. The source data are public and are not redistributed here; the code reads them from their public sources.

## How the analysis was run
PART 0 — Rerun after review (defect R-65; this part wins over PART 1 wherever they differ)

- The run of PART 1 was repeated with corrected code after review: lc_fmd.py (SHA-256 7a202b5b…), Kaggle notebook review-rerun-stress, version 2, 20/12/2026, CPU, 6.9 minutes. Same data, confounders, weights, seed (20261219), K = 5 folds and trimming.
- Two corrections only. (1) The gradient boosting nuisance models now declare every coded column (integer codes 0-254: age group, sex, race and ethnicity, education, income, smoking, BMI group, activity, diabetes, insurance, marital status, employment, year and the like) as categorical, instead of reading the codes as ordered numbers. (2) Cross-fitting folds are now drawn per primary sampling unit (all respondents of one PSU in the same fold) instead of per respondent.
- The result tables in results/tables are the tables of this rerun (frozen in SHA256SUMS.json); the tables of PART 1 are kept in the earlier run (not published here) and must not be quoted.
- The estimates moved only slightly (main adjusted prevalence ratio 1.599 before, 1.608 after); every number in the paper must be taken again from the current RESULT TABLES.
- Nothing in this study was registered before the analysis: the PROTOCOL LOCK is empty, so no result is confirmatory.

PART 1 — The analysis that ran (Kaggle notebook lc-fmd-019, version 2, 20/12/2026, CPU, 6.9 minutes; frozen in the project archive)

- Code: lc_fmd.py (SHA-256 4fd00ec8…, byte-identical on Kaggle and locally; uploaded as a private dataset). Version 1 of the notebook stopped before any analysis because the CDC site refused the download (defect R-62); it produced no output.
- Data: the public CDC BRFSS 2023 combined landline and cell phone file (LLCP2023, 433,323 records), read from the author's private Kaggle copy of the CDC file. SAS transport zeros set to exact 0.
- The planned 2022 replication (2022 question on EVER having long COVID) was NOT run: no copy of the 2022 file could be reached from Kaggle. The paper reports 2023 only, names the 2022 replication as planned but not done, and gives no 2022 number.
- Population (T0_flow): adults who reported ever having COVID-19 and answered the long COVID question (201,248 asked; 197,967 answered yes or no), with the mental health days answered and a positive weight: 195,155 analysed.
- Exposure: current long COVID = COVIDSM1 1 ("currently have symptoms lasting 3 months or longer that you did not have prior to having COVID-19"): weighted 13.8 percent (26,585 adults).
- Outcome: frequent mental distress (FMD) = 14 or more of the past 30 days with mental health not good: weighted 16.6 percent overall.
- Dose (T3): COVIDACT among adults with long COVID: activity reduced a lot / a little / not at all, each against adults without long COVID.
- Confounders (main): age group (13 five-year groups), sex, race and ethnicity (_RACEGR3), education, household income (_INCOMG1, 7 groups), smoking, BMI group, leisure-time physical activity, diabetes, health insurance (any or none), marital status, state; missing answers as their own category. Added in sensitivity analyses because they may lie on the path from long COVID to distress: employment; lifetime depression diagnosis; heart attack, coronary heart disease, stroke, asthma and COPD together.
- Estimator: cross-fitted AIPW, 5 folds, gradient boosting for propensity and outcome, survey weight _LLCPWT; adjusted prevalence ratio (PR) and difference (PD); propensity trimming 0.01-0.99 (no row was outside, so "no trimming" equals the main result); sensitivity with trimming 0.05-0.95 and with logistic nuisance models; conventional survey-weighted logistic OR for comparison; E-values.
- Variance: Taylor linearization of the influence function with strata _STSTR and PSUs _PSU.
- Negative-control outcome: ever told had skin cancer (CHCSCNC1).
- Heterogeneity (T5-T8, S2): DR-learner pseudo-outcomes; best linear projection on age, sex, income, race, smoking, diabetes and BMI with PSU-robust errors and a Wald test per modifier (Holm); GATES by quintile of the out-of-fold CATE; subgroup AIPW effects.
- Descriptive (T1): weighted share with long COVID by group, and FMD share with and without long COVID by group.

- NOT done: the 2022 replication; any causal ordering claim (cross-sectional data, both measured at the same interview); clinical diagnosis of long COVID or of a mental disorder; vaccination analysis (vaccination is a state module, not in the core file). The paper must not describe these as done.

Reading notes fixed before writing:
- Main: PR 1.60 (1.51-1.69), PD 9.1 percentage points; E-value 2.58. The direction cannot be settled: distress may follow long COVID, precede it, or share causes with it; say so plainly and never write "causes" or "leads to".
- Adding lifetime depression lowers the PR to 1.41 (1.33-1.49): this is the largest change and is the key limit; it is reported as a bound, since prior depression is both a confounder and, for diagnoses made after infection, a possible consequence.
- The negative-control outcome (skin cancer) PR 1.25 (0.97-1.60) includes 1 but is not small; it signals some residual confounding or reporting tendency; report it honestly.
- Dose gradient: activity not reduced PR 1.24, a little 1.64, a lot 2.32; FMD share 36.3 percent among those limited a lot.
- Heterogeneity: only age passed the Holm-corrected test (p_holm 0.002); sex, income, race and the rest did not. GATES quintiles are not ordered (lowest quintile 0.103, others 0.06-0.10): the CATE model did not rank adults well, so do not claim that a predicted high-effect group was found; describe the age pattern from T8 and T1.
- Long COVID was more common among women (16.3 against 10.8 percent) and at lower income (about 20 percent in the two lowest income groups against 9.8 percent in the highest).

## License
Code: MIT License. Result tables: CC BY 4.0.

## Citation
Please cite the article (details will be added on publication) and this repository's DOI.
