# Research design choices

Each choice has its reason and, where possible, the check that tests it. Numbers come from `results/tables/`.

## Question and data

| Choice | Reason | Check |
|---|---|---|
| Ask: given a **reported** attack, what predicts a fatal outcome? | The data hold only reported attacks, so they cannot give the risk of being attacked. | – |
| Unprovoked attacks only | Provoked attacks (e.g. handling a caught shark) follow another process. | Not tested. Adding provoked attacks needs a new export from the cleaning notebook. |
| Years from 1860 | Follows the cleaning notebook. | Start in 1900 or 1950 (exp. 5) |
| Blank or "UNKNOWN" outcome (66 rows) counts as not fatal | Follows the cleaning notebook. | Drop them (exp. 5): no real change |
| Rows from one incident stay together in cross-validation | 5,038 victims come from 4,909 incidents. A flexible model could otherwise recognise an incident it was trained on. | Resample whole incidents (exp. 4); one victim per incident (exp. 5) |

### Corrections made in memory

The CSV is not changed. `src/analysis_data.py` makes these corrections when it loads the data; `load_analysis_data(corrected=False)` turns them off.

| Problem in the cleaned data | Rows | Correction |
|---|---|---|
| "Fell **over**board" was labelled surfing, because the pattern matches "board". About three in four of these were fatal. | 73 | Moved to "other" |
| "Spear**fish**ing" was also labelled fishing | 391 | Fishing now means fishing without a spear |
| Local names "Zambesi shark" (bull) and "raggedtooth" (sand tiger) were missed | 59 | Added to the species |
| Outcome blank, but the injury text says "FATAL" | 1 | Counted as fatal |

The first one matters: the surfing odds ratio is 0.32 with the correction and 0.43 without it.

## Predictors

| Choice | Reason | Check |
|---|---|---|
| **Main model** leaves out shark species and size; **full model** adds them | Species is known for only 31% of attacks, and a death may change how well the shark is identified. That would leak the outcome into the predictors. | Both models are always reported |
| Missing categories get their own "not recorded" level; missing shark size gets the mean plus a flag | Missingness is linked to fatality (exp. 1), so it carries information. Read these coefficients as record quality, not as causes. | Exp. 1 and 7 |
| Year is a cubic spline with 5 knots and is not penalised | The fall in fatality is not a straight line. Penalising year forces the other coefficients to explain the time trend, and made the choice of λ unstable. | Straight line; year penalised (exp. 5) |
| 0/1 columns are not standardised | Standardising penalises rare categories less. Unscaled, one λ means the same for each category. | Standardised (exp. 5): no real change |
| Species with fewer than 20 attacks are pooled, inside each fold | Too few deaths to estimate each one | – |
| All steps are refitted inside each fold and resample | Prevents leakage | Test: copies of a row share a fold |

## Methods

| Choice | Reason |
|---|---|
| Logistic regression, fitted by our own Newton/IRLS code | Yes/no outcome; gives odds ratios. Checked against `statsmodels` and `scikit-learn`. |
| **Ridge** as the main penalty | The aim is to limit the coefficients, not to select variables. Ridge also handles overlapping columns and the four species with no deaths, where maximum likelihood gives infinite estimates. |
| Lasso and elastic net as comparisons | Tests whether the type of penalty matters. It does not. |
| Deviance as the main error measure | It scores the predicted probabilities. Accuracy looks good for a model that always says "not fatal" (77%). |
| Nested cross-validation (10 outer, 5 inner folds) | λ is chosen without seeing the data used for the reported error. |
| AIC with effective degrees of freedom, next to cross-validation | A covariance penalty: a second, independent way to choose λ. |
| Percentile bootstrap, B = 2,000, λ chosen again in each resample | Includes the uncertainty from choosing λ. |
| BCa for three coefficients, λ held fixed | BCa needs a jackknife with 5,038 refits. The result is almost the same as the percentile interval. |
| Empirical Bayes for countries and species | Small groups have unstable rates. The prior is estimated from the groups themselves. |
| Benjamini-Hochberg at 10% | Many groups are tested, and a few false alarms are acceptable in an exploratory step. |
| Each group tested twice: against the overall rate, and against the rate expected from its attack years | Countries with old records look more deadly than they are. |
| Multiple correspondence analysis | Principal component analysis for categorical variables. Fatality is left out of the fit and placed on the map afterwards. |
| Boosted trees as a benchmark | Shows whether the additive model misses something. It does: interactions. |

## Changes from the first plan

1. **Year is not penalised.** The first version gave an unstable λ.
2. **Experiment 8 was added after seeing results.** The trees beat the additive ridge model, so it looks for the reason. Treat its findings as exploratory. In particular, all 21 pairs were compared on the same folds.

## Limits to mention in the report

- **Associations, not causes.** Medical care, distance to hospital and shark size are mostly unrecorded.
- **Reporting bias.** Old or remote attacks were probably recorded more often if they were fatal. Part of the fall over time, and part of the differences between regions, may come from this.
- **Region effects depend on record quality.** With only known-species attacks, the Tropical Atlantic odds ratio falls from 4.2 to 1.3, and the Western Indo-Pacific from 6.0 to 2.8.
- **Ridge estimates are pulled towards zero on purpose.** The bootstrap intervals show their variability, but do not remove this bias.
- **The main model's odds ratios are averages.** Experiment 8 shows that several of them differ between regions and periods.
- **Calibration is rough at the ends.** The main model's riskiest tenth is predicted at 65% but observed at 58%.
