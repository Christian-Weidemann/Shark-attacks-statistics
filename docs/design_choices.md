# Research design choices

Each choice has its reason and, where possible, the check that tests it. Numbers come from `results/tables/`.

## Question and data

| Choice | Reason | Check |
|---|---|---|
| Ask: given a **reported** attack, what predicts a fatal outcome? | The data hold only reported attacks, so they cannot give the risk of being attacked. | – |
| Unprovoked attacks only | Provoked attacks (e.g. handling a caught shark) follow another process. | Not tested. |
| Years from 1860 | A change-point search (PELT) on the number of attacks per year finds the first shift around 1860. Older records are sparse. | Start in 1900 or 1950 (exp. 5) |
| Attacks without a recorded outcome (65 rows) are dropped | We cannot know whether they were fatal. Counting them as "not fatal" would be a guess. | – |
| Attacks in the same country and month stay together in cross-validation | One incident can have several victims, and a flexible model could recognise an incident it was trained on. We keep no date or location, so we cannot identify incidents. A country-month is a larger group that contains them: 3.379 groups, of which 2.596 hold one attack. | Resample whole groups (exp. 4): intervals about 3% wider. One attack per group (exp. 5): region and year effects somewhat smaller. |

## Cleaning

`src/data_cleaning.py` does all cleaning, so no later step corrects the data. The columns are described in [data/processed/README.md](../data/processed/README.md).

| Choice | Reason |
|---|---|
| A value is kept only if every reading of the raw text gives the same clean value | "30s" fits two age bands and "May-Jun" two months. Choosing one would be a guess. |
| A year is kept if it is known to within 5 years | "1970s" becomes 1975. "Before 1906" has no lower limit, so the attack is dropped. If the date and the year column differ by more than 5 years, the attack is dropped too (100 rows in total). |
| Uncertain species are kept as several species | "Bull or tiger shark" counts for both (70 rows). |
| A shark that was only seen nearby does not count | It may not be the one that attacked. |
| Overseas territories are their own countries | Puerto Rico and Guam are listed under the USA but lie in other marine realms. |
| Nothing is filled in during cleaning | Imputation must be learned inside each fold. |

## Privacy

We do not use name, injury, location or source, and keep only the month and year of the date. Three effects on the analysis:

- Incidents cannot be identified, so country and month are used instead (see above).
- Outcomes are not repaired from the injury text.
- The state or province is read only to find the marine realm, and is then dropped. Without it, the attacks in the USA, Australia and Mexico would have no realm.

The clean file is still personal data, because 3.892 of the 4.889 rows have a unique combination of country, year, month, age band and sex, and the raw data is public.

## Predictors

| Choice | Reason | Check |
|---|---|---|
| **Main model** leaves out shark species and size; **full model** adds them | Species is known for only 33% of attacks, and a death may change how well the shark is identified. That would leak the outcome into the predictors. | Both models are always reported |
| Missing categories get their own "not recorded" level; missing shark size gets the mean plus a flag | Missingness is linked to fatality (exp. 1), so it carries information. Read these coefficients as record quality, not as causes. | Exp. 1 and 7. Only the 2.309 attacks with every main-model factor recorded (exp. 5) |
| Year has a linear effect on the log-odds and is not penalised | The fall in fatality looks close to linear, and one coefficient is easy to interpret. Penalising year would force the other coefficients to explain the time trend. | Year penalised (exp. 5) |
| 0/1 columns are not standardised | Standardising penalises rare categories less. Unscaled, one λ means the same for each category. | Standardised (exp. 5): no real change |
| Species with fewer than 20 attacks are pooled, inside each fold | Too few deaths to estimate each one | – |
| All steps are refitted inside each fold and resample | Prevents leakage | Test: copies of a row share a fold |

## Methods

| Choice | Reason |
|---|---|
| Logistic regression, fitted by our own Newton/IRLS code | Yes/no outcome; gives odds ratios. Checked against `statsmodels` and `scikit-learn`. |
| **Ridge** as the main penalty | The aim is to limit the coefficients, not to select variables. Ridge also handles overlapping columns and the six species with no deaths, where maximum likelihood gives infinite estimates. |
| Lasso and elastic net as comparisons | Tests whether the type of penalty matters. It does not. |
| Deviance as the main error measure | It scores the predicted probabilities. Accuracy looks good for a model that always says "not fatal" (77%). |
| Nested cross-validation (10 outer, 5 inner folds) | λ is chosen without seeing the data used for the reported error. |
| AIC with effective degrees of freedom, next to cross-validation | A covariance penalty: a second, independent way to choose λ. |
| Percentile bootstrap, B = 2.000, λ chosen again in each resample | Includes the uncertainty from choosing λ. |
| BCa for three coefficients, λ held fixed | BCa needs a jackknife with 4.889 refits. The result is almost the same as the percentile interval. |
| Empirical Bayes for countries and species | Small groups have unstable rates. The prior is estimated from the groups themselves. |
| Benjamini-Hochberg at 10% as the main rule | Many groups are tested, and a few false alarms are acceptable in an exploratory step. |
| Bonferroni and Holm next to it | They control the chance of even one false alarm. This shows what stricter rules cost: 12 countries instead of 18. |
| Local false discovery rate from a two-group model, countries only | It gives a probability for each country instead of a yes/no. The model is fitted with EM: no difference is N(0, 1), and the other countries follow one normal distribution. Efron fits a smooth curve instead, but that needs hundreds of tests. With 24 species, the estimated share without a difference is 0, so the model is not used there. |
| Each group tested twice: against the overall rate, and against the rate expected from its attack years | Countries with old records look more deadly than they are. |
| Multiple correspondence analysis | Principal component analysis for categorical variables. Fatality is left out of the fit and placed on the map afterwards. |
| Boosted trees as a benchmark | Shows whether the additive model misses something. It does: interactions. |

## Model selection and description length

| Choice | Reason |
|---|---|
| All 128 combinations of the seven factors (exp. 9) | Few enough to try them all, so no stepwise search is needed. Shark species and size stay out, as in the main model. |
| BIC and two-part MDL are shown as one criterion | A two-part code that writes each coefficient with precision 1/√n costs (k/2) log n. That is exactly half of BIC, so both always pick the same model. |
| NML is **approximated** for the logistic models | Exact NML would add up the best fit over all 2^4.889 possible outcomes. The Fisher-information formula (Rissanen, 1996) replaces this by an integral, which we estimate by simulation. |
| The NML approximation covers 19 of the 128 models | One model takes up to a few minutes. The 19 are: year, realm and activity, with any of the other four factors, and the three models that miss one of these. |

**How good is the NML approximation?** For models with a single factor, NML is known exactly, and the approximation is at most 0,5 nats off. The simulated integral differs by up to about 2 nats between runs, and we average two runs. The chosen model leads by 3,7 nats, so NML supports it, but not by much. The approximation also assumes many attacks per coefficient, which is weakest for rare levels.

**Why NML and BIC give different penalties.** BIC charges (log 4.889)/2 = 4,2 nats for every coefficient. NML charges less for coefficients that few attacks inform, such as Temperate South America.

**The main model keeps all seven factors.** We did not select factors before the ridge model, because selecting and then computing intervals on the same data makes the intervals too narrow.

## Changes from the first plan

1. **Year is not penalised.** The first version gave an unstable λ.
2. **Experiment 8 was added after seeing results.** The trees beat the additive ridge model, so it looks for the reason. Treat its findings as exploratory. In particular, all 21 pairs were compared on the same folds.
3. **Experiment 9 and the extra testing rules were added last**, to compare model-selection and testing methods. They do not change the main model.
4. **Year was changed from a cubic spline to a straight line.** This is simpler to interpret, and the plot of fatality over time looks close to linear. BIC prefers the line in the main model (4.469 against 4.486). The spline predicts slightly better (out-of-fold deviance 0,866 against 0,870, without a penalty).

## Limits to mention in the report

- **Associations, not causes.** Medical care, distance to hospital and shark size are mostly unrecorded.
- **Reporting bias.** Old or remote attacks were probably recorded more often if they were fatal. Part of the fall over time, and part of the differences between regions, may come from this.
- **Region effects depend on record quality.** With only known-species attacks, the Tropical Atlantic odds ratio falls from 4,1 to 1,5, and the Western Indo-Pacific from 5,5 to 3,1. With only fully recorded attacks, the region effects grow instead: Temperate Australasia from 2,6 to 7,1, and the Western Indo-Pacific from 5,5 to 11,0. So the direction is reliable, but the size is not.
- **The linear year effect is a simplification.** With year alone, the line predicts too many deaths for the 1860s (73%, observed 61%) and too few for the 2020s (10%, observed 15%).
- **Ridge estimates are pulled towards zero on purpose.** The bootstrap intervals show their variability, but do not remove this bias.
- **The main model's odds ratios are averages.** Experiment 8 shows that several of them differ between regions and periods.
- **Calibration is rough at the ends.** The main model's riskiest tenth is predicted at 65% but observed at 58%.
