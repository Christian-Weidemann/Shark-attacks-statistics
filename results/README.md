# Figure guide

One line per figure: the question it answers and what it shows. Exact numbers are in `tables/` under the same number. "OR" is the odds ratio for a fatal outcome.

| Figure | Question | Finding |
|---|---|---|
| `01_fatality_by_decade` | Has fatality changed? | Yes. 63% of reported attacks were fatal in the 1900s, 9% in the 2010s and 15% so far in the 2020s. |
| `01_fatality_by_decade_logistic` | Does a straight line in year (on the log-odds) fit the trend? | It follows the general fall. The band is the 95% confidence band of the fitted line, from single attacks and their recorded year, so it is not an interval for each decade point. The 1870s lie below the line, and the 1950s and 2020s above it. |
| `01_fatality_by_group` | Does it differ between groups? | Yes, before any adjustment. Surfing 7%, swimming 34%, other (e.g. fell overboard) 49%. |
| `01_missingness` | Is missing information linked to fatality? | Yes. For example, 30% of attacks with no recorded time were fatal, against 17% in the morning. |
| `02_baseline_odds_ratios` | Which factors matter after adjustment? | Year, marine realm and activity matter most. Age, season and sex matter less. No evidence for time of day (p = 0,53). |
| `03_model_comparison` | Does shrinkage help, and is a linear model enough? | Ridge ties with no penalty in the main model (0,868 vs 0,870) and helps in the full model (0,800 vs 0,816). Lasso and elastic net match ridge. Models with interactions predict clearly better (ridge with interactions 0,839, boosted trees 0,823). |
| `03_ridge_penalty` | How is λ chosen, and what does it do? | Cross-validation picks 10 (main) and 1 (full). AIC picks slightly smaller values. In the full model, six species with no deaths run off when the penalty is weak. |
| `03_roc_calibration` | How good are the predicted risks? | AUC is 0,80 (main), 0,84 (full) and 0,72 (year only). The highest risks are somewhat too high. |
| `03_model_comparison_main`, `03_ridge_penalty_main`, `03_roc_calibration_main` | The same three questions, for the main model only | The same as above, without the shark variables. |
| `04_bootstrap_odds_ratios` | How certain are the estimates? | Clear effects: surfing (OR 0,31; 95% interval 0,25–0,40), every marine realm against the Temperate N Atlantic, winter against summer (1,70; 1,35–2,17) and 1950 against 2010 (2,9; 2,5–3,3). Not clear: sex, time of day, most ages. |
| `04_example_cases` | What does the model predict for a person? | A surfer in Temperate Australasia: 7% in 2015, 17% in 1960. A swimmer in the Western Indo-Pacific in 2015: 35% (26–44%). |
| `04_interval_types` | Does the type of interval matter? | Hardly. BCa, percentile and standard intervals nearly coincide. Choosing λ again shifts them a little towards 1. |
| `04_chosen_penalties` | Is the choice of λ stable? | Yes. About three in four resamples choose λ = 10, as the full data does. Nearly all others choose the next grid value. |
| `05_sensitivity` | Do other reasonable choices change the conclusions? | Year, marine realm and activity matter in every variant. The size of the region effects does change: they shrink with only known-species attacks (Tropical Atlantic 4,1 to 1,5) and grow with only fully recorded attacks (Temperate Australasia 2,6 to 7,1). In the fully recorded attacks, diving is also no safer than swimming (0,92; 0,57–1,37). Ignore Temperate South America there: only 4 attacks, none fatal. |
| `06_shrunken_rates` | What are the fatality rates of small groups? | Empirical Bayes pulls extreme rates from small groups towards the average. |
| `06_group_tests` | Which countries and species differ? | At a 10% false discovery rate, 28 of 57 countries differ from the overall rate. Only 18 still do once attack years are allowed for. For species: 14 and 9 of 24. |
| `06_testing_rules` | Does the testing rule matter? | Yes. Allowing for year, 12 of 57 countries differ with Bonferroni or Holm and 18 with Benjamini-Hochberg. The two-group model gives 24, but very roughly (14–57): it estimates that 30% of countries do not differ, with an interval of 0–64%. |
| `07_mca_scree` | How many dimensions are real? | 11 beat shuffled data, but the first two hold 85% of the corrected inertia. |
| `07_mca_map` | What types of attacks are there? | Dimension 1 separates well from poorly documented attacks. Dimension 2 separates large white sharks from small sharks, waders and the N Atlantic. Fatal attacks lie on the poorly documented side. |
| `08_role_of_interactions` | Why do boosted trees win? | Interactions. Without them, trees are no better than ridge. Ridge with all pairs closes about two thirds of the gap, and matches trees that may only use pairs. The largest pairs involve marine realm (with year, activity and age). |
| `08_trend_by_region` | What does the largest interaction look like? | Fatality fell from about 50% to 1% in the Temperate N Atlantic, but only from about 44% to 20% in the Central Indo-Pacific. |
| `09_model_selection` | Which factors are worth including? | Year, marine realm and activity, by every criterion. AIC and cross-validation also add age, season and sex. BIC (= two-part MDL) and NML do not. No criterion picks time of day. The extra factors improve prediction only a little (0,867 against 0,874). |

## Link to the learning outcomes

| Learning outcome | Experiments |
|---|---|
| Analyse statistical problems and choose suitable methods | [Design choices](../docs/design_choices.md), 1, 5 |
| Apply and reflect on advanced methods | 3 (shrinkage), 4 (bootstrap), 6 (empirical Bayes, multiple testing), 8, 9 (AIC, BIC, MDL, approximated NML) |
| Identify problems for multivariate techniques | 7 (MCA), 2–3 (many predictors at once) |
| Implement basic algorithms and interpret results | `src/logistic.py`, `src/inference.py`, `src/mca.py`, `src/model_selection.py`, 2 |
| Summarise results in a report | The figures and tables here |
