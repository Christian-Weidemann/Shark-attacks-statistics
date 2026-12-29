# Figure guide

One line per figure: the question it answers and what it shows. Exact numbers are in `tables/` under the same number. "OR" is the odds ratio for a fatal outcome.

| Figure | Question | Finding |
|---|---|---|
| `01_fatality_by_decade` | Has fatality changed? | Yes. 66% of reported attacks were fatal in the 1900s, 9% in the 2010s and 15% so far in the 2020s. |
| `01_fatality_by_group` | Does it differ between groups? | Yes, before any adjustment. Surfing 8%, swimming 34%, other (e.g. fell overboard) 49%. |
| `01_missingness` | Is missing information linked to fatality? | Yes. For example, 30% of attacks with no recorded time were fatal, against 17% in the morning. |
| `02_baseline_odds_ratios` | Which factors matter after adjustment? | Year, marine realm and activity matter most. Age, season and sex matter less. No evidence for time of day (p = 0.41). |
| `03_model_comparison` | Does shrinkage help, and is a linear model enough? | Ridge ties with no penalty in the main model (0.867 vs 0.868) and helps in the full model (0.807 vs 0.823). Lasso and elastic net match ridge. Models with interactions predict clearly better (0.832 and 0.827). |
| `03_ridge_penalty` | How is λ chosen, and what does it do? | Cross-validation picks 6.3 (main) and 1.0 (full). AIC picks slightly smaller values. In the full model, four species with no deaths run off when the penalty is weak. |
| `03_roc_calibration` | How good are the predicted risks? | AUC is 0.80 (main), 0.83 (full) and 0.73 (year only). The highest risks are somewhat too high. |
| `04_bootstrap_odds_ratios` | How certain are the estimates? | Clear effects: surfing (OR 0.32, 95% interval 0.26–0.42), every marine realm against the Temperate N Atlantic, winter against summer (1.70, 1.34–2.17) and 1950 against 2010 (3.4, 2.7–4.4). Not clear: sex, time of day, most ages. |
| `04_example_cases` | What does the model predict for a person? | A surfer in Temperate Australasia: 6% in 2015, 18% in 1960. A swimmer in the Western Indo-Pacific in 2015: 31% (21–39%). |
| `04_interval_types` | Does the type of interval matter? | Hardly. BCa, percentile and standard intervals nearly coincide. Choosing λ again shifts them a little towards 1. |
| `04_chosen_penalties` | Is the choice of λ stable? | Yes. About 80% of resamples choose λ = 10, the grid value next to the full-data choice of 6.3. |
| `05_sensitivity` | Do other reasonable choices change the conclusions? | Mostly not. Two exceptions: region effects shrink a lot with only known-species attacks, and uncorrected activity labels weaken the surfing effect (0.32 to 0.43). |
| `06_shrunken_rates` | What are the fatality rates of small groups? | Empirical Bayes pulls extreme rates from small groups towards the average. |
| `06_group_tests` | Which countries and species differ? | At a 10% false discovery rate, 28 of 60 countries differ from the overall rate. Only 17 still do once attack years are allowed for. For species: 12 and 10 of 19. |
| `07_mca_scree` | How many dimensions are real? | 11 beat shuffled data, but the first two hold 86% of the corrected inertia. |
| `07_mca_map` | What types of attacks are there? | Dimension 1 separates well from poorly documented attacks. Dimension 2 separates large white sharks from small sharks, waders and the N Atlantic. Fatal attacks lie on the poorly documented side. |
| `08_role_of_interactions` | Why do boosted trees win? | Interactions. Without them, trees are no better than ridge. Ridge with all pairs nearly catches up. The largest pairs involve marine realm (with year, activity and age). |
| `08_trend_by_region` | What does the largest interaction look like? | Fatality fell from about 50% to 1% in the Temperate N Atlantic, but only from about 43% to 19% in the Central Indo-Pacific. |

## Link to the learning outcomes

| Learning outcome | Experiments |
|---|---|
| Analyse statistical problems and choose suitable methods | [Design choices](../docs/design_choices.md), 1, 5 |
| Apply and reflect on advanced methods | 3 (shrinkage), 4 (bootstrap), 6 (empirical Bayes, false discovery rate), 8 |
| Identify problems for multivariate techniques | 7 (MCA), 2–3 (many predictors at once) |
| Implement basic algorithms and interpret results | `src/logistic.py`, `src/inference.py`, `src/mca.py`, 2 |
| Summarise results in a report | The figures and tables here |
