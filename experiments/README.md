# Experiments

```
pip install -r requirements.txt
python src/data_cleaning.py              # only if the cleaning changed; needs data/source_data/GSAF5.xls
python experiments/run_all.py            # about 35 minutes; --quick shortens the bootstrap
python experiments/02_baseline_logistic.py   # or run one experiment
python -m pytest tests                   # checks the cleaning rules and our algorithms
```

Figures go to `results/figures/` and tables to `results/tables/`. See [results/README.md](../results/README.md) for what each one shows, and [docs/design_choices.md](../docs/design_choices.md) for the reasons behind the methods. All random steps use fixed seeds.

| Script | Question | Time (4 cores) |
|---|---|---|
| `01_describe_data.py` | What does the data look like? | seconds |
| `02_baseline_logistic.py` | Which factors go with a fatal outcome? | seconds |
| `03_model_comparison.py` | Does shrinkage help, and is a linear model enough? | 7 min |
| `04_bootstrap.py` | How certain are the estimates? | 6 min |
| `05_sensitivity.py` | Do the conclusions survive other choices? | 1 min |
| `06_group_effects.py` | Which countries and species really differ, and does the testing rule matter? | 1 min |
| `07_multivariate.py` | What types of attacks are there? | seconds |
| `08_interactions.py` | Which factors work together? | 1–2 min |
| `09_model_selection.py` | Which factors are worth including? AIC, BIC, MDL, approximated NML | 15 min |

## Our own algorithms (`src/`)

| File | Contents |
|---|---|
| `data_cleaning.py`, `data_handling.py` | Raw data to clean data to numbers, see [src/README.md](../src/README.md) |
| `analysis_data.py` | Loads the encoded data and adds the groups for cross-validation |
| `design.py` | Builds the predictor matrix inside each fold |
| `logistic.py` | Logistic regression: Newton/IRLS, ridge, lasso, elastic net, effective degrees of freedom |
| `models.py` | Cross-validation for the penalty |
| `inference.py` | Bootstrap, BCa, Wilson intervals, Bonferroni, Holm, Benjamini-Hochberg, two-group model, beta-binomial empirical Bayes |
| `model_selection.py` | NML, approximated for logistic models |
| `mca.py` | Multiple correspondence analysis by singular value decomposition |
| `effects.py`, `plotting.py` | Odds-ratio comparisons, example cases, figure style |

The experiments use the encoding from `data_handling.py`, but not its `build_preprocessor`: `design.py` pools rare species and leaves 0/1 columns unscaled.

**Use of AI:** Claude (Anthropic) wrote the code in `experiments/`, `tests/` and the files in the table above, following the group's research design. It rewrote `data_cleaning.py` and the encoding in `data_handling.py` in December 2026, based on the group's versions.
