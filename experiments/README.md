# Experiments

```
pip install -r requirements.txt
python experiments/run_all.py            # about 20 minutes; --quick shortens the bootstrap
python experiments/02_baseline_logistic.py   # or run one experiment
python -m pytest tests                   # checks our algorithms against known results
```

Figures go to `results/figures/` and tables to `results/tables/`. See [results/README.md](../results/README.md) for what each one shows, and [docs/design_choices.md](../docs/design_choices.md) for the reasons behind the methods. All random steps use fixed seeds.

| Script | Question | Time (4 cores) |
|---|---|---|
| `01_describe_data.py` | What does the data look like? | seconds |
| `02_baseline_logistic.py` | Which factors go with a fatal outcome? | seconds |
| `03_model_comparison.py` | Does shrinkage help, and is a linear model enough? | 7 min |
| `04_bootstrap.py` | How certain are the estimates? | 6 min |
| `05_sensitivity.py` | Do the conclusions survive other choices? | 2 min |
| `06_group_effects.py` | Which countries and species really differ? | seconds |
| `07_multivariate.py` | What types of attacks are there? | seconds |
| `08_interactions.py` | Which factors work together? | 1–2 min |

## Our own algorithms (`src/`)

| File | Contents |
|---|---|
| `analysis_data.py` | Loads the data and corrects four labelling errors |
| `design.py` | Builds the predictor matrix inside each fold |
| `logistic.py` | Logistic regression: Newton/IRLS, ridge, lasso, elastic net, effective degrees of freedom |
| `models.py` | Cross-validation for the penalty |
| `inference.py` | Bootstrap, BCa, Wilson intervals, Benjamini-Hochberg, beta-binomial empirical Bayes |
| `mca.py` | Multiple correspondence analysis by singular value decomposition |
| `effects.py`, `plotting.py` | Odds-ratio comparisons, example cases, figure style |

`data_handling.py` is the group's earlier preprocessing and is not used here.

**Use of AI:** Claude (Anthropic) wrote the code in `experiments/`, `tests/` and the files in the table above, following the group's research design.
