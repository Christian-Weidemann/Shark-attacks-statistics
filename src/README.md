# Source Code

From raw data to model input:

1. `data_cleaning.py`: `GSAF5.xls` → `data/processed/shark_clean.csv` (readable values, no encoding)
2. `data_handling.py`: clean values → numbers for the models

## `data_cleaning.py`

Run `python src/data_cleaning.py`. The columns and the privacy rules are described in [data/processed/README.md](../data/processed/README.md).

- **One rule for unclear values:** a value is kept only if every reading of the raw text gives the same clean value. Otherwise it is missing.
- **One small function per column** (`clean_year`, `clean_activity`, ...). `tests/test_cleaning.py` checks each one on typical raw values.
- **New countries stop the script** with a message, so nothing is mapped by accident.

## `data_handling.py`

Prepares `shark_clean.csv` for regularized logistic regression, cross-validation, and bootstrapping without data leakage.

- **Encodes (`encode_features`):** 0/1 columns for activity and species, season as sine and cosine, log shark size, decade, and missing flags. Nothing is estimated from the data, so this is safe before splitting.
- **Loads the feature set (`load_shark_data`):** returns the model features `X` and the outcome `y` (1 = fatal).
- **Locks category vocabularies (`get_fixed_categories`):** Fixes all categorical levels (including `"Unknown"`) so every CV fold and bootstrap resample produces the exact same columns in the same order.
- **Imputes & standardizes (`build_preprocessor`):**
  - Imputes missing numeric values with the median and missing categoricals with `"Unknown"`.
  - One-hot encodes categoricals and combines all features into a **71-column** numeric matrix.
  - Standardizes every column (`glmnet`-style) inside each training fold / bootstrap sample:

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

where $\mu_j$ and $\sigma_j$ are the mean and standard deviation of column $j$.

### Basic usage
```python
from src.data_handling import load_shark_data, get_fixed_categories, build_preprocessor

X, y = load_shark_data()
prep = build_preprocessor(fixed_categories=get_fixed_categories(X))
Z = prep.fit_transform(X)
```

The other files are listed in [experiments/README.md](../experiments/README.md).
