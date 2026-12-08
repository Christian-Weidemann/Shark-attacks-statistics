# Source Code

## `data_handling.py`

Prepares `data/processed/shark_clean.csv` for regularized logistic regression, cross-validation, and bootstrapping without data leakage.


- **Loads & cleans the feature set (`load_shark_data`):** Keeps all 5,038 unprovoked rows and 40 predictors (excluding 4 duplicate `*_missing` flags and 2 all-zero species columns).
- **Locks category vocabularies (`get_fixed_categories`):** Fixes all categorical levels (including `"Unknown"`) so every CV fold and bootstrap resample produces the exact same columns in the same order.
- **Encodes & standardizes (`build_preprocessor`):**
  - Imputes missing numeric values with the median and missing categoricals with `"Unknown"`.
  - One-hot encodes categoricals and combines all features into a **63-column** numeric matrix.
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
