"""Data loading, feature schema, and preprocessing utilities for GSAF fatality modeling.

Currently implemented:
- Step 1: Data loading, explicit feature schema, and fixed category extraction.
- Step 2: Preprocessing pipeline (imputation, fixed-category one-hot encoding, and glmnet-style standardization).
"""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = (Path(__file__).resolve().parent.parent / "data" / "processed" / "shark_clean.csv")


numeric_features = ["year", "log_shark_size", "season_sin", "season_cos"]

categorical_features = ["time_of_day", "marine_realm", "sex", "age_band"]

binary_features = [
    # Non-duplicated missingness indicators (categorical columns get an "Unknown"
    # level instead, so sex_missing, age_missing, time_of_day_missing, and
    # marine_realm_missing are omitted to avoid exact duplicate columns).
    "season_missing", "shark_size_m_missing", "activity_missing", "species_missing",

    # Activity multi-label indicators
    "act_diving", "act_fishing","act_other", "act_spearfishing",
    "act_surfing", "act_swimming", "act_wading",

    # Non-empty species multi-label indicators (sp_bluntnose_sixgill and
    # sp_great_hammerhead have zero occurrences across all 5,038 rows).
    "sp_basking", "sp_blacktip", "sp_blacktip_reef", "sp_blue", "sp_broadnose_sevengill",
    "sp_bronze_whaler", "sp_bull", "sp_caribbean_reef", "sp_dusky", "sp_galapagos", "sp_gray_reef",
    "sp_lemon", "sp_nurse", "sp_oceanic_whitetip", "sp_sand_tiger", "sp_shortfin_mako", "sp_silky",
    "sp_spinner", "sp_tiger", "sp_white", "sp_wobbegong"]


ALL_MODEL_FEATURES = (numeric_features + categorical_features + binary_features)


def load_shark_data(csv_path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the cleaned GSAF dataset and return model features X and binary target y.
  
    X: DataFrame containing only ``ALL_MODEL_FEATURES`` in canonical order.
    y: Integer Series with ``1`` for fatal and ``0`` for non-fatal.
    """

    df = pd.read_csv(csv_path)
    X = df[ALL_MODEL_FEATURES].copy()

    y_mapped = df["fatal"].map({"N": 0, "Y": 1})
    y = y_mapped.astype(int)

    return X, y


def get_fixed_categories(X: pd.DataFrame, cat_features = categorical_features,
    unknown_label = "Unknown") -> list[list[str]]:
    
    """Extract sorted category lists per categorical column, including ``unknown_label``.

    Fixing the category vocabulary once from the full dataset ensures that
    ``OneHotEncoder(categories=...)`` always emits the exact same columns in the
    exact same order—even if a rare category is absent in a bootstrap resample.
    """

    categories_per_col = []
    for col in cat_features:
        
        levels = sorted(X[col].dropna().astype(str).unique().tolist())
        if unknown_label not in levels:
            levels.append(unknown_label)
        
        categories_per_col.append(levels)

    return categories_per_col


def build_preprocessor(
    fixed_categories = None,
    standardize = True,
    drop_first = False,
) -> Pipeline:
    """Preprocessing pipeline with standardization.

    - Numeric features: median imputation (fitted per training fold / bootstrap).
    - Categorical features: + fixed-category one-hot encoding.
    - Binary features: passed through unchanged (Already encoded correctly).

    - StandardScaler applied to ALL encoded columns (numeric, one-hot, and binary).
    """


    # Fill Nan for numerical features
    numeric_transformer = SimpleImputer(strategy="median")


    # Fill Nan with "Unknown", then one-hot encode
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(
            categories=fixed_categories if fixed_categories is not None else "auto",
            drop="first" if drop_first else None,
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    encoder = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
            ("bin", "passthrough", binary_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps = [("encode", encoder)]
    if standardize:
        steps.append(("scale", StandardScaler()))

    return Pipeline(steps)
