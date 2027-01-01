"""Data loading, feature schema, and preprocessing utilities for GSAF fatality modeling.

Takes over where data_cleaning.py stops: shark_clean.csv holds clean, readable values, and
everything that turns them into numbers for a model happens here.

- Step 1: Data loading, explicit feature schema, and fixed category extraction.
- Step 2: Encoding that learns nothing from the data (0/1 columns, season as a cycle, log size).
- Step 3: Preprocessing pipeline (imputation, fixed-category one-hot encoding, and glmnet-style standardization).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = (Path(__file__).resolve().parent.parent / "data" / "processed" / "shark_clean.csv")


numeric_features = ["year", "log_shark_size", "season_sin", "season_cos"]

categorical_features = ["time_of_day", "marine_realm", "sex", "age_band"]

ACTIVITY_LEVELS = ["diving", "fishing", "other", "spearfishing", "surfing", "swimming", "wading"]

SPECIES_LEVELS = [
    "angel", "basking", "blacktip", "blacktip reef", "blue", "bluntnose sixgill", "broadnose sevengill",
    "bronze whaler", "bull", "caribbean reef", "cookiecutter", "dusky", "galapagos", "gray reef", "hammerhead",
    "lemon", "nurse", "oceanic whitetip", "porbeagle", "sand tiger", "sandbar", "shortfin mako", "silky",
    "silvertip", "spinner", "tiger", "white", "whitetip reef", "wobbegong"]


def dummy_name(prefix, level):
    return f"{prefix}_{level.replace(' ', '_')}"


binary_features = [
    # Non-duplicated missingness indicators (categorical columns get an "Unknown"
    # level instead, so flags for sex, age_band, time_of_day and marine_realm would
    # be exact duplicates of that level).
    "season_missing", "shark_size_m_missing", "activity_missing", "species_missing",
    # An attack can have several activities or several possible species
    *[dummy_name("act", a) for a in ACTIVITY_LEVELS],
    *[dummy_name("sp", s) for s in SPECIES_LEVELS]]


ALL_MODEL_FEATURES = (numeric_features + categorical_features + binary_features)


def multi_label_dummies(column, levels, prefix) -> pd.DataFrame:
    """0/1 column per level for text such as "surfing, wading". Fails on a label that is not in ``levels``."""
    labels = column.fillna("").str.split(", ")
    unknown = {x for row in labels for x in row} - set(levels) - {""}
    if unknown:
        raise ValueError(f"Labels without a column: {sorted(unknown)}")
    return pd.DataFrame({dummy_name(prefix, v): [int(v in row) for row in labels] for v in levels}, index=column.index)


def encode_features(df) -> pd.DataFrame:
    """Add the numeric model columns to the clean table.

    Nothing here is estimated from the data, so it is safe to do before splitting into folds.
    Imputation, scaling and one-hot encoding come later, inside each fold.
    """
    df = df.copy()
    df["y"] = df["fatal"].map({"N": 0, "Y": 1}).astype(int)
    df["decade"] = df["year"] // 10 * 10
    df["log_shark_size"] = np.log(df["shark_size_m"])     # size effects are likely multiplicative

    # Season as a point on a circle, so that December and January are neighbours
    angle = 2 * np.pi * (df["local_month"] - 1) / 12
    df["season_sin"], df["season_cos"] = np.sin(angle), np.cos(angle)

    for flag, col in {"season_missing": "local_month", "shark_size_m_missing": "shark_size_m",
                      "activity_missing": "activity", "species_missing": "species"}.items():
        df[flag] = df[col].isna().astype(int)

    return df.join(multi_label_dummies(df["activity"], ACTIVITY_LEVELS, "act")).join(
        multi_label_dummies(df["species"], SPECIES_LEVELS, "sp"))


def load_shark_data(csv_path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the cleaned GSAF dataset and return model features X and binary target y.
  
    X: DataFrame containing only ``ALL_MODEL_FEATURES`` in canonical order.
    y: Integer Series with ``1`` for fatal and ``0`` for non-fatal.
    """

    df = encode_features(pd.read_csv(csv_path))

    return df[ALL_MODEL_FEATURES].copy(), df["y"]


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
