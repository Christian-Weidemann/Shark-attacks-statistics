"""Turn the cleaned columns into a model matrix.

Everything that learns from data (means, scales, spline knots, rare species) sits in one
scikit-learn transformer, so it is refitted inside every fold and bootstrap sample.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import SplineTransformer

from src.data_handling import binary_features, categorical_features

SPECIES = [c for c in binary_features if c.startswith("sp_")]
ACTIVITIES = [c for c in binary_features if c.startswith("act_")]

LEVELS = {
    "time_of_day": ["morning", "midday", "afternoon", "evening", "night", "Unknown"],
    "marine_realm": [
        "Temperate Northern Atlantic", "Temperate Australasia", "Central Indo-Pacific",
        "Temperate Southern Africa", "Tropical Atlantic", "Eastern Indo-Pacific",
        "Western Indo-Pacific", "Temperate Northern Pacific", "Tropical Eastern Pacific",
        "Temperate South America", "Unknown"],
    "sex": ["M", "F", "Unknown"],
    "age_band": ["18-24", "0-9", "10-17", "25-34", "35-49", "50+", "Unknown"],
}
FACTORS = ["year", "season", "time_of_day", "marine_realm", "sex", "age_band", "act"]
assert set(LEVELS) == set(categorical_features)


class SharkDesign(BaseEstimator, TransformerMixin):
    """Build the model matrix.

    shark      : add species and shark size (the "full" model)
    year       : "spline" (cubic, 5 quantile knots), "linear", or None
    only_year  : keep nothing but year (a reference model)
    reference  : drop the first level of each factor (needed without a penalty)
    scale_all  : also standardise the 0/1 columns
    interactions: add the product of every pair of columns from two different factors
    min_species: species with fewer training rows than this are pooled into one column
    """

    def __init__(self, shark=False, year="spline", only_year=False, reference=False,
                 scale_all=False, interactions=False, min_species=20):
        self.shark = shark
        self.year = year
        self.only_year = only_year
        self.reference = reference
        self.scale_all = scale_all
        self.interactions = interactions
        self.min_species = min_species

    def fit(self, X, y=None):
        if self.year == "spline":
            self.spline_ = SplineTransformer(n_knots=5, degree=3, knots="quantile",
                                             include_bias=False)
            self.spline_.fit(X[["year"]].to_numpy(float))
        self.numeric_ = [] if self.only_year else ["season_sin", "season_cos"]
        if self.shark and not self.only_year:
            self.numeric_ = self.numeric_ + ["log_shark_size"]
        cols = self.numeric_ + (["year"] if self.year == "linear" else [])
        self.mean_ = X[cols].mean()
        self.sd_ = X[cols].std(ddof=0).replace(0, 1.0)
        self.rare_ = [c for c in SPECIES if X[c].sum() < self.min_species]
        Z = self._encode(X)
        if self.interactions:
            factor = [next((f for f in FACTORS if c.startswith(f)), c) for c in Z.columns]
            V = Z.to_numpy()
            self.pairs_ = [(i, j) for i in range(V.shape[1]) for j in range(i)
                           if factor[i] != factor[j] and np.count_nonzero(V[:, i] * V[:, j]) >= 5]
            Z = self._add_pairs(Z)
        self.columns_ = list(Z.columns)
        self.all_mean_, self.all_sd_ = Z.mean(), Z.std(ddof=0).replace(0, 1.0)
        return self

    def _add_pairs(self, Z):
        V, names = Z.to_numpy(), list(Z.columns)
        i, j = np.array(self.pairs_).T
        products = pd.DataFrame(V[:, i] * V[:, j], index=Z.index,
                                columns=[f"{names[a]} x {names[b]}" for a, b in self.pairs_])
        # The main effects keep their names; "int:" tells the model to penalise year products
        return pd.concat([Z, products.add_prefix("int:")], axis=1)

    def _encode(self, X):
        parts = {}
        if self.year == "spline":
            B = self.spline_.transform(X[["year"]].to_numpy(float))
            parts.update({f"year_s{k + 1}": B[:, k] for k in range(B.shape[1])})
        # Mean imputation followed by standardising puts a missing value at exactly 0
        for c in self.mean_.index:
            parts[c] = ((X[c] - self.mean_[c]) / self.sd_[c]).fillna(0).to_numpy()
        if not self.only_year:
            for col, levels in LEVELS.items():
                values = X[col].fillna("Unknown").to_numpy()
                for level in levels[1:] if self.reference else levels:
                    parts[f"{col}={level}"] = (values == level).astype(float)
            for c in ["season_missing", "activity_missing", *ACTIVITIES]:
                parts[c] = X[c].to_numpy(float)
            if self.shark:
                for c in ["shark_size_m_missing", "species_missing"]:
                    parts[c] = X[c].to_numpy(float)
                for c in SPECIES:   # a rare species keeps its column, filled with zeros
                    parts[c] = np.zeros(len(X)) if c in self.rare_ else X[c].to_numpy(float)
                parts["sp_other_rare"] = X[self.rare_].max(axis=1).to_numpy(float) if self.rare_ else np.zeros(len(X))
                if self.reference:   # constant columns cannot be estimated without a penalty
                    parts = {k: v for k, v in parts.items() if k not in self.rare_}
        return pd.DataFrame(parts, index=X.index)

    def transform(self, X):
        Z = self._encode(X)
        if self.interactions:
            Z = self._add_pairs(Z)
        Z = Z[self.columns_]
        if self.scale_all:
            Z = (Z - self.all_mean_) / self.all_sd_
        return Z.to_numpy(float)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)
