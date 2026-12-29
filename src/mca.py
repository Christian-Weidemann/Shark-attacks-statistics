"""Multiple correspondence analysis (PCA for categorical data) from a singular value decomposition."""

import numpy as np
import pandas as pd


class MCA:
    def fit(self, X: pd.DataFrame):
        """X: one categorical column per variable, no missing values."""
        self.q_ = X.shape[1]
        Z = pd.get_dummies(X, prefix_sep="=").astype(float)
        self.columns_ = Z.columns
        P = Z.to_numpy() / Z.to_numpy().sum()
        r, c = P.sum(axis=1), P.sum(axis=0)
        S = (P - np.outer(r, c)) / np.sqrt(np.outer(r, c))      # standardised residuals
        U, s, Vt = np.linalg.svd(S, full_matrices=False)
        keep = s > 1e-9
        self.singular_values_ = s[keep]
        self.eigenvalues_ = s[keep] ** 2
        self.mass_ = c
        self.rows_ = U[:, keep] * s[keep] / np.sqrt(r)[:, None]
        self.categories_ = pd.DataFrame(Vt[keep].T * s[keep] / np.sqrt(c)[:, None], index=Z.columns)
        self.contributions_ = pd.DataFrame(Vt[keep].T ** 2, index=Z.columns)
        return self

    def benzecri(self):
        """Share of inertia per dimension after Benzecri's correction, which removes the part
        that comes only from coding each variable as several 0/1 columns."""
        lam = self.eigenvalues_[self.eigenvalues_ > 1 / self.q_]
        adjusted = (self.q_ / (self.q_ - 1) * (lam - 1 / self.q_)) ** 2
        return adjusted / adjusted.sum()

    def project_group(self, mask):
        """Place a group of rows on the map without letting it shape the map."""
        return self.rows_[np.asarray(mask)].mean(axis=0) / self.singular_values_


def permuted_eigenvalues(X, seed):
    """Eigenvalues after shuffling each column on its own, which breaks every association."""
    rng = np.random.default_rng(seed)
    shuffled = pd.DataFrame({c: rng.permutation(X[c].to_numpy()) for c in X})
    return MCA().fit(shuffled).eigenvalues_
