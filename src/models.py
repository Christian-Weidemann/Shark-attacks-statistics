"""Fit a design and a penalised model together, and choose the penalty by cross-validation."""

import numpy as np
from scipy.special import expit
from sklearn.base import clone

from src.design import SharkDesign
from src.logistic import deviance, fit_elastic_net, fit_ridge, linear_predictor

LAMBDAS = np.logspace(3, -2, 26)      # strongest penalty first, so each fit starts from the last


def make_folds(y, k, seed, ids=None):
    """Fold number per row, balanced on the outcome.

    Rows with the same id always share a fold. The id is the event group (country and month), so
    victims of one incident, and copies of one attack in a bootstrap sample, never sit on both sides.
    """
    y = np.asarray(y)
    ids = np.arange(len(y)) if ids is None else np.asarray(ids)
    unique, first = np.unique(ids, return_index=True)
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(unique), int)
    for label in (0, 1):
        members = rng.permutation(np.flatnonzero(y[first] == label))
        fold_of[members] = np.arange(len(members)) % k
    return fold_of[np.searchsorted(unique, ids)]


class PenalisedLogistic:
    """Design + logistic model. ``lam=None`` means: choose the penalty by k-fold CV deviance.

    alpha: 0 = ridge, 1 = lasso, between = elastic net. ``lam=0`` gives maximum likelihood.
    free_year: leave the year columns unpenalised (see docs/design_choices.md).
    """

    def __init__(self, design=None, alpha=0.0, lam=None, lambdas=LAMBDAS, folds=5, seed=0, free_year=True):
        self.design = SharkDesign() if design is None else design
        self.alpha, self.lam, self.lambdas = alpha, lam, lambdas
        self.folds, self.seed, self.free_year = folds, seed, free_year

    def penalty_factor(self, names):
        return np.array([0.0 if self.free_year and str(n).startswith("year") else 1.0 for n in names])

    def _path(self, Z, y, lambdas, names):
        """Coefficients for each penalty, each fit started from the previous one."""
        out, beta = [], None
        pf = self.penalty_factor(names)
        for lam in lambdas:
            if self.alpha == 0:
                beta, self.converged_ = fit_ridge(Z, y, lam, penalty_factor=pf, start=beta)
            else:
                beta, self.converged_ = fit_elastic_net(Z, y, lam, self.alpha, penalty_factor=pf, start=beta)
            out.append(beta)
        return out

    def cv_curve(self, X, y, ids=None):
        """Mean deviance per attack, one row per fold and one column per penalty."""
        y = np.asarray(y, float)
        fold = make_folds(y, self.folds, self.seed, ids)
        curve = np.empty((self.folds, len(self.lambdas)))
        for k in range(self.folds):
            train, test = fold != k, fold == k
            d = clone(self.design).fit(X[train])
            Z, Zt = d.transform(X[train]), d.transform(X[test])
            for j, beta in enumerate(self._path(Z, y[train], self.lambdas, d.columns_)):
                curve[k, j] = deviance(y[test], linear_predictor(Zt, beta)) / test.sum()
        return curve

    def fit(self, X, y, ids=None):
        y = np.asarray(y, float)
        if self.lam is None:
            self.cv_curve_ = self.cv_curve(X, y, ids)
            best = int(self.cv_curve_.mean(axis=0).argmin())
            self.at_edge_ = best in (0, len(self.lambdas) - 1)
            path = self.lambdas[: best + 1]
        else:
            path = [self.lam]
        self.design_ = clone(self.design).fit(X)
        self.beta_ = self._path(self.design_.transform(X), y, path, self.design_.columns_)[-1]
        self.lam_ = path[-1]
        return self

    def logit(self, X):
        return linear_predictor(self.design_.transform(X), self.beta_)

    def predict_proba(self, X):
        return expit(self.logit(X))
