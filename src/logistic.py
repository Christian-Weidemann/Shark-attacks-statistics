"""Logistic regression written from scratch with NumPy.

* ``fit_ridge``       Newton's method (IRLS). lam = 0 gives maximum likelihood.
* ``fit_elastic_net`` accelerated proximal gradient (FISTA), for lasso and elastic net.

Both minimise  -loglik(b) + lam * [ (1 - alpha)/2 * sum(b^2) + alpha * sum(|b|) ]
with an unpenalised intercept. ``penalty_factor`` scales lam per column (0 = no penalty). For ridge, lam equals 1/C in scikit-learn.
"""

import numpy as np
from scipy.special import expit


def _with_intercept(X):
    return np.column_stack([np.ones(len(X)), X])


def deviance(y, eta):
    """-2 * log-likelihood, computed from the linear predictor."""
    return 2 * np.sum(np.logaddexp(0, eta) - y * eta)


def fit_ridge(X, y, lam=0.0, penalty_factor=None, start=None, tol=1e-8, max_iter=60):
    """Return (coefficients with intercept first, converged)."""
    A = _with_intercept(X)
    pf = np.ones(X.shape[1]) if penalty_factor is None else np.asarray(penalty_factor, float)
    P = np.r_[0.0, lam * pf]
    if start is None:
        beta = np.zeros(A.shape[1])
        beta[0] = np.log(y.mean() / (1 - y.mean()))
    else:
        beta = start.copy()

    def objective(b):
        return deviance(y, A @ b) / 2 + 0.5 * np.sum(P * b**2)

    current = objective(beta)
    for _ in range(max_iter):
        p = expit(A @ beta)
        W = p * (1 - p)
        grad = A.T @ (y - p) - P * beta
        H = (A * W[:, None]).T @ A
        H[np.diag_indices_from(H)] += P + 1e-10
        step = np.linalg.solve(H, grad)
        size = 1.0
        while True:                                   # halve the step if it overshoots
            new = objective(beta + size * step)
            if new <= current + 1e-10 or size < 1e-6:
                break
            size /= 2
        beta = beta + size * step
        done = abs(current - new) < tol * (abs(new) + 1)
        current = new
        if done:
            return beta, True
    return beta, False


def covariance(X, beta):
    """Inverse Fisher information: the usual large-sample covariance without a penalty."""
    A = _with_intercept(X)
    p = expit(A @ beta)
    H = (A * (p * (1 - p))[:, None]).T @ A
    return np.linalg.inv(H)


def effective_df(X, beta, lam, penalty_factor=None):
    """trace[(H + P)^-1 H], P = diag of penalties: the number of parameters ridge effectively uses."""
    A = _with_intercept(X)
    p = expit(A @ beta)
    H = (A * (p * (1 - p))[:, None]).T @ A
    pf = np.ones(X.shape[1]) if penalty_factor is None else np.asarray(penalty_factor, float)
    P = np.diag(np.r_[0.0, lam * pf])
    return float(np.trace(np.linalg.solve(H + P + 1e-10 * np.eye(len(H)), H)))


def fit_elastic_net(X, y, lam, alpha=1.0, penalty_factor=None, start=None, tol=1e-5, max_iter=3000):
    """Return (coefficients with intercept first, converged)."""
    A = _with_intercept(X)
    pf = np.ones(X.shape[1]) if penalty_factor is None else np.asarray(penalty_factor, float)
    l2 = np.r_[0.0, lam * (1 - alpha) * pf]
    l1 = np.r_[0.0, lam * alpha * pf]
    step = 1.0 / (0.25 * np.linalg.eigvalsh(A.T @ A)[-1] + l2.max())
    if start is None:
        beta = np.zeros(A.shape[1])
        beta[0] = np.log(y.mean() / (1 - y.mean()))
    else:
        beta = start.copy()
    z, t = beta.copy(), 1.0
    for _ in range(max_iter):
        grad = A.T @ (expit(A @ z) - y) + l2 * z
        new = z - step * grad
        new = np.sign(new) * np.maximum(np.abs(new) - step * l1, 0)   # soft threshold
        if np.dot(z - new, new - beta) > 0:                           # restart the momentum
            t, z = 1.0, new.copy()
        else:
            t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
            z = new + (t - 1) / t_new * (new - beta)
            t = t_new
        done = np.max(np.abs(new - beta)) < tol
        beta = new
        if done:
            return beta, True
    return beta, False


def linear_predictor(X, beta):
    return beta[0] + X @ beta[1:]
