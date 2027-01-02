"""Criteria for choosing between models: AIC, BIC and description length.

All are on the scale of  -log-likelihood + penalty  (in nats: lower is better).

AIC/2        penalty k
BIC/2        penalty (k/2) log n. A two-part code that writes each of the k coefficients with
             precision 1/sqrt(n) has the same length, so two-part MDL is BIC.
NML (approx) penalty (k/2) log(1 / 2 pi) + log C,  C = integral of sqrt(det I(b)) over all b,
             where I(b) is the Fisher information of all n attacks (Rissanen, 1996). C measures how
             many clearly different sets of outcomes the model can describe.
"""

import numpy as np
from scipy.special import expit, gammaln, logsumexp


def log_bernoulli_complexity(n):
    """Exact log NML normaliser for one unknown probability and n yes/no outcomes. Used to check the approximation."""
    k = np.arange(n + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fit = np.where(k > 0, k * np.log(k / n), 0) + np.where(k < n, (n - k) * np.log1p(-k / n), 0)
    return float(logsumexp(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + fit))


def _root_information(A):
    """Return a function: coefficients (one row per particle) -> log sqrt(det I) and its gradient."""
    i, j = np.triu_indices(A.shape[1])
    pairs, count = A[:, i] * A[:, j], np.where(i == j, 1.0, 2.0)

    def f(B):
        p = expit(A @ B.T)
        W = p * (1 - p)
        info = np.empty((len(B), A.shape[1], A.shape[1]))
        info[:, i, j] = info[:, j, i] = W.T @ pairs
        values, vectors = np.linalg.eigh(info)
        ok = values[:, 0] > 1e-10                  # numerically singular: give it zero weight
        values = np.where(ok[:, None], values, 1.0)
        inverse = np.einsum("sij,sj,skj->sik", vectors, 1 / values, vectors)
        leverage = W * (pairs @ (inverse[:, i, j] * count).T)
        return np.where(ok, 0.5 * np.log(values).sum(1), -np.inf), 0.5 * (A.T @ (leverage * (1 - 2 * p))).T

    return f


def log_information_integral(X, particles=300, moves=4, leaps=8, seed=0):
    """log of the integral of sqrt(det I(b)) for logistic regression with an intercept.

    The integral has no formula, so it is estimated by annealing: particles start from a normal
    distribution (known integral) and move to the target in small steps. Each step multiplies the
    estimate by the average weight, resamples, and moves the particles with Hamiltonian Monte Carlo.
    """
    rng = np.random.default_rng(seed)
    A = np.column_stack([np.ones(len(X)), X])
    Q = np.linalg.qr(A)[0]                         # the integral is the same for any basis of the columns,
    A = Q * np.sqrt(len(Q))                        # and orthogonal columns are easier to sample
    k, target = A.shape[1], _root_information(A)
    precision = (A * ((Q**2).sum(1) / 4)[:, None]).T @ A     # curvature at b = 0, approximately
    root = np.linalg.cholesky(np.linalg.inv(precision))
    constant = -np.linalg.slogdet(root)[1] - k / 2 * np.log(2 * np.pi)

    def start(b):
        return constant - 0.5 * np.einsum("ij,jk,ik->i", b, precision, b), -b @ precision

    b = rng.standard_normal((particles, k)) @ root.T
    f, g = target(b)
    f0, g0 = start(b)
    t, log_integral, size = 0.0, 0.0, 0.3
    while t < 1:
        gap = f - f0

        def effective_share(dt):
            w = np.exp(dt * (gap - gap.max()))
            return w.sum() ** 2 / (w**2).sum() / particles

        low, high = 0.0, 1 - t                     # largest step that keeps half of the particles useful
        if effective_share(high) >= 0.5:
            dt = high
        else:
            for _ in range(30):
                mid = (low + high) / 2
                low, high = (mid, high) if effective_share(mid) > 0.5 else (low, mid)
            dt = low
        w = np.exp(dt * (gap - gap.max()))
        log_integral += dt * gap.max() + np.log(w.mean())
        t = 1.0 if dt == 1 - t else t + dt
        pick = np.minimum(np.searchsorted(np.cumsum(w / w.sum()), (rng.random() + np.arange(particles)) / particles),
                          particles - 1)
        state = [v[pick] for v in (b, f, g, f0, g0)]
        scale = np.linalg.cholesky(np.cov(state[0].T).reshape(k, k) + 1e-9 * np.eye(k))
        for _ in range(moves):
            momentum = rng.standard_normal((particles, k))
            e, new, p = size * rng.uniform(0.7, 1.3), state, momentum
            for _ in range(leaps):
                p = p + e / 2 * (t * new[2] + (1 - t) * new[4]) @ scale
                position = new[0] + e * p @ scale.T
                new = [position, *target(position), *start(position)]
                p = p + e / 2 * (t * new[2] + (1 - t) * new[4]) @ scale
            change = t * (new[1] - state[1]) + (1 - t) * (new[3] - state[3]) + 0.5 * (momentum**2 - p**2).sum(1)
            accept = np.log(rng.random(particles)) < np.nan_to_num(change, nan=-np.inf)
            state = [np.where(accept.reshape(-1, *[1] * (v.ndim - 1)), v, old) for v, old in zip(new, state)]
            size = min(1.0, size * np.exp(0.5 * (accept.mean() - 0.75)))
        b, f, g, f0, g0 = state
    return float(log_integral)


def nml_penalty(log_integral, k):
    return log_integral - k / 2 * np.log(2 * np.pi)
