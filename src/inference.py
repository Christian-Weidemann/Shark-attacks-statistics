"""Bootstrap, multiple testing and empirical Bayes, written from their definitions."""

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from scipy.optimize import minimize
from scipy.special import betaln
from threadpoolctl import threadpool_limits


# ---------- Running many fits ----------
def _single_thread(fn, *args):
    with threadpool_limits(1):        # one thread per worker, so workers do not compete
        return fn(*args)


def run_parallel(fn, tasks, jobs=-1):
    return Parallel(n_jobs=jobs, batch_size="auto")(delayed(_single_thread)(fn, *t) for t in tasks)


# ---------- Bootstrap ----------
def bootstrap_rows(n, seed, clusters=None):
    """Row numbers of one bootstrap sample. With ``clusters``, whole clusters are drawn."""
    rng = np.random.default_rng(seed)
    if clusters is None:
        return rng.integers(0, n, n)
    order = np.argsort(clusters, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(np.asarray(clusters)[order])) + 1)
    return np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])


def percentile_interval(draws, level=0.95):
    a = (1 - level) / 2
    return np.quantile(draws, [a, 1 - a], axis=0)


def bca_interval(estimate, draws, jackknife, level=0.95):
    """Bias-corrected and accelerated interval (Efron and Hastie, CASI, section 11.3)."""
    z0 = stats.norm.ppf(np.mean(draws < estimate))
    d = np.mean(jackknife) - jackknife
    a = np.sum(d**3) / (6 * np.sum(d**2) ** 1.5)
    z = stats.norm.ppf([(1 - level) / 2, (1 + level) / 2])
    q = stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    return np.quantile(draws, q), z0, a


# ---------- Proportions ----------
def wilson_interval(k, n, level=0.95):
    k, n = np.asarray(k, float), np.asarray(n, float)
    z = stats.norm.ppf((1 + level) / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return centre - half, centre + half


# ---------- Empirical Bayes ----------
def fit_beta_binomial(k, n):
    """Maximum-likelihood Beta(a, b) prior for group rates, from the counts themselves."""
    k, n = np.asarray(k, float), np.asarray(n, float)

    def negloglik(theta):
        m, s = 1 / (1 + np.exp(-theta[0])), np.exp(theta[1])
        a, b = m * s, (1 - m) * s
        return -np.sum(betaln(k + a, n - k + b) - betaln(a, b))

    p = k.sum() / n.sum()
    best = min((minimize(negloglik, [np.log(p / (1 - p)), s0], method="Nelder-Mead",
                         options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000}) for s0 in (0.0, 2.0, 4.0)),
               key=lambda r: r.fun)
    m, s = 1 / (1 + np.exp(-best.x[0])), np.exp(best.x[1])
    return m * s, (1 - m) * s


def shrink_rates(k, n, a, b, level=0.95):
    """Posterior mean and interval of each group's rate."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    q = (1 - level) / 2
    post = stats.beta(k + a, n - k + b)
    return post.mean(), post.ppf(q), post.ppf(1 - q)


# ---------- Tests ----------
def _poisson_binomial(p):
    """Probability of 0, 1, 2, ... deaths when attack i has its own fatality risk p[i]."""
    pmf = np.array([1.0])
    for pi in p:
        pmf = np.convolve(pmf, [1 - pi, pi])
    return pmf


def poisson_binomial_pvalue(k, p):
    """Two-sided exact p-value for k deaths when attack i has its own fatality risk p[i]."""
    pmf = _poisson_binomial(p)
    return float(min(1.0, 2 * min(pmf[: k + 1].sum(), pmf[k:].sum())))


def poisson_binomial_z(k, p):
    """z-value for k deaths: about N(0, 1) if the risks p are right. Counts half of P(k), because deaths are whole numbers."""
    pmf = _poisson_binomial(p)
    below, above = pmf[:k].sum() + pmf[k] / 2, pmf[k + 1:].sum() + pmf[k] / 2
    return float(stats.norm.ppf(below) if below < above else -stats.norm.ppf(above))


def bonferroni(p):
    """Adjusted p-values that control the chance of any false alarm."""
    return np.minimum(np.asarray(p, float) * len(p), 1)


def holm(p):
    """Like Bonferroni, but step-down: the i-th smallest p-value is multiplied by m - i + 1. Never weaker."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)), 1)
    return out


def local_fdr(z, pi0, mu, sd):
    """Probability that a group with this z-value does not differ, in the model of two_group_fdr."""
    null = pi0 * stats.norm.pdf(z)
    return null / (null + (1 - pi0) * stats.norm.pdf(z, mu, sd))


def two_group_fdr(z, tol=1e-7, max_iter=20000):
    """Two-group model f(z) = pi0 N(0, 1) + (1 - pi0) N(mu, sd^2), sd >= 1, fitted by EM.

    Returns (local false discovery rates, pi0, mu, sd). The local rate is the probability that a
    group with this z-value does not differ. Efron fits f with a smooth curve instead, but that
    needs hundreds of tests.
    """
    z = np.asarray(z, float)
    fits = []
    for pi0, mu, sd in ((0.5, 0.0, 3.0), (0.8, 0.0, 5.0), (0.5, 2.0, 2.0), (0.5, -2.0, 2.0)):
        old = -np.inf
        for _ in range(max_iter):
            null, other = np.log(pi0) + stats.norm.logpdf(z), np.log1p(-pi0) + stats.norm.logpdf(z, mu, sd)
            total = np.logaddexp(null, other)
            fdr = np.exp(null - total)                          # E step
            w = 1 - fdr                                         # M step
            pi0 = np.clip(fdr.mean(), 1e-6, 1 - 1e-6)
            mu = np.sum(w * z) / w.sum()
            sd = max(1.0, np.sqrt(np.sum(w * (z - mu) ** 2) / w.sum()))
            if total.sum() - old < tol:
                break
            old = total.sum()
        fits.append((total.sum(), fdr, float(pi0), float(mu), float(sd)))
    return max(fits, key=lambda f: f[0])[1:]


def benjamini_hochberg(p, q=0.10):
    """Return (rejected, adjusted p-values)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1)
    return out <= q, out
