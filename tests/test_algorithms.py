"""Check the hand-written algorithms against trusted libraries. Run: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import inference as inf
from src.logistic import covariance, deviance, fit_elastic_net, fit_ridge
from src.mca import MCA
from src.models import make_folds


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(800, 6))
    X[:, 5] = rng.random(800) < 0.2
    eta = -1 + X @ np.array([1, -0.5, 0, 0.3, 0, 0.8])
    return X, (rng.random(800) < 1 / (1 + np.exp(-eta))).astype(float)


def test_maximum_likelihood_matches_statsmodels(data):
    import statsmodels.api as sm
    X, y = data
    ref = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    beta, ok = fit_ridge(X, y, 0)
    assert ok
    np.testing.assert_allclose(beta, ref.params, atol=1e-5)
    np.testing.assert_allclose(np.sqrt(np.diag(covariance(X, beta))), ref.bse, rtol=1e-4)


@pytest.mark.parametrize("lam", [0.1, 5, 100])
def test_ridge_matches_sklearn(data, lam):
    from sklearn.linear_model import LogisticRegression
    X, y = data
    ref = LogisticRegression(C=1 / lam, tol=1e-10, max_iter=10000).fit(X, y)
    beta, _ = fit_ridge(X, y, lam)
    np.testing.assert_allclose(beta, np.r_[ref.intercept_, ref.coef_[0]], atol=1e-4)


@pytest.mark.parametrize("lam,alpha", [(5, 1.0), (20, 1.0), (20, 0.5)])
def test_elastic_net_satisfies_optimality(data, lam, alpha):
    """At the optimum the gradient of the smooth part must balance the L1 penalty."""
    X, y = data
    beta, _ = fit_elastic_net(X, y, lam, alpha, tol=1e-10, max_iter=20000)
    p = 1 / (1 + np.exp(-(beta[0] + X @ beta[1:])))
    g = X.T @ (p - y) + lam * (1 - alpha) * beta[1:]
    on = beta[1:] != 0
    np.testing.assert_allclose(g[on], -lam * alpha * np.sign(beta[1:][on]), atol=1e-3)
    assert (np.abs(g[~on]) <= lam * alpha + 1e-3).all()
    assert abs((p - y).sum()) < 1e-3


def test_elastic_net_without_l1_is_ridge(data):
    X, y = data
    np.testing.assert_allclose(fit_elastic_net(X, y, 5, 0.0, tol=1e-11, max_iter=20000)[0], fit_ridge(X, y, 5)[0], atol=1e-5)


def test_benjamini_hochberg_and_wilson():
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.proportion import proportion_confint
    p = np.random.default_rng(0).random(50) ** 3
    reject, adjusted = inf.benjamini_hochberg(p, 0.1)
    ref = multipletests(p, 0.1, "fdr_bh")
    np.testing.assert_array_equal(reject, ref[0])
    np.testing.assert_allclose(adjusted, ref[1])
    np.testing.assert_allclose(inf.wilson_interval(7, 40), proportion_confint(7, 40, method="wilson"))


def test_poisson_binomial_reduces_to_binomial():
    lower, upper = stats.binom.cdf(3, 20, 0.3), stats.binom.sf(2, 20, 0.3)
    assert inf.poisson_binomial_pvalue(3, np.full(20, 0.3)) == pytest.approx(min(1, 2 * min(lower, upper)))


def test_beta_binomial_recovers_the_prior():
    rng = np.random.default_rng(2)
    n = rng.integers(5, 200, 3000)
    a, b = inf.fit_beta_binomial(rng.binomial(n, rng.beta(2, 6, 3000)), n)
    assert a == pytest.approx(2, rel=0.1) and b == pytest.approx(6, rel=0.1)


def test_bca_matches_scipy():
    x = np.random.default_rng(3).exponential(size=60)
    draws = np.array([x[inf.bootstrap_rows(60, s)].mean() for s in range(20000)])
    jack = np.array([np.delete(x, i).mean() for i in range(60)])
    ours, _, _ = inf.bca_interval(x.mean(), draws, jack)
    ref = stats.bootstrap((x,), np.mean, n_resamples=20000, method="BCa", rng=4).confidence_interval
    np.testing.assert_allclose(ours, [ref.low, ref.high], atol=0.02)


def test_mca_inertia_and_two_variable_case():
    """Total inertia is (categories / variables) - 1. For two variables the first eigenvalue is
    (1 + s) / 2, where s is the first singular value of simple correspondence analysis."""
    rng = np.random.default_rng(5)
    a = rng.integers(0, 3, 500)
    b = np.where(rng.random(500) < 0.6, a, rng.integers(0, 4, 500))
    X = pd.DataFrame({"a": a.astype(str), "b": b.astype(str)})
    m = MCA().fit(X)
    assert m.eigenvalues_.sum() == pytest.approx(len(m.columns_) / 2 - 1)
    N = pd.crosstab(a, b).to_numpy() / 500
    r, c = N.sum(1), N.sum(0)
    s = np.linalg.svd((N - np.outer(r, c)) / np.sqrt(np.outer(r, c)), compute_uv=False)[0]
    assert m.eigenvalues_[0] == pytest.approx((1 + s) / 2)


def test_copies_of_a_row_share_a_fold():
    y = np.random.default_rng(0).integers(0, 2, 300)
    rows = inf.bootstrap_rows(300, 1)
    fold = make_folds(y[rows], 5, 0, rows)
    assert (pd.Series(fold).groupby(rows).nunique() == 1).all()


def test_deviance_is_minus_two_loglik():
    y, eta = np.array([1.0, 0.0]), np.array([0.3, -2.0])
    p = 1 / (1 + np.exp(-eta))
    assert deviance(y, eta) == pytest.approx(-2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ---------- Multiple testing and model selection ----------
def test_bonferroni_and_holm_match_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.random.default_rng(0).uniform(size=40) ** 4
    for ours, name in ((inf.bonferroni, "bonferroni"), (inf.holm, "holm")):
        assert np.allclose(ours(p), multipletests(p, method=name)[1])


def test_two_group_model_finds_the_share_without_a_difference():
    rng = np.random.default_rng(1)
    z = np.r_[rng.normal(0, 1, 1400), rng.normal(3, 1.5, 600)]
    fdr, pi0, mu, sd = inf.two_group_fdr(z)
    assert abs(pi0 - 0.7) < 0.05 and abs(mu - 3) < 0.3 and abs(sd - 1.5) < 0.2
    assert np.allclose(fdr, inf.local_fdr(z, pi0, mu, sd), atol=1e-3)


def test_z_value_matches_the_binomial():
    from scipy import stats
    z = inf.poisson_binomial_z(3, np.full(20, 0.3))
    assert np.isclose(stats.norm.cdf(z), stats.binom.cdf(2, 20, 0.3) + stats.binom.pmf(3, 20, 0.3) / 2)


def test_nml_complexity_by_enumeration():
    from itertools import product
    from src.model_selection import log_bernoulli_complexity
    n = 8
    total = sum((sum(s) / n) ** sum(s) * (1 - sum(s) / n) ** (n - sum(s)) for s in product((0, 1), repeat=n))
    assert np.isclose(log_bernoulli_complexity(n), np.log(total))


def test_information_integral_has_the_known_value_for_groups():
    from src.model_selection import log_information_integral
    sizes = [1000, 300, 50]                       # integral = product of pi * sqrt(n_j)
    g = np.repeat([0, 1, 2], sizes)
    estimate = log_information_integral(np.column_stack([g == 1, g == 2]).astype(float), particles=1000)
    assert abs(estimate - np.sum(np.log(np.pi * np.sqrt(sizes)))) < 0.25


def test_figures_use_european_numbers():
    import matplotlib.pyplot as plt
    from src.plotting import european, use_european_numbers
    assert european("1,234.5 of 4,889 (0.25) in 1950, 1.5–3 m") == "1.234,5 of 4.889 (0,25) in 1950, 1,5–3 m"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 2000])
    ax.yaxis.set_major_formatter("{x:,.0f}")
    use_european_numbers(fig)
    use_european_numbers(fig)                     # a second call must not change anything
    fig.canvas.draw()
    assert "0,2" in [t.get_text() for t in ax.get_xticklabels()]
    assert "2.000" in [t.get_text() for t in ax.get_yticklabels()]
    plt.close(fig)
