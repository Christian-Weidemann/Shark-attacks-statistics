"""Experiment 9. Which of the seven factors are worth including?

Fits all 2^7 = 128 combinations of factors by maximum likelihood and compares AIC, BIC (the same
choice as a two-part MDL code), an approximation of NML, and cross-validation.
"""

from itertools import chain, combinations

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis_data import load_analysis_data
from src.design import SharkDesign
from src.inference import run_parallel
from src.logistic import deviance, fit_ridge, linear_predictor
from src.model_selection import log_bernoulli_complexity, log_information_integral, nml_penalty
from src.models import make_folds
from src.plotting import BLUE, GREY, LIGHT, ORANGE, PURPLE, TEAL, WIDTH, save, save_table

FACTORS = {"Year": "year", "Marine realm": "marine_realm", "Activity": "act", "Age": "age_band",
           "Season": "season", "Sex": "sex", "Time of day": "time_of_day"}
CORE = ("Year", "Marine realm", "Activity")     # the factors that matter most in experiment 2
NML_RUNS = 2                                    # the integral is a random estimate, so repeat it


def columns_of(names, factors):
    return np.array([c.startswith(tuple(FACTORS[f] for f in factors)) if factors else False for c in names])


def fit_subset(Z, y, names, factors, folds):
    """-log-likelihood on all data, and out-of-fold deviance per attack."""
    X = Z[:, columns_of(names, factors)]
    beta, ok = fit_ridge(X, y, 0)
    assert ok
    out = 0.0
    for train, test, Ztr, Zte in folds:
        keep = columns_of(names, factors)
        b, _ = fit_ridge(Ztr[:, keep], y[train], 0)
        out += deviance(y[test], linear_predictor(Zte[:, keep], b))
    return X.shape[1] + 1, deviance(y, linear_predictor(X, beta)) / 2, out / len(y)


def integral(Z, names, factors, seed):
    return log_information_integral(Z[:, columns_of(names, factors)], particles=200, seed=seed)


if __name__ == "__main__":
    df = load_analysis_data()
    y = df["y"].to_numpy(float)
    n = len(y)
    design = SharkDesign(reference=True).fit(df)
    Z, names = design.transform(df), design.columns_
    fold = make_folds(y, 10, seed=1, ids=df["event_group"])
    folds = []
    for f in range(10):
        train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        d = SharkDesign(reference=True).fit(df.iloc[train])
        folds.append((train, test, d.transform(df.iloc[train]), d.transform(df.iloc[test])))

    # ---------- All subsets ----------
    subsets = list(chain.from_iterable(combinations(FACTORS, r) for r in range(len(FACTORS) + 1)))
    fits = run_parallel(fit_subset, [(Z, y, names, s, folds) for s in subsets])
    t = pd.DataFrame(fits, columns=["coefficients", "neg_loglik", "cv_deviance"])
    t.insert(0, "factors", [" + ".join(s) or "(none)" for s in subsets])
    t["aic"] = 2 * t["neg_loglik"] + 2 * t["coefficients"]
    t["bic"] = 2 * t["neg_loglik"] + t["coefficients"] * np.log(n)
    t["two_part_mdl"] = t["neg_loglik"] + t["coefficients"] / 2 * np.log(n)
    assert np.allclose(t["bic"], 2 * t["two_part_mdl"])           # one criterion on two scales
    weight = np.exp(-(t["bic"] - t["bic"].min()) / 2)
    t["bic_weight"] = weight / weight.sum()                       # approximate posterior probability

    # ---------- NML, approximated with the Fisher information ----------
    # Slow, so only for the 16 models that contain the core and the 3 that miss one core factor
    near = [i for i, s in enumerate(subsets) if set(CORE) <= set(s) or (len(s) == 2 and set(s) < set(CORE))]
    # The biggest models take longest, so start with those
    tasks = [(Z, names, subsets[i], seed) for i in near[::-1] for seed in range(NML_RUNS)]
    logs = np.array(run_parallel(integral, tasks)).reshape(len(near), NML_RUNS)[::-1]
    t.loc[near, "nml_penalty"] = [nml_penalty(v, k) for v, k in zip(logs.mean(1), t.loc[near, "coefficients"])]
    t.loc[near, "nml_run_spread"] = np.ptp(logs, axis=1)
    t["nml_approx"] = t["neg_loglik"] + t["nml_penalty"]
    print(f"Largest difference between runs of the NML integral: {np.ptp(logs, axis=1).max():.1f} nats")

    # Is the approximation any good? For one categorical factor, NML is known exactly
    check = []
    for f in ("Marine realm", "Age", "Sex", "Time of day"):
        sizes = df[FACTORS[f]].fillna("Unknown").value_counts()
        check.append((f, len(sizes), sum(log_bernoulli_complexity(v) for v in sizes),
                      nml_penalty(0.5 * np.log(sizes).sum() + len(sizes) * np.log(np.pi), len(sizes)),
                      len(sizes) / 2 * np.log(n)))
    check = pd.DataFrame(check, columns=["only_factor", "coefficients", "nml_exact", "nml_approx", "bic_penalty"])
    print("\nPenalty in nats for models with a single factor")
    print(check.round(1).to_string(index=False))
    save_table(check, "09_nml_check")

    # ---------- What does each factor add to the core (or the core lose without it)? ----------
    by_name = t.set_index("factors")
    gains = []
    for f in FACTORS:
        small = " + ".join(c for c in CORE if c != f)
        large = " + ".join(c for c in FACTORS if c in CORE or c == f)
        d = by_name.loc[small] - by_name.loc[large]
        gains.append((f, d["aic"] / 2, d["bic"] / 2, d["nml_approx"]))
    gains = pd.DataFrame(gains, columns=["factor", "aic", "bic", "nml_approx"])
    print("\nNats gained by including a factor (negative: not worth it)")
    print(gains.round(1).to_string(index=False))
    save_table(gains, "09_gain_per_factor")

    t = t.sort_values("bic").reset_index(drop=True)
    print("\n" + t.head(8).round(3).to_string(index=False))
    save_table(t, "09_all_subsets")

    CRITERIA = {"AIC": "aic", "BIC = two-part MDL": "bic", "NML (approx.)": "nml_approx", "Cross-validation": "cv_deviance"}
    choice = pd.DataFrame({name: [f in t.loc[t[c].idxmin(), "factors"] for f in FACTORS] for name, c in CRITERIA.items()},
                          index=list(FACTORS))
    choice["bic_probability"] = [t.loc[t["factors"].str.contains(f), "bic_weight"].sum() for f in FACTORS]
    print("\n" + choice.round(4).to_string())
    save_table(choice, "09_chosen_factors", index=True)
    for name, c in CRITERIA.items():
        best = t.loc[t[c].idxmin()]
        print(f"{name}: {best['factors']} ({best['coefficients']} coefficients, CV deviance {best['cv_deviance']:.4f})")

    # ---------- Figure ----------
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.7), width_ratios=[1.15, 1], sharey=True)
    ax = axes[0]
    ax.axvline(0, color=GREY, lw=1)
    for shift, (c, name, colour, marker) in zip((-0.2, 0, 0.2), (("aic", "AIC", ORANGE, "o"), ("bic", "BIC = two-part MDL", BLUE, "s"),
                                                                 ("nml_approx", "NML (approx.)", PURPLE, "D"))):
        ax.plot(gains[c], np.arange(len(gains)) + shift, marker, color=colour, ms=4.5, label=name)
    ax.set_xscale("symlog", linthresh=10, linscale=1)
    ax.set_xticks([-10, -5, 0, 5, 10, 30, 100], ["−10", "−5", "0", "5", "10", "30", "100"])
    ax.minorticks_off()
    ax.set(xlabel="Nats gained by including the factor", title="Gain on top of year, realm, activity")
    ax.grid(axis="x")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    ax = axes[1]
    for x, name in enumerate(CRITERIA):
        for row, f in enumerate(FACTORS):
            used = choice.loc[f, name]
            ax.plot(x, row, "o", ms=9, mfc=TEAL if used else "white", mec=TEAL if used else LIGHT)
    ax.set_xticks(range(len(CRITERIA)), ["AIC", "BIC =\nMDL", "NML\n(approx.)", "Cross-\nvalidation"])
    ax.set_yticks(range(len(FACTORS)), list(FACTORS))
    ax.set(title="Factors chosen (filled)", xlim=(-0.5, 3.5), ylim=(6.5, -0.5))
    ax.tick_params(length=0)
    save(fig, "09_model_selection")
