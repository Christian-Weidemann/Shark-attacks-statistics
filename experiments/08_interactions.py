"""Experiment 8. Why do boosted trees beat the additive model? Which factors interact?

1. Boosting is refitted with interactions switched off, limited to pairs, and unrestricted.
2. Each pair of factors is allowed on its own, to see where the gain comes from.
3. A ridge model with every pairwise product is compared with the additive one, region by region.
"""

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.analysis_data import load_analysis_data
from src.design import FACTORS, SharkDesign
from src.inference import run_parallel, wilson_interval
from src.logistic import deviance
from src.models import PenalisedLogistic, make_folds
from src.plotting import BLUE, GREY, ORANGE, WIDTH, save, save_table

SEED, K = 42, 10
NAMES = ["Year", "Season", "Time of day", "Marine realm", "Sex", "Age", "Activity"]


def boosted(df, y, fold, allowed):
    """Out-of-fold log-odds. ``allowed`` is None, "pairwise", "no_interactions" or two factors."""
    eta = np.empty(len(y))
    for k in range(K):
        train = fold != k
        d = SharkDesign(year="linear").fit(df[train])
        rule = allowed
        if isinstance(allowed, tuple):
            pair = {i for i, c in enumerate(d.columns_) if c.startswith(allowed)}
            rule = [pair] + [{i} for i in range(len(d.columns_)) if i not in pair]
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=8, max_iter=200, min_samples_leaf=20,
                                           early_stopping=False, random_state=0, interaction_cst=rule)
        eta[~train] = m.fit(d.transform(df[train]), y[train]).decision_function(d.transform(df[~train]))
    return eta


def ridge(df, y, fold, k, interactions):
    train = fold != k
    lambdas = np.logspace(2.5, 0, 8) if interactions else np.logspace(2, 0, 9)
    m = PenalisedLogistic(SharkDesign(interactions=interactions), lambdas=lambdas)
    m.fit(df[train].reset_index(drop=True), y[train], ids=df["event_group"].to_numpy()[train])
    return m.logit(df[~train])


def main():
    df = load_analysis_data()
    y = df["y"].to_numpy(float)
    fold = make_folds(y, K, SEED, df["event_group"].to_numpy())

    pairs = [(a, b) for i, a in enumerate(FACTORS) for b in FACTORS[:i]]
    rules = {"no_interactions": "Trees, no interactions", "pairwise": "Trees, pairs only", None: "Trees, unrestricted"}
    etas = run_parallel(boosted, [(df, y, fold, r) for r in [*rules, *pairs]])
    eta = dict(zip(rules.values(), etas))
    for name, inter in {"Ridge, additive": False, "Ridge, all pairs": True}.items():
        eta[name] = np.empty(len(y))
        for k, e in enumerate(run_parallel(ridge, [(df, y, fold, k, inter) for k in range(K)])):
            eta[name][fold == k] = e
    order = ["Ridge, additive", "Trees, no interactions", "Trees, pairs only", "Trees, unrestricted", "Ridge, all pairs"]
    t = pd.DataFrame([(n, deviance(y, eta[n]) / len(y), roc_auc_score(y, eta[n])) for n in order],
                     columns=["model", "deviance_per_attack", "auc"])
    print(t.round(4).to_string(index=False))
    save_table(t, "08_role_of_interactions")

    additive = deviance(y, etas[0])
    gain = np.full((len(FACTORS), len(FACTORS)), np.nan)
    for (a, b), e in zip(pairs, etas[len(rules):]):
        gain[FACTORS.index(a), FACTORS.index(b)] = additive - deviance(y, e)
    g = pd.DataFrame([(NAMES[i], NAMES[j], gain[i, j]) for i in range(7) for j in range(i)],
                     columns=["factor_1", "factor_2", "deviance_gain"]).sort_values("deviance_gain", ascending=False)
    print(g.head(8).round(1).to_string(index=False))
    save_table(g, "08_pairwise_gains")

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), width_ratios=[1, 1.35])
    pos = np.arange(len(t))[::-1]
    colours = [BLUE if n.startswith("Ridge") else GREY for n in t["model"]]
    for p, v, c in zip(pos, t["deviance_per_attack"], colours):
        axes[0].plot(v, p, "o" if c == BLUE else "s", color=c, ms=6)
    axes[0].set_yticks(pos, t["model"])
    axes[0].margins(x=0.15, y=0.12)
    axes[0].grid(axis="x")
    axes[0].set(xlabel="Out-of-fold deviance\nper attack (lower = better)", title="Interactions close the gap")
    shown = gain[1:, :-1]
    im = axes[1].imshow(shown, cmap="Blues", vmin=0, aspect="auto")
    for i in range(6):
        for j in range(i + 1):
            axes[1].text(j, i, f"{shown[i, j]:.0f}", ha="center", va="center", color="white" if shown[i, j] > 0.6 * np.nanmax(shown) else "black")
    axes[1].set_yticks(range(6), NAMES[1:])
    axes[1].set_xticks(range(6), NAMES[:-1], rotation=35, ha="right", rotation_mode="anchor")
    axes[1].spines[:].set_visible(False)
    axes[1].tick_params(length=0)
    axes[1].set_title("Total deviance gained per pair")
    save(fig, "08_role_of_interactions")

    # ---------- What the interaction looks like: the fall in fatality by region ----------
    edges = [1860, 1920, 1950, 1970, 1990, 2000, 2010, 2026]
    mid = [(a + b - 1) / 2 for a, b in zip(edges[:-1], edges[1:])]
    period = pd.cut(df["year"], edges, right=False, labels=mid).astype(float)
    realms = df["marine_realm"].value_counts().index[:6]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.2), sharex=True, sharey=True)
    for ax, realm in zip(axes.flat, realms):
        rows = (df["marine_realm"] == realm).to_numpy()
        f = pd.DataFrame({"y": y, "additive": 1 / (1 + np.exp(-eta["Ridge, additive"])),
                          "pairs": 1 / (1 + np.exp(-eta["Ridge, all pairs"]))})[rows].groupby(period[rows])
        s = f.agg(k=("y", "sum"), n=("y", "size"), additive=("additive", "mean"), pairs=("pairs", "mean"))
        lo, hi = wilson_interval(s["k"], s["n"])
        r = s["k"] / s["n"]
        ax.errorbar(s.index, 100 * r, yerr=100 * np.array([r - lo, hi - r]).clip(0), fmt="o", color="black", ms=3.5, lw=0.9, label="Observed, 95% interval")
        ax.plot(s.index, 100 * s["additive"], "--", color=ORANGE, lw=1.6, label="Ridge, additive")
        ax.plot(s.index, 100 * s["pairs"], "-", color=BLUE, lw=1.6, label="Ridge, all pairs")
        ax.set_title(f"{realm.replace('Northern', 'N')} ({rows.sum()})", fontsize=8)
        ax.grid(axis="y")
    for ax in axes[:, 0]:
        ax.set_ylabel("Fatal attacks (%)")
    axes[1, 1].set_xlabel("Year")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "08_trend_by_region")


if __name__ == "__main__":
    main()
