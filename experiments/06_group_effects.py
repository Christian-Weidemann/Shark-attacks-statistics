"""Experiment 6. Which countries and species really differ in fatality?

Empirical Bayes shrinks each raw rate towards the typical group's rate, more so for small groups.
Tests are controlled for the false discovery rate, first against the overall rate and then
against what each group's attack years would lead us to expect.
"""

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis_data import load_analysis_data
from src.design import SPECIES, SharkDesign
from src.inference import benjamini_hochberg, fit_beta_binomial, poisson_binomial_pvalue, shrink_rates
from src.models import PenalisedLogistic
from src.plotting import BLUE, GREY, LIGHT, ORANGE, TEAL, WIDTH, place_labels, save, save_table

FDR, MIN_TEST = 0.10, 5

df = load_analysis_data()
y = df["y"].to_numpy()
overall = y.mean()
risk_from_year = PenalisedLogistic(SharkDesign(only_year=True), lam=0).fit(df, y).predict_proba(df)

FAMILIES = {
    "Country": {c: (df["country"] == c).to_numpy() for c in df["country"].dropna().unique()},
    "Species": {c[3:].replace("_", " ").capitalize(): (df[c] == 1).to_numpy() for c in SPECIES if df[c].any()},
}

results = {}
for family, masks in FAMILIES.items():
    t = pd.DataFrame([(g, int(m.sum()), int(y[m].sum()), risk_from_year[m].sum()) for g, m in masks.items()],
                     columns=["group", "n", "fatal", "expected_from_year"])
    a, b = fit_beta_binomial(t["fatal"], t["n"])
    t["raw_rate"] = t["fatal"] / t["n"]
    t["eb_rate"], t["eb_low"], t["eb_high"] = shrink_rates(t["fatal"], t["n"], a, b)
    # Very small groups can never be significant, so testing them would only cost power
    tested = t["n"] >= MIN_TEST
    for label, risk in {"overall": np.full(len(y), overall), "year": risk_from_year}.items():
        p = [poisson_binomial_pvalue(r["fatal"], risk[masks[r["group"]]]) for _, r in t[tested].iterrows()]
        t.loc[tested, f"p_vs_{label}"] = p
        t.loc[tested, f"q_vs_{label}"] = benjamini_hochberg(p)[1]
    t = t.sort_values("eb_rate", ascending=False).reset_index(drop=True)
    results[family] = t
    save_table(t, f"06_{family.lower()}_rates")
    print(f"\n{family}: {len(t)} groups, prior Beta({a:.2f}, {b:.2f}) with mean {a / (a + b):.2f}, worth {a + b:.1f} attacks. "
          f"{tested.sum()} tested; at FDR {FDR:.0%} {(t['q_vs_overall'] <= FDR).sum()} differ from the overall rate, "
          f"{(t['q_vs_year'] <= FDR).sum()} from the rate expected for their years.")
    print(t[t["n"] >= 20].round(3).to_string(index=False))

# ---------- Shrinkage ----------
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.6))
for ax, (family, t) in zip(axes, results.items()):
    s = t[t["n"] >= (20 if family == "Country" else 10)].iloc[::-1].reset_index(drop=True)
    pos = np.arange(len(s))
    ax.axvline(100 * overall, color=ORANGE, lw=1, ls="--", label=f"All attacks ({100 * overall:.0f}%)")
    ax.hlines(pos, 100 * s["eb_low"], 100 * s["eb_high"], color=BLUE, lw=1.1)
    ax.plot(100 * s["raw_rate"], pos, "o", ms=4.5, mfc="white", mec=GREY, label="Raw rate")
    ax.plot(100 * s["eb_rate"], pos, "o", ms=4, color=BLUE, label="Empirical Bayes estimate, 95% interval")
    ax.set_yticks(pos, [f"{g} ({n})" for g, n in zip(s["group"], s["n"])], fontsize=7)
    ax.set(xlabel="Fatal attacks (%)", title=f"{family} ({'20' if family == 'Country' else '10'}+ attacks)", xlim=(-3, 100))
    ax.grid(axis="x")
    ax.margins(y=0.03)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
save(fig, "06_shrunken_rates")

# ---------- Observed against expected, before and after allowing for year ----------
named, dots = {}, {}
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.4), sharey=True)
for ax, (family, t) in zip(axes, results.items()):
    s = t[t["n"] >= MIN_TEST]
    x = np.log2((s["fatal"] + 0.5) / (s["expected_from_year"] + 0.5))
    q = s["q_vs_year"].clip(lower=1e-12)
    hit = s["q_vs_year"] <= FDR
    ax.axvline(0, color=LIGHT, lw=1)
    ax.axhline(-np.log10(FDR), color=ORANGE, lw=1, ls="--")
    ax.scatter(x[~hit], -np.log10(q[~hit]), s=10 + s["n"][~hit] ** 0.5 * 2, facecolor="white", edgecolor=GREY, lw=0.8)
    ax.scatter(x[hit], -np.log10(q[hit]), s=10 + s["n"][hit] ** 0.5 * 2, color=TEAL, alpha=0.85, lw=0)
    named[family] = [(x[i], -np.log10(q[i]), s.loc[i, "group"], "black") for i in s[hit].nsmallest(9, "q_vs_year").index]   # the rest are in the table
    dots[family] = np.column_stack([x, -np.log10(q)])
    ax.set_xticks([-4, -3, -2, -1, 0, 1, 2], ["1/16", "1/8", "1/4", "1/2", "1", "2", "4"])
    ax.set(xlabel="Observed / expected deaths for the years", title=family, xlim=(-6.4, 3.6))
axes[0].set_ylabel("−log₁₀ of the BH-adjusted p-value")
axes[0].text(-6.3, -np.log10(FDR) + 0.1, "FDR 10%", color=ORANGE, fontsize=8, va="bottom")
axes[0].set_yticks(range(0, 13, 2), [*map(str, range(0, 12, 2)), "12+"])
for ax, family in zip(axes, results):
    place_labels(fig, ax, named[family], dots[family], dodge=4)
save(fig, "06_group_tests")
