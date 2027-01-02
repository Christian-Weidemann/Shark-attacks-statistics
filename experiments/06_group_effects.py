"""Experiment 6. Which countries and species really differ in fatality?

Empirical Bayes shrinks each raw rate towards the typical group's rate, more so for small groups.
Each group is tested against the overall rate, and then against what its attack years would lead us
to expect. Four rules for many tests are compared: Bonferroni, Holm, Benjamini-Hochberg and the local
false discovery rate of a two-group model.
"""

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis_data import load_analysis_data
from src.design import SPECIES, SharkDesign
from src.inference import (benjamini_hochberg, bonferroni, bootstrap_rows, fit_beta_binomial, holm, local_fdr,
                           percentile_interval, poisson_binomial_pvalue, poisson_binomial_z, shrink_rates, two_group_fdr)
from src.models import PenalisedLogistic
from src.plotting import BLUE, GREY, LIGHT, ORANGE, TEAL, WIDTH, place_labels, save, save_table

FDR, LOCAL_FDR, MIN_TEST = 0.10, 0.20, 5     # 0.20 is the usual limit for a local rate (CASI, section 15.4)

df = load_analysis_data()
y = df["y"].to_numpy()
overall = y.mean()
risk_from_year = PenalisedLogistic(SharkDesign(only_year=True), lam=0).fit(df, y).predict_proba(df)

FAMILIES = {
    "Country": {c: (df["country"] == c).to_numpy() for c in df["country"].dropna().unique()},
    "Species": {c[3:].replace("_", " ").capitalize(): (df[c] == 1).to_numpy() for c in SPECIES if df[c].any()},
}

results, two_group, counts = {}, {}, []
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
        t.loc[tested, f"bonferroni_vs_{label}"] = bonferroni(p)
        t.loc[tested, f"holm_vs_{label}"] = holm(p)
        counts.append({"family": family, "compared_with": label, "tested": len(p),
                       "no_correction": int((np.array(p) <= FDR).sum()), "bonferroni": int((bonferroni(p) <= FDR).sum()),
                       "holm": int((holm(p) <= FDR).sum()), "benjamini_hochberg": int(benjamini_hochberg(p, FDR)[0].sum())})
        if family == "Country":            # the 24 species are too few: the estimated share without a difference is 0
            z = np.array([poisson_binomial_z(int(r["fatal"]), risk[masks[r["group"]]]) for _, r in t[tested].iterrows()])
            fdr, *fit = two_group_fdr(z)
            t.loc[tested, f"z_vs_{label}"], t.loc[tested, f"local_fdr_vs_{label}"] = z, fdr
            two_group[label] = fit
            # How rough is the fit? Refit it to resampled countries, then apply it to the real ones
            draws = [two_group_fdr(z[bootstrap_rows(len(z), b)])[1:] for b in range(500)]
            hits = [(local_fdr(z, *d) <= LOCAL_FDR).sum() for d in draws]
            counts[-1].update({"local_fdr": int((fdr <= LOCAL_FDR).sum()),
                               **dict(zip(("local_fdr_low", "local_fdr_high"), percentile_interval(hits))), "pi0": fit[0],
                               **dict(zip(("pi0_low", "pi0_high"), percentile_interval([d[0] for d in draws])))})
    t = t.sort_values("eb_rate", ascending=False).reset_index(drop=True)
    results[family] = t
    save_table(t, f"06_{family.lower()}_rates")
    print(f"\n{family}: {len(t)} groups, prior Beta({a:.2f}, {b:.2f}) with mean {a / (a + b):.2f}, worth {a + b:.1f} attacks. "
          f"{tested.sum()} tested; at FDR {FDR:.0%} {(t['q_vs_overall'] <= FDR).sum()} differ from the overall rate, "
          f"{(t['q_vs_year'] <= FDR).sum()} from the rate expected for their years.")
    print(t.loc[t["n"] >= 20, [c for c in t if "bonf" not in c and "holm" not in c]].round(3).to_string(index=False))

counts = pd.DataFrame(counts)
print(f"\nGroups that differ: error rate {FDR:.0%} for the first four rules, local rate {LOCAL_FDR:.0%} for the last")
print(counts.round(2).to_string(index=False))
save_table(counts, "06_testing_rules")

# ---------- Shrinkage ----------
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.6))
for ax, (family, t) in zip(axes, results.items()):
    s = t[t["n"] >= (20 if family == "Country" else 10)].iloc[::-1].reset_index(drop=True)
    pos = np.arange(len(s))
    ax.axvline(100 * overall, color=ORANGE, lw=1, ls="--", label=f"All attacks ({100 * overall:.0f}%)")
    ax.hlines(pos, 100 * s["eb_low"], 100 * s["eb_high"], color=BLUE, lw=1.1)
    ax.plot(100 * s["raw_rate"], pos, "o", ms=4.5, mfc="white", mec=GREY, label="Raw rate")
    ax.plot(100 * s["eb_rate"], pos, "o", ms=4, color=BLUE, label="Empirical Bayes estimate, 95% interval")
    ax.set_yticks(pos, [f"{g} ({n:,})" for g, n in zip(s["group"], s["n"])], fontsize=7)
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

# ---------- The rules side by side: countries, allowing for year ----------
t = results["Country"].dropna(subset=["p_vs_year"]).sort_values("p_vs_year").reset_index(drop=True)
m, rank = len(t), np.arange(1, len(t) + 1)
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5))
ax = axes[0]
ax.plot(rank, t["p_vs_year"].clip(lower=1e-6), "o", ms=3.5, color=GREY, label="Country")
for limit, colour, style, name in ((FDR * rank / m, TEAL, "-", "Benjamini–Hochberg"), (FDR / (m - rank + 1), ORANGE, "-", "Holm"),
                                   (np.full(m, FDR / m), BLUE, "--", "Bonferroni")):
    ax.plot(rank, limit, color=colour, ls=style, lw=1.2, label=name)
ax.set_yscale("log")
ax.set_yticks([1e-6, 1e-4, 1e-2, 1], ["≤ 10⁻⁶", "10⁻⁴", "10⁻²", "1"])
ax.minorticks_off()
ax.set(xlabel="Rank of the p-value", ylabel="p-value (log scale)", title="Limits of each rule at 10%")
ax.legend(loc="lower right", fontsize=7)
ax = axes[1]
pi0, mu, sd = two_group["year"]
shown = t["z_vs_year"].clip(-8, 8)
x = np.linspace(-8.5, 8.5, 400)
ax.hist(shown, bins=np.arange(-8.5, 9, 1), color=LIGHT, edgecolor="white")
ax.plot(x, m * pi0 * stats.norm.pdf(x), color=BLUE, lw=1.3, ls="--", label=f"No difference ({pi0:.0%})")
ax.plot(x, m * (pi0 * stats.norm.pdf(x) + (1 - pi0) * stats.norm.pdf(x, mu, sd)), color=ORANGE, lw=1.3, label="All countries")
hit = t["local_fdr_vs_year"] <= LOCAL_FDR
ax.plot(shown[hit], np.full(hit.sum(), -0.5), "|", ms=6, color=TEAL, label=f"Local rate ≤ {LOCAL_FDR:.0%}")
ax.set_xticks([-8, -4, 0, 4, 8], ["≤ −8", "−4", "0", "4", "≥ 8"])
ax.set_yticks(range(0, 13, 3))
ax.set(xlabel="z-value (above 0: more deaths)", ylabel="Countries", title="Two-group model", ylim=(-1, 17.5))
ax.legend(loc="upper left", fontsize=7)
save(fig, "06_testing_rules")
