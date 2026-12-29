"""Experiment 2. Maximum-likelihood logistic regression: which factors go with a fatal outcome?"""

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis_data import load_analysis_data
from src.design import SharkDesign
from src.effects import EFFECT_LABELS, effect_design
from src.inference import benjamini_hochberg
from src.logistic import covariance, deviance, fit_ridge, linear_predictor
from src.plotting import BLUE, GREY, WIDTH, save, save_table

df = load_analysis_data()
y = df["y"].to_numpy(float)

# ---------- Fit, with Wald intervals for the chosen odds ratios ----------
design = SharkDesign(reference=True).fit(df)
Z = design.transform(df)
beta, ok = fit_ridge(Z, y, lam=0)
V = covariance(Z, beta)
D = effect_design(design)
logor = D @ beta[1:]
se = np.sqrt(np.einsum("ij,jk,ik->i", D, V[1:, 1:], D))
print(f"Converged: {ok}. {Z.shape[1]} coefficients, deviance {deviance(y, linear_predictor(Z, beta)):.1f} "
      f"(null {deviance(y, np.full(len(y), np.log(y.mean() / (1 - y.mean())))):.1f})")
effects = pd.DataFrame(EFFECT_LABELS, columns=["group", "effect"])
effects["odds_ratio"] = np.exp(logor)
effects["low"], effects["high"] = np.exp(logor - 1.96 * se), np.exp(logor + 1.96 * se)
effects["p_value"] = 2 * stats.norm.sf(np.abs(logor / se))
save_table(effects, "02_baseline_odds_ratios")


def forest(ax, t):
    pos, labels, y0 = [], [], 0
    for group, part in t.groupby("group", sort=False):
        ax.text(-0.02, y0, group, transform=ax.get_yaxis_transform(), ha="right", va="center", weight="bold")
        for _, r in part.iterrows():
            y0 -= 1
            pos.append(y0)
            labels.append(r["effect"])
        y0 -= 1.4
    ax.axvline(1, color=GREY, lw=1)
    ax.errorbar(t["odds_ratio"], pos, xerr=[t["odds_ratio"] - t["low"], t["high"] - t["odds_ratio"]],
                fmt="o", ms=3.5, lw=1.1, color=BLUE)
    ax.set_yticks(pos, labels)
    ax.set_ylim(min(pos) - 0.8, 0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"])
    ax.minorticks_off()
    ax.grid(axis="x")


fig, ax = plt.subplots(figsize=(WIDTH, 7.6))
forest(ax, effects)
ax.set(xlabel="Odds ratio for a fatal outcome, 95% Wald interval (log scale)")
ax.set_title("Region, activity and year separate fatal from non-fatal attacks most")
save(fig, "02_baseline_odds_ratios")

# ---------- Likelihood-ratio test per factor: drop it, refit, compare deviances ----------
full = deviance(y, linear_predictor(Z, beta))
groups = {"Year (spline)": "year", "Season": "season", "Time of day": "time_of_day", "Marine realm": "marine_realm",
          "Activity": "act", "Sex": "sex", "Age": "age_band"}
rows = []
for name, prefix in groups.items():
    keep = np.array([not c.startswith(prefix) for c in design.columns_])
    b, _ = fit_ridge(Z[:, keep], y, 0)
    lr, k = deviance(y, linear_predictor(Z[:, keep], b)) - full, int((~keep).sum())
    rows.append((name, k, lr, stats.chi2.sf(lr, k)))
lrt = pd.DataFrame(rows, columns=["factor", "df", "deviance_increase", "p_value"])
lrt["p_adjusted_bh"] = benjamini_hochberg(lrt["p_value"])[1]
lrt = lrt.sort_values("deviance_increase", ascending=False)
print(lrt.to_string(index=False))
save_table(lrt, "02_likelihood_ratio_tests")

# ---------- Why a penalty: add the shark variables ----------
d2 = SharkDesign(shark=True, reference=True).fit(df)
Z2 = d2.transform(df)
b2, ok2 = fit_ridge(Z2, y, 0)
se2 = np.sqrt(np.diag(covariance(Z2, b2)))[1:]
unstable = pd.DataFrame({"column": d2.columns_, "coefficient": b2[1:], "standard_error": se2})
unstable["attacks"] = [int(df[c].sum()) if c in df else np.nan for c in d2.columns_]
unstable["fatal"] = [int(df.loc[df[c] == 1, "y"].sum()) if c in df and c.startswith("sp_") else np.nan for c in d2.columns_]
unstable = unstable[unstable["standard_error"] > 5]
print("\nFull model without a penalty: coefficients that run off (no fatal attack in the group)")
print(unstable.to_string(index=False))
save_table(unstable, "02_separation_in_full_model")
