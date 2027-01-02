"""Experiment 1. What does the data look like, and is missingness linked to fatality?"""

from pathlib import Path

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

from src.analysis_data import load_analysis_data
from src.design import SPECIES
from src.effects import ACTIVITY_NAMES
from src.inference import wilson_interval
from src.logistic import covariance, fit_ridge
from src.plotting import BLUE, GREY, LIGHT, ORANGE, WIDTH, save, save_table

ROOT = Path(__file__).resolve().parent.parent
df = load_analysis_data()

# ---------- Row counts per cleaning step ----------
flow = pd.read_csv(ROOT / "data" / "processed" / "cleaning_log.csv")
flow.loc[len(flow)] = ["  of which fatal", int(df["y"].sum())]
print(flow.to_string(index=False))
save_table(flow, "01_row_counts")


# ---------- Fatality by group ----------
def rates(masks):
    t = pd.DataFrame([(name, int(m.sum()), int(df.loc[m, "y"].sum())) for name, m in masks.items()],
                     columns=["level", "n", "fatal"])
    t["rate"] = t["fatal"] / t["n"]
    t["low"], t["high"] = wilson_interval(t["fatal"], t["n"])
    return t


def by_column(col):
    values = df[col].fillna("Not recorded")
    return rates({v: values == v for v in values.unique()})


tables = {
    "Decade": rates({int(d): df["decade"] == d for d in sorted(df["decade"].unique())}),
    "Activity": rates({name: df[c] == 1 for c, name in ACTIVITY_NAMES.items()} | {"Swimming": df["act_swimming"] == 1}),
    "Marine realm": by_column("marine_realm"),
    "Season (local)": by_column("season"),
    "Age": by_column("age_band"),
    "Time of day": by_column("time_of_day"),
    "Sex": by_column("sex"),
    "Species (20+ attacks)": rates({c[3:].replace("_", " ").capitalize(): df[c] == 1 for c in SPECIES if df[c].sum() >= 20}
                                   | {"Not recorded": df["species_missing"] == 1}),
}
save_table(pd.concat(tables, names=["factor"]).reset_index(level=0), "01_fatality_by_group")

fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.2), sharex=True, height_ratios=[2, 1])
t = tables["Decade"]
decade_labels = [f"{d}s" if i % 2 == 0 else "" for i, d in enumerate(t["level"])]   # every other decade
axes[0].fill_between(t["level"] + 5, 100 * t["low"], 100 * t["high"], color=BLUE, alpha=0.18, lw=0, label="95% CI")
axes[0].plot(t["level"] + 5, 100 * t["rate"], "o-", color=BLUE, ms=4, label="Fatal share\nper decade")
axes[0].set(ylabel="Fatal attacks (%)", ylim=(0, 80), title="Reported attacks became far less deadly, while reports grew")
axes[1].bar(t["level"] + 5, t["n"], width=8, color=LIGHT, edgecolor=GREY, lw=0.6, label="All attacks")
axes[1].bar(t["level"] + 5, t["fatal"], width=8, color=BLUE, edgecolor=GREY, lw=0.6, label="Fatal attacks")
axes[1].yaxis.set_major_formatter("{x:,.0f}")
axes[1].set(ylabel="Attacks", xlabel="Decade")
axes[1].set_xticks(t["level"] + 5, decade_labels)
for ax in axes:
    ax.grid(axis="both")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
save(fig, "01_fatality_by_decade")

# The same plot, but the band comes from a logistic regression on single attacks and their recorded year
century = (df[["year"]].to_numpy(float) - 1950) / 100
beta, _ = fit_ridge(century, df["y"].to_numpy(float), lam=0)
years = np.arange(df["year"].min(), df["year"].max() + 1)
line = np.column_stack([np.ones(len(years)), (years - 1950) / 100])
se = np.sqrt(np.einsum("ij,jk,ik->i", line, covariance(century, beta), line))
fitted = pd.DataFrame({"year": years, "rate": expit(line @ beta), "low": expit(line @ beta - 1.96 * se),
                       "high": expit(line @ beta + 1.96 * se)})
save_table(fitted, "01_fatality_by_year_logistic")

fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.2), sharex=True, height_ratios=[2, 1])
t = tables["Decade"]
axes[0].fill_between(fitted["year"], 100 * fitted["low"], 100 * fitted["high"], color=BLUE, alpha=0.18, lw=0,
                     label="95% band,\nlogistic regression\non year")
axes[0].plot(t["level"] + 5, 100 * t["rate"], "o-", color=BLUE, ms=4, label="Fatal share\nper decade")
axes[0].set(ylabel="Fatal attacks (%)", ylim=(0, 80), title="Reported attacks became far less deadly, while reports grew")
axes[1].bar(t["level"] + 5, t["n"], width=8, color=LIGHT, edgecolor=GREY, lw=0.6, label="All attacks")
axes[1].bar(t["level"] + 5, t["fatal"], width=8, color=BLUE, edgecolor=GREY, lw=0.6, label="Fatal attacks")
axes[1].yaxis.set_major_formatter("{x:,.0f}")
axes[1].set(ylabel="Attacks", xlabel="Decade")
axes[1].set_xticks(t["level"] + 5, decade_labels)
for ax in axes:
    ax.grid(axis="both")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
save(fig, "01_fatality_by_decade_logistic")

fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 7.6), sharex=True, height_ratios=[11, 8, 5])
overall = 100 * df["y"].mean()
order = {"Age": ["0-9", "10-17", "18-24", "25-34", "35-49", "50+", "Not recorded"],
         "Season (local)": ["winter", "spring", "summer", "autumn", "Not recorded"],
         "Time of day": ["morning", "midday", "afternoon", "evening", "night", "Not recorded"]}
for ax, name in zip(axes.flat, ["Marine realm", "Species (20+ attacks)", "Activity", "Age", "Season (local)", "Time of day"]):
    t = tables[name]
    t = t.set_index("level").loc[order[name][::-1]].reset_index() if name in order else t.sort_values("rate")
    pos = np.arange(len(t))
    ax.axvline(overall, color=ORANGE, lw=1, ls="--")
    ax.errorbar(100 * t["rate"], pos, xerr=100 * np.array([t["rate"] - t["low"], t["high"] - t["rate"]]).clip(0),
                fmt="o", ms=3.5, color=BLUE, lw=1)
    ax.set_yticks(pos, [f"{str(l)[0].upper()}{str(l)[1:].replace('Temperate Northern', 'Temp. N').replace('Temperate', 'Temp.')} ({n:,})"
                        for l, n in zip(t["level"], t["n"])], fontsize=7)
    ax.set_title(name)
    ax.grid(axis="x")
    ax.margins(y=0.06)
for ax in axes[-1]:
    ax.set_xlabel("Fatal attacks (%), 95% interval")
fig.suptitle(f"Fatal share per group (number of attacks). Dashed line: all attacks, {overall:.0f}%", fontsize=9, x=0.01, ha="left")
save(fig, "01_fatality_by_group")

# ---------- Missingness ----------
missing = {"Shark size": "shark_size_m", "Species": "species_missing", "Time of day": "time_of_day", "Age": "age_band",
           "Season": "season", "Activity": "activity_missing", "Sex": "sex", "Marine realm": "marine_realm"}
rows = []
for label, col in missing.items():
    gone = df[col] == 1 if col.endswith("_missing") else df[col].isna()
    r = rates({"missing": gone, "recorded": ~gone})
    rows.append({"feature": label, "missing_share": gone.mean(),
                 **{f"{lvl}_{k}": r.loc[i, k] for i, lvl in enumerate(["missing", "recorded"]) for k in ("rate", "low", "high")}})
miss = pd.DataFrame(rows).sort_values("missing_share")
save_table(miss, "01_missingness")

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
pos = np.arange(len(miss))
axes[0].barh(pos, 100 * miss["missing_share"], color=LIGHT, edgecolor=GREY, lw=0.6)
axes[0].set_yticks(pos, miss["feature"])
axes[0].set(xlabel=r"% of attacks with the feature missing", title="How much is missing", xlim=(0, 100))
for lvl, colour, marker, dy in [("missing", ORANGE, "s", 0.14), ("recorded", BLUE, "o", -0.14)]:
    r = 100 * miss[f"{lvl}_rate"]
    axes[1].errorbar(r, pos + dy, xerr=[r - 100 * miss[f"{lvl}_low"], 100 * miss[f"{lvl}_high"] - r],
                     fmt=marker, ms=4, lw=1, color=colour, label=f"Value {lvl}")
axes[1].set(xlabel="Fatality (%) split by missingness", title="Fatal share, with and without the value", xlim=(0, None))
axes[1].legend(loc="upper right", frameon=True, handlelength=1.2)   # the frame separates its symbols from the data
for ax in axes:
    ax.grid(axis="x")
save(fig, "01_missingness")
