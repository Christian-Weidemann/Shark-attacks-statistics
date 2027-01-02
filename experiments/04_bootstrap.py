"""Experiment 4. How stable are the ridge estimates? Bootstrap of the whole pipeline.

Each resample refits the design, chooses the penalty again by 5-fold CV, and refits the model.
Run with --quick for a fast trial with few resamples.
"""

import sys

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis_data import load_analysis_data
from src.design import SharkDesign
from src.effects import EFFECT_LABELS, PROFILES, effect_table, profile_risks
from src.inference import bca_interval, bootstrap_rows, percentile_interval, run_parallel
from src.models import LAMBDAS, PenalisedLogistic
from src.plotting import BLUE, GREY, LIGHT, ORANGE, PURPLE, TEAL, WIDTH, save, save_table

QUICK = "--quick" in sys.argv
B, SEED = (60 if QUICK else 2000), 42
GRID = LAMBDAS[::2]                                    # every second penalty, to halve the work
BCA_EFFECTS = ["Surfing", "Female (vs male)", "Tropical Eastern Pacific"]


def summarise(model):
    return np.r_[effect_table(model), profile_risks(model)]


def one_tuned(df, y, seed):
    rows = bootstrap_rows(len(y), [SEED, seed])
    m = PenalisedLogistic(SharkDesign(), lambdas=GRID, seed=seed)
    m.fit(df.iloc[rows].reset_index(drop=True), y[rows], ids=df["event_group"].to_numpy()[rows])
    return np.r_[summarise(m), m.lam_]


def one_fixed(df, y, lam, seed, clusters):
    rows = bootstrap_rows(len(y), [SEED + 1, seed], clusters)
    return summarise(PenalisedLogistic(SharkDesign(), lam=lam).fit(df.iloc[rows].reset_index(drop=True), y[rows]))


def leave_out(df, y, lam, chunk):
    keep = np.ones(len(y), bool)
    out = []
    for i in chunk:
        keep[i] = False
        out.append(effect_table(PenalisedLogistic(SharkDesign(), lam=lam).fit(df[keep], y[keep])))
        keep[i] = True
    return np.array(out)


def main():
    df = load_analysis_data()
    y = df["y"].to_numpy(float)
    fit = PenalisedLogistic(SharkDesign(), folds=10, seed=SEED).fit(df, y, ids=df["event_group"].to_numpy())
    est, k = summarise(fit), len(EFFECT_LABELS)
    print(f"Full data: lambda = {fit.lam_:.3g}")

    tuned = np.array(run_parallel(one_tuned, [(df, y, s) for s in range(B)]))
    lams, tuned = tuned[:, -1], tuned[:, :-1]
    fixed = np.array(run_parallel(one_fixed, [(df, y, fit.lam_, s, None) for s in range(B)]))
    by_group = np.array(run_parallel(one_fixed, [(df, y, fit.lam_, s, df["event_group"].to_numpy()) for s in range(B)]))
    rows = np.arange(len(y))[:: 40 if QUICK else 1]
    jack = np.concatenate(run_parallel(leave_out, [(df, y, fit.lam_, c) for c in np.array_split(rows, 16)]))

    # ---------- Odds ratios ----------
    t = pd.DataFrame(EFFECT_LABELS, columns=["group", "effect"])
    t["odds_ratio"] = np.exp(est[:k])
    for name, draws in {"tuned": tuned, "fixed_penalty": fixed, "by_group": by_group}.items():
        t[f"{name}_low"], t[f"{name}_high"] = np.exp(percentile_interval(draws[:, :k]))
    save_table(t, "04_bootstrap_odds_ratios")

    fig, ax = plt.subplots(figsize=(WIDTH, 7.6))
    pos, labels, y0 = [], [], 0
    for group, part in t.groupby("group", sort=False):
        ax.text(-0.02, y0, group, transform=ax.get_yaxis_transform(), ha="right", va="center", weight="bold")
        for label in part["effect"]:
            y0 -= 1
            pos.append(y0)
            labels.append(label)
        y0 -= 1.4
    clear = ((t["tuned_low"] > 1) | (t["tuned_high"] < 1)).to_numpy()
    pos = np.array(pos)
    ax.axvline(1, color=GREY, lw=1)
    for mask, face, lab in [(clear, BLUE, "Interval excludes 1"), (~clear, "white", "Interval includes 1")]:
        ax.errorbar(t["odds_ratio"][mask], pos[mask], xerr=[(t["odds_ratio"] - t["tuned_low"])[mask], (t["tuned_high"] - t["odds_ratio"])[mask]],
                    fmt="o", ms=4, lw=1.1, color=BLUE, mfc=face, label=lab)
    ax.set_yticks(pos, labels)
    ax.set_ylim(pos.min() - 0.8, 0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"])
    ax.minorticks_off()
    ax.grid(axis="x")
    ax.set(xlabel=f"Odds ratio for a fatal outcome, 95% bootstrap percentile interval (B = {B:,}, log scale)")
    ax.set_title("Ridge estimates with bootstrap intervals")
    fig.legend(loc="outside lower center", ncols=2)
    save(fig, "04_bootstrap_odds_ratios")

    # ---------- Example cases ----------
    lo, hi = percentile_interval(tuned[:, k:])
    prof = pd.DataFrame({"case": list(PROFILES), "risk": est[k:], "low": lo, "high": hi})
    print(prof.round(3).to_string(index=False))
    save_table(prof, "04_example_cases")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    p = np.arange(len(prof))[::-1]
    ax.errorbar(100 * prof["risk"], p, xerr=100 * np.array([prof["risk"] - lo, hi - prof["risk"]]), fmt="o", color=BLUE, ms=5, lw=1.2)
    ax.set_yticks(p, prof["case"])
    ax.set(xlabel="Predicted risk that a reported attack is fatal (%), 95% bootstrap interval", xlim=(0, None))
    ax.set_title("Example cases (man aged 18–24, summer morning)")
    ax.grid(axis="x")
    ax.margins(y=0.12)
    save(fig, "04_example_cases")

    # ---------- Interval types ----------
    rows, names = [], [l for _, l in EFFECT_LABELS]
    for name in BCA_EFFECTS:
        j = names.index(name)
        (blo, bhi), z0, a = bca_interval(est[j], fixed[:, j], jack[:, j])
        sd = fixed[:, j].std(ddof=1)
        for kind, l, h in [("Standard (± 1.96 SE)", est[j] - 1.96 * sd, est[j] + 1.96 * sd),
                           ("Percentile", *percentile_interval(fixed[:, j])), ("BCa", blo, bhi),
                           ("Percentile, penalty re-tuned", *percentile_interval(tuned[:, j])),
                           ("Percentile, whole country-months", *percentile_interval(by_group[:, j]))]:
            rows.append((name, kind, np.exp(est[j]), np.exp(l), np.exp(h), z0, a))
    kinds = pd.DataFrame(rows, columns=["effect", "interval", "odds_ratio", "low", "high", "bca_z0", "bca_a"])
    print(kinds.round(3).to_string(index=False))
    save_table(kinds, "04_interval_types")
    styles = dict(zip(kinds["interval"].unique(), [(GREY, "v"), (BLUE, "o"), (ORANGE, "s"), (PURPLE, "D"), (TEAL, "^")]))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
    for ax, name in zip(axes, BCA_EFFECTS):
        for i, (_, r) in enumerate(kinds[kinds["effect"] == name].iterrows()):
            c, mk = styles[r["interval"]]
            ax.errorbar(r["odds_ratio"], -i, xerr=[[r["odds_ratio"] - r["low"]], [r["high"] - r["odds_ratio"]]], fmt=mk, color=c, ms=4.5,
                        lw=1.3, label=r["interval"])
        ax.set_title(name)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.margins(y=0.15)
        ax.grid(axis="x")
        ax.set_xlabel("Odds ratio")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "04_interval_types")

    # ---------- Quality checks ----------
    half = [np.array(percentile_interval(part[:, :k])) for part in (tuned[: B // 2], tuned[B // 2:])]
    width = np.diff(percentile_interval(tuned[:, :k]), axis=0)[0]
    checks = pd.DataFrame([
        ("Resamples", B),
        ("Share with the weakest penalty in the grid", np.mean(lams == GRID[-1])),
        ("Share with the strongest penalty in the grid", np.mean(lams == GRID[0])),
        ("Median chosen penalty", np.median(lams)),
        ("Median change of an interval end between two halves (share of interval width)", np.median(np.abs(half[0] - half[1]) / width)),
        ("Largest such change", np.max(np.abs(half[0] - half[1]) / width)),
        ("Median width, penalty re-tuned / fixed", np.median(width / np.diff(percentile_interval(fixed[:, :k]), axis=0)[0])),
        ("Median width, whole country-months / single attacks",
         np.median(np.diff(percentile_interval(by_group[:, :k]), axis=0)[0] / np.diff(percentile_interval(fixed[:, :k]), axis=0)[0])),
    ], columns=["check", "value"])
    print(checks.to_string(index=False))
    save_table(checks, "04_bootstrap_checks")
    fig, ax = plt.subplots(figsize=(WIDTH * 0.6, 2.4))
    values, counts = np.unique(lams, return_counts=True)
    ax.bar(np.log10(values), 100 * counts / B, width=0.3, color=LIGHT, edgecolor=GREY, lw=0.6)
    ax.axvline(np.log10(fit.lam_), color=PURPLE, ls=":", lw=1.3, label="Chosen on the full data")
    ticks = np.arange(-2, 4)
    ax.set_xticks(ticks, [f"{10.0**t:,g}" for t in ticks])
    ax.set(xlabel="Penalty λ chosen in a resample", ylabel="Resamples (%)", title="Most resamples choose a similar λ")
    fig.legend(loc="outside lower center")
    save(fig, "04_chosen_penalties")


if __name__ == "__main__":
    main()
