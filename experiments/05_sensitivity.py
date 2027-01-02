"""Experiment 5. Do the conclusions survive other reasonable choices?

Every variant refits the ridge model with its own CV penalty. Intervals come from a bootstrap
with that penalty held fixed (B = 400), which is enough for a visual comparison.
"""

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis_data import load_analysis_data
from src.design import SharkDesign
from src.effects import EFFECT_LABELS, effect_table
from src.inference import bootstrap_rows, percentile_interval, run_parallel
from src.models import PenalisedLogistic
from src.plotting import BLUE, LIGHT, ORANGE, WIDTH, save, save_table

B, SEED = 400, 42
SHOWN = ["Surfing", "Spearfishing", "Wading", "Tropical Atlantic", "Western Indo-Pacific", "50+", "Female (vs male)",
         "Winter (vs summer)", "Year 1950 (vs 2010)"]

def fully_recorded(d):
    """Attacks where every factor of the main model is recorded. Shark species and size are not in that model."""
    gaps = d[["season_missing", "activity_missing"]].eq(1).any(axis=1) | d[["time_of_day", "marine_realm", "sex", "age_band"]].isna().any(axis=1)
    return d[~gaps]


DATA = {"all": lambda d: d,
        "from 1900": lambda d: d[d["year"] >= 1900],
        "from 1950": lambda d: d[d["year"] >= 1950],
        "one per group": lambda d: d.sample(frac=1, random_state=SEED).drop_duplicates("event_group").sort_index(),
        "species known": lambda d: d[d["species_missing"] == 0],
        "fully recorded": fully_recorded}

# name: (rows, design options, model options)
VARIANTS = {
    "Main analysis": ("all", {}, {}),
    "With shark species and size": ("all", {"shark": True}, {}),
    "Only attacks with known species": ("species known", {}, {}),
    "Only fully recorded attacks": ("fully recorded", {}, {}),
    "Years from 1900": ("from 1900", {}, {}),
    "Years from 1950": ("from 1950", {}, {}),
    "One attack per country and month": ("one per group", {}, {}),
    "Year penalised too": ("all", {}, {"free_year": False}),
    "0/1 columns standardised": ("all", {"scale_all": True}, {}),
}


def point(df, design, options):
    y = df["y"].to_numpy(float)
    m = PenalisedLogistic(SharkDesign(**design), folds=10, seed=SEED, **options).fit(df, y, ids=df["event_group"].to_numpy())
    return effect_table(m), m.lam_


def resamples(df, design, options, lam, seeds):
    y, out = df["y"].to_numpy(float), []
    for s in seeds:
        rows = bootstrap_rows(len(y), [SEED, s])
        m = PenalisedLogistic(SharkDesign(**design), lam=lam, **options).fit(df.iloc[rows].reset_index(drop=True), y[rows])
        out.append(effect_table(m))
    return np.array(out)


def main():
    df = load_analysis_data()
    data = {v: DATA[rows](df).reset_index(drop=True) for v, (rows, _, _) in VARIANTS.items()}
    fits = run_parallel(point, [(data[v], d, o) for v, (_, d, o) in VARIANTS.items()])
    chunks = np.array_split(np.arange(B), 4)
    boot = run_parallel(resamples, [(data[v], d, o, fits[i][1], c)
                                    for i, (v, (_, d, o)) in enumerate(VARIANTS.items()) for c in chunks])
    parts = []
    for i, v in enumerate(VARIANTS):
        draws = np.concatenate(boot[4 * i: 4 * i + 4])
        t = pd.DataFrame(EFFECT_LABELS, columns=["group", "effect"])
        t.insert(0, "variant", v)
        t["n"], t["lambda"] = len(data[v]), fits[i][1]
        t["odds_ratio"] = np.exp(fits[i][0])
        t["low"], t["high"] = np.exp(percentile_interval(draws))
        parts.append(t)
    out = pd.concat(parts, ignore_index=True)
    # Without missing values there is no "Not recorded" effect to estimate
    out.loc[(out["variant"] == "Only fully recorded attacks") & (out["effect"] == "Not recorded"), ["odds_ratio", "low", "high"]] = np.nan
    save_table(out, "05_sensitivity")
    print(out[out["effect"].isin(SHOWN)].pivot_table(index="variant", columns="effect", values="odds_ratio", sort=False).round(2).to_string())

    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 7.4), sharey=True)
    names = list(VARIANTS)
    pos = np.arange(len(names))[::-1]
    for ax, effect in zip(axes.flat, SHOWN):
        t = out[out["effect"] == effect].set_index("variant").loc[names]
        main_row = t.iloc[0]
        ax.axvspan(main_row["low"], main_row["high"], color=BLUE, alpha=0.12, lw=0)
        ax.axvline(1, color=LIGHT, lw=1)
        colours = [BLUE] + [ORANGE] * (len(names) - 1)
        for p, (_, r), c in zip(pos, t.iterrows(), colours):
            ax.errorbar(r["odds_ratio"], p, xerr=[[r["odds_ratio"] - r["low"]], [r["high"] - r["odds_ratio"]]],
                        fmt="o" if c == BLUE else "s", ms=3.2, lw=1, color=c)
        ax.set_xscale("log")
        lo, hi = min(t["low"].min(), 1), max(t["high"].max(), 1)
        ticks = [v for v in (0.125, 0.25, 0.5, 1, 2, 4, 8, 16) if lo / 1.35 <= v <= hi * 1.35]
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.set_xlim(min(lo / 1.15, ticks[0]), max(hi * 1.15, ticks[-1]))
        ax.set_yticks(pos, [f"{n} ({len(data[n]):,})" for n in names], fontsize=7)
        ax.set_title("Age 50+ (vs 18–24)" if effect == "50+" else effect)
        ax.grid(axis="x")
    fig.supxlabel("Odds ratio for a fatal outcome, 95% bootstrap interval (log scale). Shaded: main analysis.", fontsize=9)
    save(fig, "05_sensitivity")


if __name__ == "__main__":
    main()
