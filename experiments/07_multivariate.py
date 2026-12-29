"""Experiment 7. What kinds of attacks are in the data? Multiple correspondence analysis (MCA).

MCA is principal component analysis for categorical variables. The outcome does not shape the
map; fatal and non-fatal attacks are placed on it afterwards.
"""

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.analysis_data import load_analysis_data
from src.design import ACTIVITIES
from src.inference import run_parallel
from src.mca import MCA, permuted_eigenvalues
from src.plotting import BLUE, GREY, LIGHT, ORANGE, PURPLE, TEAL, WIDTH, place_labels, save, save_table

PERMUTATIONS, NOT_RECORDED = 200, "not recorded"


def profile_table(df):
    """One label per variable and attack. Rare levels are merged, because MCA overweights them."""
    first = ["act_spearfishing", "act_diving", "act_surfing", "act_fishing", "act_swimming", "act_wading", "act_other"]
    assert set(first) == set(ACTIVITIES)
    activity = pd.Series(NOT_RECORDED, index=df.index)
    for c in reversed(first):                       # with several activities, the most specific one wins
        activity[df[c] == 1] = c[4:]
    species = pd.Series("other species", index=df.index)
    species[df["species_missing"] == 1] = NOT_RECORDED
    for c in ["bull", "tiger", "white"]:
        species[df[f"sp_{c}"] == 1] = c
    small = {"Temperate South America": "Other realm", "Tropical Eastern Pacific": "Other realm"}
    return pd.DataFrame({
        "Period": pd.cut(df["year"], [0, 1919, 1959, 1989, 2100], labels=["1860–1919", "1920–59", "1960–89", "1990–2025"]).astype(str),
        "Realm": df["marine_realm"].replace(small).fillna("Other realm"),
        "Activity": activity,
        "Season": df["season"].fillna(NOT_RECORDED),
        "Time": df["time_of_day"].replace({"night": "evening"}).fillna(NOT_RECORDED),
        "Age": df["age_band"].replace({"0-9": "under 18", "10-17": "under 18", "18-24": "18–34", "25-34": "18–34",
                                       "35-49": "35+", "50+": "35+"}).fillna(NOT_RECORDED),
        "Species": species,
        "Size": pd.cut(df["shark_size_m"], [0, 1.5, 3, 10], labels=["up to 1.5 m", "1.5–3 m", "over 3 m"]).astype(object).fillna(NOT_RECORDED),
    })


def main():
    df = load_analysis_data()
    y = df["y"].to_numpy()
    X = profile_table(df)
    m = MCA().fit(X)
    documented = (X != NOT_RECORDED).sum(axis=1).to_numpy()

    # Make the axes point the same way on every computer
    for d, up in [(0, documented), (1, X["Species"].eq("white").to_numpy())]:
        if np.corrcoef(m.rows_[:, d], up)[0, 1] < 0:
            m.rows_[:, d] *= -1
            m.categories_[d] *= -1

    null = np.array([e[:20] for e in run_parallel(permuted_eigenvalues, [(X, s) for s in range(PERMUTATIONS)])])
    limit = np.quantile(null, 0.95, axis=0)
    share = m.benzecri()
    kept = int(np.argmin(m.eigenvalues_[:20] > limit))
    print(f"{X.shape[1]} variables, {len(m.columns_)} categories. {kept} dimensions beat shuffled data.")
    print("Share of corrected inertia:", np.round(share[:5], 3))
    print("Correlation of dimension 1 with the number of recorded fields:", round(np.corrcoef(m.rows_[:, 0], documented)[0, 1], 2))
    for d in range(3):
        print(f"AUC of dimension {d + 1} alone for a fatal outcome: {roc_auc_score(y, m.rows_[:, d]):.2f}")

    top = pd.concat([pd.DataFrame({"dimension": d + 1, "category": m.columns_, "coordinate": m.categories_[d].to_numpy(),
                                   "contribution": m.contributions_[d].to_numpy()}).nlargest(10, "contribution") for d in range(3)])
    print(top.round(3).to_string(index=False))
    save_table(top, "07_mca_top_contributions")
    save_table(m.categories_.iloc[:, :3].rename(columns=lambda d: f"dim{d + 1}").reset_index(names="category"), "07_mca_coordinates")
    pts = pd.DataFrame([m.project_group(y == v)[:3] for v in (1, 0)], index=["fatal", "not fatal"], columns=["dim1", "dim2", "dim3"])
    print(pts.round(3).to_string())
    save_table(pts, "07_mca_outcome_position", index=True)

    # ---------- How many dimensions are real ----------
    fig, ax = plt.subplots(figsize=(WIDTH * 0.7, 2.6))
    k = np.arange(1, 16)
    ax.plot(k, m.eigenvalues_[:15], "o-", color=BLUE, ms=4, label="Shark attack data")
    ax.plot(k, limit[:15], "s--", color=GREY, ms=3, label="95th percentile, columns shuffled")
    ax.set(xlabel="Dimension", ylabel="Inertia (eigenvalue)", title="The first two dimensions stand out", ylim=(0, None))
    ax.set_xticks(k)
    ax.grid(axis="y")
    ax.legend(loc="upper right")
    save(fig, "07_mca_scree")

    # ---------- Map of categories ----------
    styles = {"Period": (ORANGE, "D"), "Realm": (BLUE, "o"), "Activity": (TEAL, "^"), "Species": (PURPLE, "s"), "Size": ("#8a6d00", "P"),
              "Season": (GREY, "v"), "Time": (GREY, "<"), "Age": (GREY, ">")}
    fig, ax = plt.subplots(figsize=(WIDTH, 6.2))
    ax.axhline(0, color=LIGHT, lw=0.8)
    ax.axvline(0, color=LIGHT, lw=0.8)
    C = m.categories_
    for var, (c, mk) in styles.items():
        rows = [i for i in C.index if i.startswith(var + "=")]
        ax.scatter(C.loc[rows, 0], C.loc[rows, 1], color=c, marker=mk, s=20, label=var, zorder=3)
    quality = m.contributions_[[0, 1]].max(axis=1)
    named = quality[quality >= 1 / len(C)].index
    texts = [(C.loc[i, 0], C.loc[i, 1], i.split("=")[1].replace("Temperate Northern", "Temp. N").replace("Temperate", "Temp.")
              .replace(NOT_RECORDED, f"{i.split('=')[0].lower()} {NOT_RECORDED}"), styles[i.split("=")[0]][0]) for i in named]
    for name, mk in [("fatal", "X"), ("not fatal", "P")]:
        px, py = pts.loc[name, ["dim1", "dim2"]]
        ax.scatter(px, py, marker=mk, s=90, color="black", edgecolor="white", lw=0.8, zorder=5, label="All fatal attacks" if name == "fatal" else "All non-fatal attacks")
    ax.set(xlabel=f"Dimension 1 ({share[0]:.0%} of corrected inertia): poorly to well documented",
           ylabel=f"Dimension 2 ({share[1]:.0%})")
    ax.margins(0.1)
    fig.legend(loc="outside lower center", ncols=5)
    place_labels(fig, ax, texts, np.vstack([C.iloc[:, :2], pts[["dim1", "dim2"]]]))
    save(fig, "07_mca_map")


if __name__ == "__main__":
    main()
