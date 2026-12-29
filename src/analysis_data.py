"""Load the modelling data and apply a few documented corrections.

``data/processed/shark_clean.csv`` is never changed. The corrections below are made in
memory, by looking up the raw text of each row in ``GSAF5.xls`` through ``row_id``.
Pass ``corrected=False`` to get the CSV exactly as it was saved.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_PATH = ROOT / "data" / "processed" / "shark_clean.csv"
RAW_PATH = ROOT / "data" / "source_data" / "GSAF5.xls"

# "board" in the surfing pattern of the cleaning notebook also matches these phrases.
NOT_A_BOARD = r"overboard|over board|aboard|on ?board|boarded|boarding house"
REAL_BOARD = r"surf|boogie|boggie|body.?board|paddle|kite|sail|skim|wake|foil|knee|\bsup\b|ski"


def load_raw() -> pd.DataFrame:
    """Raw spreadsheet with the same ``row_id`` as the cleaned CSV."""
    raw = pd.read_excel(RAW_PATH, engine="calamine")
    raw.columns = raw.columns.str.strip()
    raw = raw.dropna(how="all").reset_index(drop=True)
    raw.insert(0, "row_id", raw.index + 1)
    return raw


def load_analysis_data(corrected: bool = True, verbose: bool = False) -> pd.DataFrame:
    """One row per attack, with ``y`` (1 = fatal), ``outcome_recorded`` and ``incident``."""
    df = pd.read_csv(CLEAN_PATH)
    raw = load_raw()[["row_id", "Type", "Activity", "Species", "Fatal Y/N", "Injury", "Date", "Location"]]
    df = df.merge(raw, on="row_id", how="left", validate="one_to_one")
    if not (df["type"] == df["Type"]).all():
        raise ValueError("row_id no longer matches GSAF5.xls: re-run notebooks/data_cleaning.ipynb")

    df["y"] = (df["fatal"] == "Y").astype(int)
    outcome = df["Fatal Y/N"].astype(str).str.strip().str.upper()
    df["outcome_recorded"] = outcome.str.startswith(("Y", "N")) & ~outcome.isin(["NAN", "NQ"])

    # Victims of the same incident share a date and a place
    known = df["Date"].notna() & df["Location"].notna()
    key = df["Date"].astype(str) + "|" + df["Location"].astype(str)
    df["incident"] = pd.factorize(key.where(known, "row" + df["row_id"].astype(str)))[0]

    if corrected:
        counts = _apply_corrections(df)
        if verbose:
            print("Corrections (rows changed):", counts)
    return df.drop(columns=["Type", "Activity", "Species", "Fatal Y/N", "Injury", "Date", "Location"])


def _apply_corrections(df: pd.DataFrame) -> dict:
    activity = df["Activity"].astype(str).str.lower()
    species = df["Species"].astype(str).str.lower()
    counts = {}

    # 1. "Fell overboard" was labelled surfing. Move it to "other" unless another activity is named.
    wrong = (df["act_surfing"] == 1) & activity.str.contains(NOT_A_BOARD) & ~activity.str.contains(REAL_BOARD)
    df.loc[wrong, "act_surfing"] = 0
    act_cols = [c for c in df.columns if c.startswith("act_")]
    df.loc[wrong & (df[act_cols].sum(axis=1) == 0), "act_other"] = 1
    counts["overboard: surfing -> other"] = int(wrong.sum())

    # 2. "Spearfishing" also matched "fish". Make act_fishing mean fishing without a spear.
    both = (df["act_spearfishing"] == 1) & (df["act_fishing"] == 1)
    df.loc[both, "act_fishing"] = 0
    counts["spearfishing: no longer also fishing"] = int(both.sum())

    # 3. Local names of two listed species (used by the full model only)
    for column, pattern in {"sp_bull": r"zambe[sz]i", "sp_sand_tiger": r"ragged.?tooth"}.items():
        hit = species.str.contains(pattern) & (df[column] == 0)
        df.loc[hit, column] = 1
        df.loc[hit, "species_missing"] = 0
        counts[f"local name -> {column}"] = int(hit.sum())

    # 4. Blank outcome, but the injury text is exactly "FATAL"
    hit = ~df["outcome_recorded"] & (df["Injury"].astype(str).str.strip().str.upper() == "FATAL")
    df.loc[hit, "y"] = 1
    df.loc[hit, "outcome_recorded"] = True
    counts["blank outcome, injury says FATAL"] = int(hit.sum())
    return counts
