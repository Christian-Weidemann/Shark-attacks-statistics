"""Check the cleaning rules on typical raw values, and the saved file itself."""

import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data_cleaning as dc
from src.data_handling import (ACTIVITY_LEVELS, ALL_MODEL_FEATURES, SPECIES_LEVELS, build_preprocessor,
                               encode_features, get_fixed_categories, load_shark_data)


@pytest.mark.parametrize("raw, clean", [("Y", "Y"), (" y ", "Y"), ("Y x 2", "Y"), (" N", "N"),
                                        ("UNKNOWN", None), ("F", None), ("M", None), (np.nan, None)])
def test_fatal(raw, clean):
    assert dc.clean_fatal(raw) == clean


@pytest.mark.parametrize("date, column, year", [
    ("25-Aug-1990", 1990, 1990), (datetime(2024, 7, 4), 2026, 2024), ("27th November", 2025, 2025), (1957, 1957, 1957),
    ("19955", 1954, 1954), ("Jun-1018", 2018, 2018), ("1970s", 1970, 1975), ("1941-1945", 0, 1943), ("Ca. 1950", 1950, 1950),
    ("Before 1906", 0, None), ("After 2013", 0, None), ("1896-1913", 0, None), ("No date", 0, None),
    ("12-Jun-1978", 1878, None), ("Reported 01-Oct-1888, but took place around 1868", 1868, 1868),
    ("1898 (soon after the close of the war)", 1898, 1898)])
def test_year(date, column, year):
    assert dc.clean_year(date, column) == year


@pytest.mark.parametrize("date, month", [
    ("25-Aug-1990", 8), ("Reported 02-June 2023", 6), ("11-May2015", 5), ("190Feb-2010", 2), ("20-Ap-2001", 4),
    ("2017.06.05", 6), ("12-30-1980", 12), (datetime(2024, 7, 4), 7), ("4th July", 7), ("Sept 1950", 9),
    ("May-Jun-1965", None), ("1957", None), ("Summer 1950", None), ("1954 (same day as 1954.00.00.f)", None)])
def test_month(date, month):
    assert dc.clean_month(date) == month


def test_local_month():
    assert [dc.to_local_month(m, "S") for m in (1, 6, 7, 12)] == [7, 12, 1, 6]
    assert dc.to_local_month(3, "N") == 3 and dc.to_local_month(3, None) is None


@pytest.mark.parametrize("raw, clean", [
    ("14h30", "afternoon"), ("0830", "morning"), ("1130hrs", "morning"), ("8:04 pm", "evening"), ("9h", "morning"),
    ("15h00j", "afternoon"), ("Late afternoon", "afternoon"), ("After noon", "afternoon"), ("Just before noon", "midday"),
    ("Midnight", "night"), ("09h30 / 15h30", None), ("2 hrs before sunset", None), ("A.M.", None), ("?", None)])
def test_time(raw, clean):
    assert dc.clean_time(raw) == clean


@pytest.mark.parametrize("raw, clean", [
    (17, "10-17"), ("18", "18-24"), ("7 or 8", "0-9"), ("6½", "0-9"), ("18 months", "0-9"), ("40s", "35-49"), ("60s", "50+"),
    ("50+", "50+"), ("!6", "10-17"), ("30s", None), ("28 & 22", None), ("21 & ?", None), ("Teen", None), ("adult", None)])
def test_age_band(raw, clean):
    assert dc.clean_age_band(raw) == clean


@pytest.mark.parametrize("raw, clean", [
    ("Surfing", "surfing"), ("Fell overboard", "other"), ("Spearfishing", "spearfishing"), ("Surf fishing", "fishing"),
    ("Scuba diving (but on surface)", "diving"), ("Swimming on surface", "swimming"), ("Feeding fish", "other"),
    ("Swimming ashore from fishing boat", "swimming"), ("Dived into the water", "swimming"), ("Playing in the surf", "swimming"),
    ("Swimming in waist-deep water", "swimming"), ("In waist-deep water", "wading"), ("Surfing / wading", "surfing, wading"),
    ("Diving for abalone", "diving, fishing"), ("Fell overboard from sponge vessel", "other"),
    ("Dangling feet in the water", "other"), ("Undisclosed", None), ("?", None)])
def test_activity(raw, clean):
    assert dc.clean_activity(raw) == clean


@pytest.mark.parametrize("raw, species, size", [
    ("White shark, 3 m to 4 m [10' to 13']", "white", 3.5), ("Tiger shark, 9'6\"", "tiger", 2.90), ("18\" to 24\" shark", None, 0.53),
    ("Zambesi shark", "bull", None), ("Raggedtooth shark, 2 m", "sand tiger", 2.0), ("Grey nurse shark", "sand tiger", None),
    ("Sand tiger shark", "sand tiger", None), ("Nurse shark", "nurse", None), ("Whitetip reef shark", "whitetip reef", None),
    ("Oceanic whitetip shark", "oceanic whitetip", None), ("small shark with white-tipped dorsal fin", None, None),
    ("Bull or tiger shark", "tiger, bull", None), ("3 m shark seen in vicinity", None, None), ("60-lb shark", None, None),
    ("Grey nurse shark, 2,7 m [9'], 200-lb", "sand tiger", 2.7), ("1.8 m to 2 m blacktip reef shark", "blacktip reef", 1.9)])
def test_shark(raw, species, size):
    assert dc.clean_species(raw) == species
    assert dc.clean_size(raw) == (None if size is None else pytest.approx(size, abs=0.01))


@pytest.mark.parametrize("country, state, clean", [
    ("USA", "Hawaii", ("United States", dc.EIP, "N")), ("USA", "Puerto Rico", ("Puerto Rico", dc.TA, "N")),
    ("USA", None, ("United States", None, "N")), (" TONGA", None, ("Tonga", dc.CIP, "S")),
    ("COLUMBIA", "Sucre", ("Colombia", dc.TA, "N")), ("MEXICO", "Vera Cruz", ("Mexico", dc.TA, "N")),
    ("CANADA", "Vancouver", ("Canada", dc.TNP, "N")), ("RED SEA?", None, (None, dc.WIP, "N")),
    ("KOREA", "South Korea", ("South Korea", dc.TNP, "N")), (None, None, (None, None, None))])
def test_place(country, state, clean):
    assert dc.clean_place(country, state) == clean


def test_unknown_country_is_reported():
    with pytest.raises(ValueError):
        dc.clean_place("Atlantis", None)


# ---------- The saved file ----------

@pytest.fixture(scope="module")
def saved():
    return pd.read_csv(dc.CLEAN_PATH)


def test_saved_columns_follow_the_privacy_rule(saved):
    assert list(saved.columns) == dc.CLEAN_COLUMNS
    assert not {"Name", "Injury", "Location", "Source", "Investigator or Source", "Case Number"} & set(dc.RAW_COLUMNS)
    pd.testing.assert_frame_equal(saved, saved.sort_values(dc.CLEAN_COLUMNS, na_position="last").reset_index(drop=True))


def test_saved_values_are_valid(saved):
    allowed = {"fatal": {"Y", "N"}, "sex": {"M", "F"}, "season": set(dc.SEASONS.values()),
               "time_of_day": {"morning", "midday", "afternoon", "evening", "night"},
               "age_band": {b for _, b in dc.AGE_BANDS}, "country": set(dc.COUNTRIES),
               "marine_realm": {dc.TNA, dc.TNP, dc.TA, dc.TEP, dc.WIP, dc.CIP, dc.EIP, dc.TSA, dc.TSAF, dc.TAUS}}
    for col, values in allowed.items():
        assert set(saved[col].dropna()) <= values, col
    assert saved[["fatal", "year"]].notna().all().all()
    assert saved["year"].between(1860, dc.LAST_YEAR).all()
    assert saved["month"].dropna().isin(range(1, 13)).all()
    assert saved["shark_size_m"].dropna().between(0.2, 7).all()
    assert (saved["local_month"].map(dc.SEASONS).fillna("") == saved["season"].fillna("")).all()
    for col, levels in {"activity": ACTIVITY_LEVELS, "species": SPECIES_LEVELS}.items():
        assert set(saved[col].dropna().str.split(", ").explode()) == set(levels), col


def test_encoding(saved):
    df = encode_features(saved)
    assert (df["act_surfing"] == saved["activity"].fillna("").str.contains(r"\bsurfing").astype(int)).all()
    assert (df["sp_blacktip"] == saved["species"].fillna("").map(lambda s: int("blacktip" in s.split(", ")))).all()
    assert (df["activity_missing"] + df.filter(regex="^act_").max(axis=1) == 1).all()
    assert np.allclose((df["season_sin"] ** 2 + df["season_cos"] ** 2).dropna(), 1)
    X, y = load_shark_data()
    assert list(X.columns) == ALL_MODEL_FEATURES and set(y) == {0, 1}
    Z = build_preprocessor(get_fixed_categories(X)).fit_transform(X)
    assert Z.shape[0] == len(y) and np.isfinite(Z).all()


@pytest.mark.skipif(not dc.RAW_PATH.exists(), reason="the raw spreadsheet is not in Git")
def test_saved_file_is_up_to_date(saved):
    fresh, log = dc.clean(dc.load_raw())
    assert re.search("Outcome recorded", log["step"].iloc[-1]) and log["rows_left"].iloc[-1] == len(saved)
    pd.testing.assert_frame_equal(fresh.astype(object).where(fresh.notna(), None).astype(str),
                                  saved.astype({"month": "Int64", "local_month": "Int64"}).astype(object).pipe(
                                      lambda d: d.where(d.notna(), None)).astype(str))
