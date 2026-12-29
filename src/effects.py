"""The odds ratios and example cases that the report compares.

Each effect is the difference in log-odds between two made-up attacks that differ in one
thing. This works the same for every model (spline or line, scaled or not, any penalty).
"""

import numpy as np
import pandas as pd

from src.design import ACTIVITIES, LEVELS, SPECIES

ACTIVITY_NAMES = {"act_surfing": "Surfing", "act_wading": "Wading", "act_diving": "Diving",
                  "act_fishing": "Fishing", "act_spearfishing": "Spearfishing",
                  "act_other": "Other (e.g. fell overboard)", "activity_missing": "Not recorded"}


def attack(activity="act_swimming", season_month=7, **changes):
    """One attack. ``season_month`` is the local month: 7 is mid-summer, 1 mid-winter."""
    angle = 2 * np.pi * (season_month - 1) / 12
    row = {"year": 2010, "season_sin": np.sin(angle), "season_cos": np.cos(angle), "season_missing": 0,
           "time_of_day": "morning", "marine_realm": "Temperate Northern Atlantic", "sex": "M",
           "age_band": "18-24", "activity_missing": 0, "log_shark_size": np.nan,
           "shark_size_m_missing": 1, "species_missing": 1}
    row.update({c: 0 for c in ACTIVITIES + SPECIES})
    row[activity] = 1
    row.update(changes)
    return row


def _effects():
    base = attack()
    out = []                                              # (group, label, attack, reference attack)
    for col, name in ACTIVITY_NAMES.items():
        out.append(("Activity (vs swimming)", name, attack(col), base))
    for realm in LEVELS["marine_realm"][1:-1]:
        out.append(("Marine realm (vs Temperate N Atlantic)", realm.replace("Northern", "N"),
                    attack(marine_realm=realm), base))
    names = {"0-9": "0–9", "10-17": "10–17", "25-34": "25–34", "35-49": "35–49", "50+": "50+", "Unknown": "Not recorded"}
    for band, name in names.items():
        out.append(("Age (vs 18–24)", name, attack(age_band=band), base))
    for t in LEVELS["time_of_day"][1:]:
        out.append(("Time of day (vs morning)", "Not recorded" if t == "Unknown" else t.capitalize(),
                    attack(time_of_day=t), base))
    out.append(("Other", "Female (vs male)", attack(sex="F"), base))
    out.append(("Other", "Winter (vs summer)", attack(season_month=1), base))
    out.append(("Other", "Year 1950 (vs 2010)", attack(year=1950), base))
    return out


EFFECTS = _effects()
EFFECT_LABELS = [(g, l) for g, l, _, _ in EFFECTS]
_A = pd.DataFrame([a for _, _, a, _ in EFFECTS])
_B = pd.DataFrame([b for _, _, _, b in EFFECTS])

PROFILES = {
    "Surfer, Temperate Australasia, 2015": attack("act_surfing", marine_realm="Temperate Australasia", year=2015),
    "Surfer, Temperate Australasia, 1960": attack("act_surfing", marine_realm="Temperate Australasia", year=1960),
    "Swimmer, Temperate N Atlantic, 2015": attack("act_swimming", year=2015),
    "Swimmer, Western Indo-Pacific, 2015": attack("act_swimming", marine_realm="Western Indo-Pacific", year=2015),
    "Spearfisher, Central Indo-Pacific, 2015": attack("act_spearfishing", marine_realm="Central Indo-Pacific", year=2015),
}
_P = pd.DataFrame(list(PROFILES.values()))


def effect_table(model) -> np.ndarray:
    """Log odds ratios, in the order of ``EFFECT_LABELS``."""
    return model.logit(_A) - model.logit(_B)


def profile_risks(model) -> np.ndarray:
    return model.predict_proba(_P)


def effect_design(design):
    """Rows (attack minus reference) in model-matrix form, for Wald intervals."""
    return design.transform(_A) - design.transform(_B)
