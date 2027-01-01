"""Turn the raw spreadsheet GSAF5.xls into data/processed/shark_clean.csv.

Run from any folder:  python src/data_cleaning.py

Privacy: we ensure compliance with data minimisation and other GDPR principles.
- Only the columns in RAW_COLUMNS are kept when the spreadsheet is opened. Name, injury,
  location, source, links and case numbers are never used.
- The date is only used to find the year and the month. It is not kept, and neither is any
  day, row number or free text.
- Exact age is reduced to an age band.
- The rows are sorted by their own values, so their order does not lead back to the source.

Main rule for unclear values: a value is kept only if every reading of the raw text gives the
same clean value ("7 or 8" is in age band 0-9). Otherwise it is missing. Nothing is guessed or
filled in here. Encoding and imputation are done in data_handling.py.
"""

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "source_data" / "GSAF5.xls"
CLEAN_PATH = ROOT / "data" / "processed" / "shark_clean.csv"
LOG_PATH = ROOT / "data" / "processed" / "cleaning_log.csv"

RAW_COLUMNS = ["Date", "Year", "Type", "Country", "State", "Activity", "Sex", "Age",
               "Fatal Y/N", "Time", "Species"]
CLEAN_COLUMNS = ["fatal", "year", "month", "local_month", "season", "time_of_day", "country",
                 "marine_realm", "activity", "species", "shark_size_m", "sex", "age_band"]
LAST_YEAR = 2025                    # the snapshot ends in November 2025


def text(value):
    """Lower-case text with single spaces; "" for an empty cell."""
    if pd.isna(value):
        return ""
    s = str(value).replace("\xa0", " ").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def only_value(values):
    """The value itself if all readings agree, otherwise None."""
    values = set(values)
    return values.pop() if len(values) == 1 else None


# ---------------------------------------------------------------- Outcome and type

def clean_fatal(value):
    """Y or N. Anything else (blank, UNKNOWN, F, M, Nq) is an unrecorded outcome."""
    s = text(value)
    if re.fullmatch(r"y( x \d+)?", s):
        return "Y"
    return "N" if s == "n" else None


def is_unprovoked(value):
    return text(value) == "unprovoked"


# ---------------------------------------------------------------- Year and month

def clean_year(date, year_column):
    """Year of the attack, correct to within 5 years, or None.

    "Ca. 1950" -> 1950, "1970s" -> 1975, "1941-1945" -> 1943.
    "Before 1906" and "After 2013" only give a limit, so the year is unknown.
    """
    s = text(date)
    if re.search(r"\b(before\w*|prior to|after (\w+ )?\d{4})\b", s):
        return None
    s = re.split(r"happened|took place", s)[-1]          # "Reported 1888, but took place around 1868"
    years = [int(y) for y in re.findall(r"(?<!\d)\d{4}(?!\d)(?!s)", s)]
    years += [int(d) + k for d in re.findall(r"(?<!\d)(\d{3}0)s", s) for k in (0, 10)]
    years = [y for y in years if 1500 <= y <= LAST_YEAR]
    column = pd.to_numeric(year_column, errors="coerce")
    column = int(column) if pd.notna(column) and 1500 <= column <= LAST_YEAR else None
    if not years:
        return column                                    # "27th November", "19955"
    if max(years) - min(years) > 10:
        return None
    year = (min(years) + max(years)) // 2
    if column is not None and abs(year - column) > 5:
        return None                                      # the two columns contradict each other
    return year


MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def clean_month(date):
    """Month 1-12, or None if there is no month or more than one ("May-Jun 1965")."""
    if isinstance(date, (dt.datetime, dt.date)) and not pd.isna(date):
        return date.month
    s = text(date)
    found = re.findall(r"(?<![a-z])(jan|feb|mar|apr?|may|jun|jul|aug|sep|oct|nov|dec)"
                       r"(?=$|[^a-z]|uary|ruary|ch|il|e\b|y\b|ust|t\b|tember|ober|ember)", s)
    if found:
        return only_value(MONTHS.index("apr" if m == "ap" else m) + 1 for m in found)
    m = (re.search(r"(?<!\d)\d{4}[-./](\d{1,2})[-./]\d{1,2}(?!\d)", s)          # 2017.06.05
         or re.search(r"(?<!\d)(\d{1,2})-(?:1[3-9]|2\d|3[01])-\d{4}(?!\d)", s))  # 12-30-1980
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 12 else None


SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def to_local_month(month, hemisphere):
    """Shift southern months by six, so that month 7 is mid-summer everywhere."""
    if month is None or hemisphere is None:
        return None
    return (month + 5) % 12 + 1 if hemisphere == "S" else month


def find_year_cutoff(years):
    """First year with regular records: the first change point in log(1 + attacks per year)."""
    import ruptures as rpt
    counts = years.dropna().astype(int).value_counts().reindex(range(1500, LAST_YEAR + 1), fill_value=0)
    signal = np.log1p(counts.sort_index().to_numpy(float)).reshape(-1, 1)
    breaks = rpt.Pelt(model="l2", min_size=10).fit(signal).predict(pen=200)
    return 1500 + breaks[0]


# ---------------------------------------------------------------- Time of day

def part_of_day(hour):
    if 5 <= hour <= 11:
        return "morning"
    if 12 <= hour <= 13:
        return "midday"
    if 14 <= hour <= 16:
        return "afternoon"
    if 17 <= hour <= 20:
        return "evening"
    return "night"


def clock_hours(s):
    """All clock times in the text, as whole hours."""
    m = re.fullmatch(r"(\d{1,2})(\d{2})", s) or re.fullmatch(r"(\d{1,2})\.(\d+)", s)   # 0830, 15.5
    if m:
        return [int(m.group(1))]
    hours = [int(h) for h in re.findall(r"(?<!\d)(\d{2})\d{2} ?hrs?\b", s)]                # 1130hrs
    for h in re.findall(r"(?<![\d.h:])(\d{1,2}) ?[hj:](?!r|ours)", s):                      # 14h30, 9h, 8:04
        hours.append(int(h) + (12 if re.search(r"p\.?m", s) and int(h) < 12 else 0))
    return hours


def clean_time(value):
    s = text(value).strip("\"`'. ")
    if re.search(r"\d+ (hours?|hrs?|minutes?) (before|after)", s):
        return None                                      # relative to something else
    hours = [h for h in clock_hours(s) if h <= 24]
    if hours:
        return only_value(part_of_day(h % 24) for h in hours)
    if re.search(r"after ?n\w*n", s):
        return "afternoon"
    if re.search(r"noon|midday|lunch", s):
        return "midday"
    if re.search(r"dusk|sunset|sundown|evening", s):
        return "evening"
    if re.search(r"night|after dark", s):
        return "night"
    if re.search(r"morning|dawn|daybreak", s):
        return "morning"
    return None                                          # includes "A.M." and "P.M."


# ---------------------------------------------------------------- Person

def clean_sex(value):
    s = text(value)
    return "M" if re.fullmatch(r"m( x \d+)?", s) else "F" if s == "f" else None


AGE_BANDS = [(9, "0-9"), (17, "10-17"), (24, "18-24"), (34, "25-34"), (49, "35-49"), (110, "50+")]


def age_band_of(age):
    return next(band for top, band in AGE_BANDS if age < top + 1)


def clean_age_band(value):
    """Age band, if every age in the text falls in the same one ("7 or 8", "40s", "50+")."""
    s = text(value).replace("!", "1").replace("½", ".5")          # "!6" is a typing slip for "16"
    if "month" in s:
        return "0-9"
    if s == "elderly" or re.fullmatch(r"([5-9]\d)\+|>([5-9]\d)", s):
        return "50+"
    if "?" in s and "&" in s or re.search(r"\d\+|>|mid", s):
        return None
    ages = [float(a) for a in re.findall(r"\d+(?:\.\d+)?", s)]
    if re.fullmatch(r"\d0'?s", s):
        ages.append(ages[0] + 9)
    if not ages or max(ages) > 110:
        return None
    return only_value(age_band_of(a) for a in ages)


# ---------------------------------------------------------------- Activity

NO_ACTIVITY = r"[\W_]*|x|male|hilo|unknown.*|undisclosed|not stated"

# Phrases that contain an activity word but describe something else. They are removed first.
MISLEADING = [
    r"\b(fell|fall\w*|jump\w*|leapt|wash\w*|swept|thrown|knocked|dragged|dropped|dived|went) (or \w+ )?over ?boa?rd",
    r"\bover ?boa?rd\b|\baboard\b|\bon ?board\b|\bboarding\b(?= house)",
    r"\b(fishing|sponge|sealing|pearling|whaling) (vessel|boat|schooner|dinghy|net\b(?=[^s]|$)|trawler|lugger|luggers|bait)",
    r"\bfishing nets?\b", r"\bbaitfish\b", r"\b(feeding|photographing|observing) fish\b", r"\bbait box\b",
    r"\bseal (colony)\b", r"\bprawn net\b(?= near)", r"\brow of nets\b", r"\bdate palm.*",
    r"\bnear fish traps\b", r"\bdiving seabirds\b", r"\bsurf carnival\b", r"\bsurfboat\b", r"\bfloating stage\b",
    r"\bsewage.*", r"\bcrayfish cage.*",
    r"\bstern platform.*", r"\bstanding on his hands\b", r"\bimitating.*", r"\bsunbathing.*",
    r"\bto (bathers|swimmers).*", r"\bwhale[- ]watching\b", r"\bjumped (into|in)\b",
    r"\bwarn bathers.*", r"\bthe captain fired.*",
]
TYPING_SLIPS = {"swmming": "swimming", "swimmingq": "swimming", "batin": "bathing", "stamding": "standing",
                "sittting": "sitting", "fihing": "fishing", "surfng": "surfing", "surf-sking": "surf-skiing",
                "boggie": "boogie", "boardin": "boarding", "spearfishingat": "spearfishing at"}

GATHERING = (r"abalone|abaone|paua|perlemoen|trochus|scallop|lobster|cray ?fish|crab|clam|oyster|urchin|"
             r"trepang|beche-de-mer|bivalve|mollusc|shellfish|sponge|seaweed|shrimp|prawn|squid|octopus|opihi|"
             r"turtle|sardines|bichiques|sea stars")

ACTIVITIES = {
    "spearfishing": r"spear",
    "diving": (r"\bdiving(?! (in)?to (the )?water| off| by)|\b(free|skin|scuba|night|shell|scallop) ?-?div|scuba|hookah|"
               r"\bdiver\b|\bconch diver|ascending from a dive|dived (for|to pick)"),
    "fishing": (r"\bfishing|\w-fishing|\bfish(ing)? (from|traps?)|netting|\bnet\b|trawl|seine|seining|\bangling|"
                r"\w+ing (\w+ )?fish\b|fish weir|" + GATHERING),
    "surfing": (r"surfing|surf[- ]?board|surf[- ]?ski|surf paddl|paddle[- ]?ski|surf race|surfmat|scurfing|"
                r"body[- ]?board|boogie|kite|wind ?-?surf|sail ?board|board sailing|skim ?board|foil|"
                r"wakeboard|kneeboard|\bsup\b|paddle?-?[- ]?board|racing ski|rescue ski|chest board|"
                r"(on|sitting on) (a|his|her) board|riding waves"),
    "wading": (r"\bwad(e|ing)\b|walking|\bstanding\b|\bstood\b|shallows|crouching|kneeling|squatting|treading for|"
               r"(sitting|lying|floating) (prone )?in (the )?(shallow|water|\d)|(washing|dangling) (his )?feet$|"
               r"ankle-deep|\bford\b"),
    "swimming": (r"swim|\bswam\b|bath|treading water|snorkel|\bdog paddl|splashing|"
                 r"\bplaying (\w+ )?in |playing .*(shallows|sandbar)|jumping in (the )?(waves|swells)|"
                 r"div(ed|ing) (in)?to (the )?(water|sea)|diving off|diving by|dived (naked|into|from)|taken as he dived"),
}
# Used only when nothing above matches
WEAK_ACTIVITIES = {"wading": r"(knee|waist|chest|hip|shoulder)-deep",
                   "swimming": r"\bfloat"}


def clean_activity(value):
    """One or more of ACTIVITIES, "other" for anything else that was recorded, or None."""
    s = text(value)
    if re.fullmatch(NO_ACTIVITY, s):
        return None
    for slip, right in TYPING_SLIPS.items():
        s = re.sub(rf"\b{slip}\b", right, s)
    s = re.sub(r"\b(in|through) (the )?surf\b", r"\1 the water", s).replace("surf bathing", "bathing")
    for phrase in MISLEADING:
        s = re.sub(phrase, " ", s)
    found = [a for a, pattern in ACTIVITIES.items() if re.search(pattern, s)]
    if not found:
        found = [a for a, pattern in WEAK_ACTIVITIES.items() if re.search(pattern, s)]
    if "spearfishing" in found and "fishing" in found:
        found.remove("fishing")                          # "fishing" means fishing without a spear
    return ", ".join(found) if found else "other"


# ---------------------------------------------------------------- Shark

NOT_A_SHARK = r"stingray|dolphin|guitarfish|shovelnose|banjo"
ONLY_NEARBY = r"vicinity|seen in (the )?area|observed in area|was seen in|area has|filmed by"

SPECIES = {
    "white": r"\bwhites?\b(?![- ]?tip)|wfite|while shark|blue pointer",
    "tiger": r"\btiger",
    "bull": r"\bbull|bu\.ll|zambe[sz]i|c\. leucas",
    "shortfin mako": r"(?<!longfin )mako",
    "lemon": r"lemon",
    "oceanic whitetip": r"oceani+c white",
    "whitetip reef": r"(whitetip|white-tipped|whtietip) reef",
    "blue": r"\"?\bblue\b\"? shark|^blue or|a \"blue\"",
    "galapagos": r"galap",
    "caribbean reef": r"carr?ib+ean r+eef",
    "dusky": r"dusky|c\. obscurus",
    "blacktip reef": r"black-?tip(ped)? \"?reef",
    "blacktip": r"bla(ck|c)-?tip\b(?! \"?reef| whaler)|limbatus",
    "silky": r"silky",
    "gray reef": r"gr[ae]y reef",
    "hammerhead": r"hammerhead",
    "broadnose sevengill": r"(seven|\b7)[ -]?gill",
    "bluntnose sixgill": r"(six|\b6)[ -]?gill",
    "nurse": r"(?<!gr[ae]y )nurse",
    "sand tiger": r"sandtiger|ragged-?tooth|gr[ae]y nurse",
    "wobbegong": r"wobbegong|carpet shark",
    "basking": r"basking",
    "spinner": r"spinner|maculi?pinnis",
    "bronze whaler": r"bron?ze|copper shark",
    "sandbar": r"sandbar",
    "porbeagle": r"porbeagle",
    "silvertip": r"silvertip|albimarginatus",
    "cookiecutter": r"cookie-?cutter",
    "angel": r"angel shark",
}


def shark_text(value):
    return re.sub(r"sand ?-?tiger", "sandtiger", text(value))


def clean_species(value):
    """All species named for the attacking shark, also uncertain ones ("bull or tiger shark")."""
    s = shark_text(value)
    if re.search(ONLY_NEARBY, s):
        return None
    if re.search(r"blacktip shark, c\. maculipinnis", s):
        return "blacktip"
    found = [name for name, pattern in SPECIES.items() if re.search(pattern, s)]
    return ", ".join(found) if found else None


NUMBER = r"(\d+(?:[.,]\d+)?)"
BETWEEN = r" ?(?:-|–|to|tp|&) ?"
UNITS = [                                                # metric first: feet are often a conversion
    (r"(?:m|metres?|meters?|m\))(?![a-z])", 1.0),
    (r"cm(?![a-z])", 0.01),
    (r"(?:'(?!')|ft|feet|foot)(?: ?\d+\"?)?", 0.3048),
    (r"(?:\"|'')", 0.0254),
]


def clean_size(value):
    """Shark length in metres. A range becomes its midpoint."""
    s = shark_text(value)
    if re.search(ONLY_NEARBY, s):
        return None
    s = re.sub(r"\d+/\d+/\d+|\bto?oth .*|bite diameter.*|mouth was.*|appear about.*|within .*|.*bite diameter", " ", s)
    s = re.sub(r"(\d+)' ?(\d+)\"", lambda m: f"{int(m[1]) + int(m[2]) / 12:.2f}'", s)     # 9'3" -> 9.25'
    s = re.sub(r"[\d,.]+ ?(?:- ?|to )?[\d,.]*[- ]?(?:kg|lbs?|llb)\b", " ", s)               # weights
    for unit, metres in UNITS:
        m = (re.search(NUMBER + r" ?-?(?:" + unit + r")?" + BETWEEN + NUMBER + r" ?-?(?:" + unit + ")", s)
             or re.search(NUMBER + r"\+? ?-?(?:" + unit + ")", s))
        if m:
            size = np.mean([float(g.replace(",", ".")) for g in m.groups()]) * metres
            return round(float(size), 2) if 0.2 <= size <= 7 else None
    return None


# ---------------------------------------------------------------- Place

# Marine realms (MEOW, Spalding et al. 2007)
TNA, TNP = "Temperate Northern Atlantic", "Temperate Northern Pacific"
TA, TEP = "Tropical Atlantic", "Tropical Eastern Pacific"
WIP, CIP, EIP = "Western Indo-Pacific", "Central Indo-Pacific", "Eastern Indo-Pacific"
TSA, TSAF, TAUS = "Temperate South America", "Temperate Southern Africa", "Temperate Australasia"

# Country: (realm, hemisphere used for the season). Realm None: decided by the state, see below.
COUNTRIES = {
    # Oceania
    "Australia": (TAUS, "S"), "New Zealand": (TAUS, "S"), "Papua New Guinea": (CIP, "S"),
    "New Caledonia": (CIP, "S"), "Fiji": (CIP, "S"), "Solomon Islands": (CIP, "S"), "Vanuatu": (CIP, "S"),
    "Tonga": (CIP, "S"), "Palau": (CIP, "N"), "Micronesia": (CIP, "N"), "Guam": (CIP, "N"),
    "Northern Mariana Islands": (CIP, "N"), "Samoa": (EIP, "S"), "American Samoa": (EIP, "S"),
    "French Polynesia": (EIP, "S"), "Cook Islands": (EIP, "S"), "Tuvalu": (EIP, "S"),
    "Kiribati": (EIP, "N"), "Marshall Islands": (EIP, "N"), "Wallis and Futuna": (None, "S"),
    # Asia and the Indian Ocean
    "Japan": (TNP, "N"), "South Korea": (TNP, "N"), "China": (TNP, "N"), "Russia": (TNP, "N"),
    "Hong Kong": (CIP, "N"), "Taiwan": (CIP, "N"), "Philippines": (CIP, "N"), "Vietnam": (CIP, "N"),
    "Thailand": (None, "N"), "Malaysia": (CIP, "N"), "Singapore": (CIP, "N"), "Indonesia": (CIP, "S"),
    "Myanmar": (WIP, "N"), "Bangladesh": (WIP, "N"), "India": (WIP, "N"), "Sri Lanka": (WIP, "N"),
    "Maldives": (WIP, "N"), "British Indian Ocean Territory": (WIP, "S"), "Iran": (WIP, "N"),
    "Iraq": (WIP, "N"), "Kuwait": (WIP, "N"), "Bahrain": (WIP, "N"), "Saudi Arabia": (WIP, "N"),
    "United Arab Emirates": (WIP, "N"), "Yemen": (WIP, "N"), "Jordan": (WIP, "N"), "Israel": (None, "N"),
    "Lebanon": (TNA, "N"), "Syria": (TNA, "N"), "Cyprus": (TNA, "N"), "Turkey": (TNA, "N"),
    "Palestinian Territory": (TNA, "N"),
    # Africa
    "South Africa": (TSAF, "S"), "Namibia": (TSAF, "S"), "Mozambique": (WIP, "S"), "Madagascar": (WIP, "S"),
    "Mauritius": (WIP, "S"), "Réunion": (WIP, "S"), "Mayotte": (WIP, "S"), "Comoros": (WIP, "S"),
    "Seychelles": (WIP, "S"), "Tanzania": (WIP, "S"), "Kenya": (WIP, "S"), "Somalia": (WIP, "N"),
    "Djibouti": (WIP, "N"), "Sudan": (WIP, "N"), "Egypt": (WIP, "N"), "Libya": (TNA, "N"),
    "Tunisia": (TNA, "N"), "Algeria": (TNA, "N"), "Morocco": (TNA, "N"), "Cape Verde": (TA, "N"),
    "Senegal": (TA, "N"), "Guinea": (TA, "N"), "Sierra Leone": (TA, "N"), "Liberia": (TA, "N"),
    "Ghana": (TA, "N"), "Nigeria": (TA, "N"), "Gabon": (TA, "S"), "Angola": (TA, "S"), "Saint Helena": (TA, "S"),
    # Europe
    "United Kingdom": (TNA, "N"), "Ireland": (TNA, "N"), "Iceland": (TNA, "N"), "Norway": (TNA, "N"),
    "Sweden": (TNA, "N"), "France": (TNA, "N"), "Monaco": (TNA, "N"), "Spain": (TNA, "N"),
    "Portugal": (TNA, "N"), "Italy": (TNA, "N"), "Malta": (TNA, "N"), "Slovenia": (TNA, "N"),
    "Croatia": (TNA, "N"), "Montenegro": (TNA, "N"), "Greece": (TNA, "N"),
    # The Americas
    "United States": (None, "N"), "Canada": (None, "N"), "Greenland": (None, "N"), "Mexico": (None, "N"),
    "Guatemala": (None, "N"), "Honduras": (TA, "N"), "Nicaragua": (None, "N"), "Costa Rica": (None, "N"),
    "Panama": (None, "N"), "El Salvador": (TEP, "N"), "Colombia": (None, "N"), "Ecuador": (TEP, "S"),
    "Peru": (TSA, "S"), "Chile": (TSA, "S"), "Argentina": (TSA, "S"), "Uruguay": (TSA, "S"),
    "Falkland Islands": (TSA, "S"), "Paraguay": (None, "S"), "Brazil": (TA, "S"), "Venezuela": (TA, "N"),
    "Guyana": (TA, "N"), "Belize": (TA, "N"), "Bermuda": (TA, "N"), "Bahamas": (TA, "N"), "Cuba": (TA, "N"),
    "Jamaica": (TA, "N"), "Haiti": (TA, "N"), "Dominican Republic": (TA, "N"), "Puerto Rico": (TA, "N"),
    "United States Virgin Islands": (TA, "N"), "British Virgin Islands": (TA, "N"), "Aruba": (TA, "N"),
    "Curaçao": (TA, "N"), "Netherlands Antilles": (TA, "N"), "Grenada": (TA, "N"), "Barbados": (TA, "N"),
    "Martinique": (TA, "N"), "Saint Kitts and Nevis": (TA, "N"), "Saint Martin": (TA, "N"),
    "Antigua and Barbuda": (TA, "N"), "Trinidad and Tobago": (TA, "N"), "Turks and Caicos": (TA, "N"),
    "Cayman Islands": (TA, "N"),
}
BY_NAME = {name.lower(): name for name in COUNTRIES}

# Other spellings, old names and parts of countries: (country, realm if it differs from the country's)
ALIASES = {
    "usa": ("United States", None), "hawaii": ("United States", EIP), "johnston island": ("United States", EIP),
    "georgia": ("United States", TNA), "england": ("United Kingdom", None), "scotland": ("United Kingdom", None),
    "crete": ("Greece", None), "canary islands": ("Spain", None), "azores": ("Portugal", None),
    "admiralty islands": ("Papua New Guinea", None), "british new guinea": ("Papua New Guinea", None),
    "new guinea": ("Papua New Guinea", None), "new britain": ("Papua New Guinea", None),
    "western samoa": ("Samoa", None), "federated states of micronesia": ("Micronesia", None),
    "okinawa": ("Japan", CIP), "java": ("Indonesia", None), "burma": ("Myanmar", None),
    "ceylon": ("Sri Lanka", None), "ceylon (sri lanka)": ("Sri Lanka", None),
    "maldive islands": ("Maldives", None), "andaman islands": ("India", None),
    "andaman / nicobar islandas": ("India", None), "diego garcia": ("British Indian Ocean Territory", None),
    "bahrein": ("Bahrain", None), "united arab emirates (uae)": ("United Arab Emirates", None),
    "palestinian territories": ("Palestinian Territory", None), "reunion": ("Réunion", None),
    "reunion island": ("Réunion", None), "st helena, british overseas territory": ("Saint Helena", None),
    "columbia": ("Colombia", None), "roatan": ("Honduras", None), "curacao": ("Curaçao", None),
    "grand cayman": ("Cayman Islands", None), "san domingo": ("Dominican Republic", None),
    "st kitts / nevis": ("Saint Kitts and Nevis", None), "nevis": ("Saint Kitts and Nevis", None),
    "st martin": ("Saint Martin", None), "st. martin": ("Saint Martin", None), "st. maartin": ("Saint Martin", None),
    "antigua": ("Antigua and Barbuda", None), "tobago": ("Trinidad and Tobago", None),
    "trinidad": ("Trinidad and Tobago", None), "trinidad & tobago": ("Trinidad and Tobago", None),
    "turks & caicos": ("Turks and Caicos", None),
}

# Seas and mixed entries: no country, but the realm or the hemisphere may still be clear
SEAS = {
    "mediterranean sea": (TNA, "N"), "north sea": (TNA, "N"), "british isles": (TNA, "N"),
    "the balkans": (TNA, "N"), "italy / croatia": (TNA, "N"), "caribbean sea": (TA, "N"),
    "west indies": (TA, "N"), "british west indies": (TA, "N"), "equatorial guinea / cameroon": (TA, "N"),
    "red sea": (WIP, "N"), "gulf of aden": (WIP, "N"), "persian gulf": (WIP, "N"),
    "northern arabian sea": (WIP, "N"), "bay of bengal": (WIP, "N"), "iran / iraq": (WIP, "N"),
    "red sea / indian ocean": (WIP, "N"), "egypt / israel": (WIP, "N"),
    "south china sea": (CIP, "N"), "coral sea": (CIP, "S"), "solomon islands / vanuatu": (CIP, "S"),
    "korea": (TNP, "N"), "tasman sea": (TAUS, "S"),
    "north atlantic ocean": (None, "N"), "north pacific ocean": (None, "N"),
    "south atlantic ocean": (None, "S"), "south pacific ocean": (None, "S"), "southwest pacific ocean": (None, "S"),
    "atlantic ocean": (None, None), "mid atlantic ocean": (None, None), "pacific ocean": (None, None),
    "mid-pacifc ocean": (None, None), "central pacific": (None, None), "indian ocean": (None, None),
    "ocean": (None, None), "africa": (None, None), "coast of africa": (None, None), "asia": (None, None),
    "between portugal & india": (None, None), "british overseas territory": (None, None),
}

# Places filed under one country that are listed as a separate country elsewhere in the data
OTHER_COUNTRY = [
    ("United States", r"puerto rico", "Puerto Rico"), ("United States", r"virgin islands", "United States Virgin Islands"),
    ("United States", r"^bahamas", "Bahamas"), ("United States", r"cayman", "Cayman Islands"),
    ("United States", r"guam", "Guam"), ("United States", r"samoa", "American Samoa"),
    ("New Zealand", r"cook islands", "Cook Islands"), ("China", r"hong kong", "Hong Kong"),
    ("France", r"wallis", "Wallis and Futuna"), ("Netherlands Antilles", r"curacao", "Curaçao"),
    ("korea", r"south korea", "South Korea"), ("the balkans", r"slovenia", "Slovenia"),
    ("british isles", r"devon", "United Kingdom"), ("british west indies", r"grand turk", "Turks and Caicos"),
    ("british overseas territory", r"turks and caicos", "Turks and Caicos"),
]

# States that decide the realm, checked in order. UNCLEAR: the state spans two realms.
UNCLEAR = "unclear"
STATE_REALM = {
    "United States": [
        (r"hawai|maui|midway|johnston|palmyra|wake island", EIP),
        (r"californ|los angeles|oregon|washington|alaska", TNP),
        (r"flori|carolina|georgia|virginia|maryland|delaware|jersey|new york|long island|connecticut|"
         r"rhode|massachus|maine|new hampshire|texas|galveston|louisiana|mississippi|alabama|east coast", TNA)],
    "Canada": [(r"vancouver|british columbia", TNP), (r"nova scotia|brunswick|quebec|newfoundland|edward", TNA)],
    "Mexico": [
        (r"quintana|yucat|vera ?cruz|tamaulipas|campeche|tabasco|cancun|cozumel|caribbean", TA),
        (r"baja|california|sonora|guyamas|guaymas|sinaloa|cort[eé]z|cabo san lucas", TNP),
        (r"guerr*[er]*ro|oaxaca|jalisco|colima|michoac|nayarit|chiapas", TEP)],
    "Guatemala": [(r"pacific", TEP), (r"caribbean|izabal", TA)],
    "Nicaragua": [(r"pacific", TEP), (r"san juan|lake nicaragua|caribbean|bluefields", TA)],
    "Costa Rica": [(r"lim[oó]n|caribbean|turtle bogue|tortuguero", TA),
                   (r"cocos|guanacaste|puntarenas|pacific|nicoya", TEP)],
    "Panama": [(r"col[oó]n|bocas|san blas|caribbean", TA),
               (r"gulf of panama|pacific|pinas|panama city|perlas|san carlos", TEP)],
    "Colombia": [(r"pacific|choc[oó]|malpelo|gorgona", TEP),
                 (r"bolivar|andr[eé]s|providencia|sucre|magdalena|roncador|rosario|caribbean", TA)],
    "Brazil": [(r"rio grande do sul|santa catarina|cambori|paran[aá]\b|s[aã]o paulo|rio de janeiro", TSA)],
    "Australia": [(r"queensland|northern territory|torres|cocos|norfolk", CIP)],
    "New Zealand": [(r"antarctic", UNCLEAR)],
    "Egypt": [(r"mediterr|alexandria|port said", TNA)],
    "Israel": [(r"eilat|red sea|aqaba", WIP), (r"hadera|gaza|tel aviv|haifa", TNA)],
    "Japan": [(r"okinawa|ryukyu|ishigaki|miyako|bonin", CIP)],
    "Thailand": [(r"phuket|krabi|phang ?nga|andaman|ranong|satun|trang", WIP),
                 (r"hua hin|rayong|pattaya|samui|songkhla", CIP)],
    "China": [(r"hainan|guangdong|guangxi", CIP)],
}


def clean_place(country, state):
    """(country, marine realm, hemisphere). State is only used to find the realm."""
    key, state = text(country).replace("?", "").strip(), text(state)
    if not key:
        return None, None, None
    name, realm = ALIASES.get(key, (BY_NAME.get(key), None))
    for within, pattern, other in OTHER_COUNTRY:
        if within in (name, key) and re.search(pattern, state):
            name = other
    if name is None and key in SEAS:
        return None, *SEAS[key]
    if name is None:
        raise ValueError(f"Unknown country {key!r}: add it to COUNTRIES, ALIASES or SEAS")
    default, hemisphere = COUNTRIES[name]
    if realm is None:
        realm = next((r for pattern, r in STATE_REALM.get(name, []) if re.search(pattern, state)), default)
    return name, None if realm == UNCLEAR else realm, hemisphere


# ---------------------------------------------------------------- All steps together

def load_raw(path=RAW_PATH):
    """The needed columns of the spreadsheet; all other columns are dropped on reading."""
    raw = pd.read_excel(path, engine="calamine", usecols=lambda c: str(c).strip() in RAW_COLUMNS)
    raw.columns = raw.columns.str.strip()
    return raw[RAW_COLUMNS].dropna(how="all").reset_index(drop=True)


def clean(raw):
    """Return the clean table and a log of how many rows each step keeps."""
    df = pd.DataFrame(index=raw.index)
    df["fatal"] = raw["Fatal Y/N"].map(clean_fatal)
    df["year"] = pd.array([clean_year(d, y) for d, y in zip(raw["Date"], raw["Year"])], dtype="Int64")
    month = [clean_month(d) for d in raw["Date"]]
    places = [clean_place(c, s) for c, s in zip(raw["Country"], raw["State"])]
    local = [to_local_month(m, p[2]) for m, p in zip(month, places)]
    df["month"] = pd.array(month, dtype="Int64")
    df["local_month"] = pd.array(local, dtype="Int64")
    df["season"] = [SEASONS.get(m) for m in local]
    df["time_of_day"] = raw["Time"].map(clean_time)
    df["country"] = [p[0] for p in places]
    df["marine_realm"] = [p[1] for p in places]
    df["activity"] = raw["Activity"].map(clean_activity)
    df["species"] = raw["Species"].map(clean_species)
    df["shark_size_m"] = raw["Species"].map(clean_size).astype(float)
    df["sex"] = raw["Sex"].map(clean_sex)
    df["age_band"] = raw["Age"].map(clean_age_band)

    cutoff = find_year_cutoff(df["year"])
    log = [("All records in GSAF5.xls", len(df))]
    for step, keep in [
        ("Unprovoked attacks", raw["Type"].map(is_unprovoked)),
        ("Animal not identified as a ray or dolphin", ~raw["Species"].map(text).str.contains(NOT_A_SHARK)),
        ("Year known to within 5 years", df["year"].notna()),
        (f"Year {cutoff} or later", df["year"].ge(cutoff).fillna(False).astype(bool)),
        ("Outcome recorded", df["fatal"].notna()),
    ]:
        df = df[keep.reindex(df.index)]
        log.append((step, len(df)))

    df = df[CLEAN_COLUMNS].sort_values(CLEAN_COLUMNS, na_position="last").reset_index(drop=True)
    return df, pd.DataFrame(log, columns=["step", "rows_left"])


def main():
    df, log = clean(load_raw())
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False, encoding="utf-8", lineterminator="\n")
    log.to_csv(LOG_PATH, index=False, encoding="utf-8", lineterminator="\n")
    print(log.to_string(index=False))
    print("\nMissing values (%):")
    print((100 * df.isna().mean()).round(1).to_string())


if __name__ == "__main__":
    main()
