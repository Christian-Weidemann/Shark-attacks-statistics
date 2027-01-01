"""The table that all experiments use: the clean data, encoded, plus groups for cross-validation."""

import pandas as pd

from src.data_handling import DATA_PATH, encode_features

GROUP_COLUMNS = ["year", "month", "country", "marine_realm"]


def load_analysis_data() -> pd.DataFrame:
    """One row per attack, with ``y`` (1 = fatal), the model columns and ``event_group``.

    Victims of one incident should not be split over training and test data. The clean data has
    no date or location, so incidents cannot be identified. All attacks in the same country and
    month are kept together instead. That is stricter, because an incident lies within one group.
    """
    df = encode_features(pd.read_csv(DATA_PATH))
    df["event_group"] = df.groupby(GROUP_COLUMNS, dropna=False).ngroup()
    return df
