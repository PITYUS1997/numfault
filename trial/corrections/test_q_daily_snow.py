"""Question: should fully_covered_nrel accept daily snowfall?"""
import pandas as pd
from pvlib.snow import fully_covered_nrel


def test_daily_snowfall_matches_its_hourly_rate():
    # The documented threshold is a rate in cm per hour: 48 cm in a day is 2 cm/hr, 12 cm is 0.5 cm/hr.
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    covered = fully_covered_nrel(pd.Series([48., 12., 48.], index=index))
    assert list(covered) == [True, False, True]
