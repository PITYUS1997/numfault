"""A tiny example package with a few easy-to-miss details."""
import numpy as np


def horizontal(direct, diffuse, zenith):
    """Sunlight on flat ground in W/m2. zenith is in degrees. Never negative; missing input stays missing."""
    return np.maximum(direct * np.cos(np.radians(zenith)), 0) + diffuse


def daily_peak(values):
    """Highest value of the day; missing measurements are skipped."""
    return np.nanmax(values)


def efficiency(power, light):
    """Power divided by light. Missing (NaN) when there is no light."""
    return np.where(light > 0, power / np.where(light > 0, light, 1.0), np.nan)
