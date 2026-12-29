"""Physics and documentation based checks for pvlib.soiling.

Expected values come from the HSU formula in the ``hsu`` docstring
(SR = 1 - 0.3437 * erf(0.17 * w^0.8473), w = accumulated mass [g/m^2],
Coello & Boyle 2019) and from the documented rules of the Kimber model.
"""
import datetime

import numpy as np
import pandas as pd
import pytest
from scipy.special import erf

from pvlib.soiling import hsu, kimber

V25, V10 = 0.0009, 0.004  # documented default deposition velocities [m/s]


def _series(values, freq='1h'):
    index = pd.date_range('2019-06-01', periods=len(values), freq=freq,
                          tz='Etc/GMT+7')
    return pd.Series(values, index=index, dtype=float)


def _sr(mass):
    # formula from the hsu docstring
    return 1 - 0.3437 * erf(0.17 * np.asarray(mass)**0.8473)


@pytest.mark.parametrize('pm2_5, pm10', [
    (1e-4, 0.0),     # coarse fraction would be negative
    (1e-4, 5e-5),    # below the limit
    (1e-4, 1e-4),    # on the limit
    (1e-4, 1.1e-4),  # just inside
])
def test_hsu_coarse_fraction_not_negative(pm2_5, pm10):
    # physical limit: the mass of particles between 2.5 and 10 um is >= 0
    result = hsu(_series([0] * 6), 1.0, 0.0, pm2_5, pm10)
    rate = (pm2_5 * V25 + max(pm10 - pm2_5, 0) * V10) * 3600
    np.testing.assert_allclose(result, _sr(rate * np.arange(1, 7)))


@pytest.mark.parametrize('tilt', [35.0, 60.0, 90.0])
def test_hsu_tilt_in_degrees(tilt):
    # Coello & Boyle: deposited mass scales with cos(tilt), tilt in degrees
    result = hsu(_series([0] * 8), 1.0, tilt, 1e-4, 3e-4)
    rate = (1e-4 * V25 + 2e-4 * V10) * 3600 * np.cos(np.deg2rad(tilt))
    np.testing.assert_allclose(result, _sr(rate * np.arange(1, 9)))


def test_hsu_minimum_soiling_ratio():
    # hsu docstring Notes: the minimum is 1 - 0.3437
    result = hsu(_series([0] * 5, freq='1D'), 1.0, 0.0, 1.0, 2.0)
    np.testing.assert_allclose(result, 1 - 0.3437)


@pytest.mark.parametrize('rain, cleaned', [(0.4, False), (0.5, True),
                                           (0.6, True)])
def test_hsu_cleaning_threshold(rain, cleaned):
    # docstring: cleaning_threshold is the rain needed to clean the modules
    result = hsu(_series([0, 0, rain, 0]), 0.5, 0.0, 1e-4, 2e-4)
    rate = (1e-4 * V25 + 1e-4 * V10) * 3600
    mass = [1, 2, 0, 1] if cleaned else [1, 2, 3, 4]
    np.testing.assert_allclose(result, _sr(rate * np.array(mass)))


@pytest.mark.parametrize('max_soiling', [0.025, 0.03, 0.035])
def test_kimber_max_soiling(max_soiling):
    # docstring: soiling builds up daily until max_soiling
    result = kimber(_series([0] * 8, freq='1D'), soiling_loss_rate=0.01,
                    max_soiling=max_soiling)
    np.testing.assert_allclose(
        result, np.minimum(0.01 * np.arange(8), max_soiling))


def test_kimber_hourly_rate_is_per_day():
    # docstring: soiling_loss_rate is the loss of one day of soiling
    result = kimber(_series([0] * 49), soiling_loss_rate=0.012)
    assert result.iloc[24] == pytest.approx(0.012)
    assert result.iloc[48] == pytest.approx(0.024)


@pytest.mark.parametrize('rain, cleaned', [(5.0, False), (6.0, False),
                                           (7.0, True)])
def test_kimber_cleaning_threshold_and_grace(rain, cleaned):
    # docstring: cleans if daily rain is greater than the threshold, then no
    # soiling builds up during the grace period
    rainfall = _series([0, 0, rain, 0, 0, 0, 0, 0], freq='1D')
    result = kimber(rainfall, cleaning_threshold=6, soiling_loss_rate=0.01,
                    grace_period=3)
    if cleaned:
        np.testing.assert_allclose(result.iloc[:5], [0, 0.01, 0, 0, 0],
                                   atol=1e-12)
        np.testing.assert_allclose(np.diff(result.iloc[5:]), 0.01)
    else:
        np.testing.assert_allclose(result, 0.01 * np.arange(8))


def test_kimber_rain_accumulates_over_a_day():
    # docstring: rain is accumulated over one day before comparison
    values = [0] * 48
    values[10] = values[20] = 4.0
    result = kimber(_series(values), soiling_loss_rate=0.024)
    np.testing.assert_allclose(result.iloc[20:], 0, atol=1e-12)
    assert result.iloc[19] == pytest.approx(0.019)


def test_kimber_manual_wash_no_grace():
    # docstring: manual wash resets soiling, which then builds up immediately
    result = kimber(_series([0] * 7, freq='1D'), soiling_loss_rate=0.01,
                    initial_soiling=0.05,
                    manual_wash_dates=[datetime.date(2019, 6, 4)])
    np.testing.assert_allclose(
        result, [0.05, 0.06, 0.07, 0, 0.01, 0.02, 0.03], atol=1e-12)
