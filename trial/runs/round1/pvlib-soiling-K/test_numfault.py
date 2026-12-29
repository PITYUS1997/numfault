"""Additional tests for pvlib.soiling

Expected values are derived by hand from the model definitions; the HSU
values use the formula given in the ``hsu`` docstring.
"""

import datetime

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.special import erf

from pvlib.soiling import hsu, kimber

# equal deposition velocities, so the deposited mass depends on pm10 only
VELOC = {'2_5': 1e-4, '10': 1e-4}


def hsu_ratio(mass):
    # formula from the Notes section of the hsu docstring
    return 1 - 0.3437 * erf(0.17 * np.asarray(mass, dtype=float)**0.8473)


def hourly(values, tz=None):
    index = pd.date_range('2019-01-01', periods=len(values), freq='1h', tz=tz)
    return pd.Series(values, index=index, dtype=float)


def daily(values, tz='UTC'):
    index = pd.date_range('2019-01-01', periods=len(values), freq='1D', tz=tz)
    return pd.Series(values, index=index, dtype=float)


def run_hsu(rainfall, **kwargs):
    args = dict(cleaning_threshold=1., surface_tilt=0., pm2_5=1., pm10=2.,
                depo_veloc=VELOC)
    args.update(kwargs)
    return hsu(rainfall, **args)


def test_hsu_fine_and_coarse_fractions():
    rainfall = hourly([0, 0, 0])
    result = run_hsu(rainfall, pm2_5=1., pm10=3.,
                     depo_veloc={'2_5': 2e-4, '10': 5e-5})
    # fine: 1 * 2e-4, coarse: (3 - 1) * 5e-5, both over 3600 s
    step = (2e-4 + 1e-4) * 3600
    expected = pd.Series(hsu_ratio(step * np.arange(1, 4)),
                         index=rainfall.index)
    pd.testing.assert_series_equal(result, expected)


def test_hsu_negative_coarse_fraction_is_ignored():
    # pm10 below pm2_5 must not remove mass
    result = run_hsu(hourly([0, 0]), pm2_5=2., pm10=1.)
    assert_allclose(result, hsu_ratio([0.72, 1.44]))


@pytest.mark.parametrize('tilt, factor', [(0, 1.), (60, 0.5), (90, 0.)])
def test_hsu_tilt_scales_mass(tilt, factor):
    result = run_hsu(hourly([0, 0]), surface_tilt=tilt)
    assert_allclose(result, hsu_ratio(factor * np.array([0.72, 1.44])))


def test_hsu_time_varying_inputs():
    rainfall = hourly([0, 0, 0])
    pm10 = pd.Series([1., 2., 3.], index=rainfall.index)
    tilt = pd.Series([0., 60., 0.], index=rainfall.index)
    result = run_hsu(rainfall, pm2_5=pm10 / 2, pm10=pm10, surface_tilt=tilt)
    # hourly increments are 0.36, 0.72 * 0.5 and 1.08 g/m^2
    assert_allclose(result, hsu_ratio([0.36, 0.72, 1.80]))


@pytest.mark.parametrize('rain, cleaned', [(0.999, False), (1., True),
                                           (1.001, True)])
def test_hsu_cleaning_threshold_is_inclusive(rain, cleaned):
    result = run_hsu(hourly([0, rain, 0]))
    masses = [0.72, 0., 0.72] if cleaned else [0.72, 1.44, 2.16]
    assert_allclose(result, hsu_ratio(masses))


def test_hsu_rain_at_first_step():
    result = run_hsu(hourly([5, 0, 0]))
    assert_allclose(result, hsu_ratio([0., 0.72, 1.44]))


@pytest.mark.parametrize('period, masses', [
    ('1h', [0.72, 1.44, 2.16, 2.88]),
    # window is open on the left, so hours 0 and 2 are never summed
    ('2h', [0.72, 1.44, 2.16, 2.88]),
    ('3h', [0.72, 1.44, 0., 0.72]),
])
def test_hsu_rain_accumulation_window(period, masses):
    result = run_hsu(hourly([0.5, 0, 0.5, 0]),
                     rain_accum_period=pd.Timedelta(period))
    assert_allclose(result, hsu_ratio(masses))


def test_hsu_irregular_first_interval():
    index = pd.DatetimeIndex(['2019-01-01 00:00', '2019-01-01 02:00',
                              '2019-01-01 03:00'])
    result = run_hsu(pd.Series(0., index=index))
    # the first interval is assumed equal to the second one (2 h)
    assert_allclose(result, hsu_ratio([1.44, 2.88, 3.60]))


def test_hsu_saturates_at_documented_minimum():
    result = run_hsu(hourly([0, 0]), pm10=1e4)
    assert_allclose(result, 1 - 0.3437)


def test_kimber_daily_timestep():
    result = kimber(daily([0, 0, 0, 0]), soiling_loss_rate=0.01)
    assert_allclose(result, [0., 0.01, 0.02, 0.03])
    assert result.index.equals(daily([0, 0, 0, 0]).index)


@pytest.mark.parametrize('rain, expected', [
    # rain equal to the threshold does not clean
    (6., [0., 0.01, 0.02, 0.03]),
    (6.001, [0., 0., 0., 0.01]),
])
def test_kimber_cleaning_threshold_is_exclusive(rain, expected):
    result = kimber(daily([0, rain, 0, 0]), cleaning_threshold=6,
                    soiling_loss_rate=0.01, grace_period=2)
    assert_allclose(result, expected, atol=1e-12)


def test_kimber_grace_period_length():
    result = kimber(daily([0, 0, 10, 0, 0, 0, 0]), soiling_loss_rate=0.01,
                    grace_period=3)
    assert_allclose(result, [0., 0.01, 0., 0., 0., 0.01, 0.02], atol=1e-12)


@pytest.mark.parametrize('period, cleaned', [(24, False), (48, True)])
def test_kimber_rain_accum_period(period, cleaned):
    result = kimber(daily([0, 4, 4, 0]), soiling_loss_rate=0.01,
                    grace_period=1, rain_accum_period=period)
    expected = [0., 0.01, 0., 0.01] if cleaned else [0., 0.01, 0.02, 0.03]
    assert_allclose(result, expected, atol=1e-12)


def test_kimber_manual_wash_has_no_grace_period():
    washes = [datetime.date(2019, 1, 3), datetime.date(2019, 1, 5)]
    result = kimber(daily([0] * 6, tz='Etc/GMT+5'), soiling_loss_rate=0.01,
                    manual_wash_dates=washes)
    assert_allclose(result, [0., 0.01, 0., 0.01, 0., 0.01], atol=1e-12)


def test_kimber_initial_soiling_removed_by_rain():
    result = kimber(daily([0, 0, 10, 0]), soiling_loss_rate=0.01,
                    grace_period=1, initial_soiling=0.1)
    assert_allclose(result, [0.1, 0.11, 0., 0.01], atol=1e-12)


def test_kimber_max_soiling():
    result = kimber(daily([0] * 5), soiling_loss_rate=0.1, max_soiling=0.25)
    assert_allclose(result, [0., 0.1, 0.2, 0.25, 0.25])
