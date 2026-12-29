"""Additional tests for pvlib.clearsky.

Expected values are worked out in each test from the published equations or
from inputs chosen so that the answer is known.
"""
import h5py
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pvlib import clearsky


def _ineichen_by_hand(zenith, am, tl, altitude, i0):
    # Ineichen & Perez (2002) equations, written out independently
    cos_z = np.cos(np.radians(zenith))
    fh1 = np.exp(-altitude / 8000)
    fh2 = np.exp(-altitude / 1250)
    cg1 = 5.09e-5 * altitude + 0.868
    cg2 = 3.92e-5 * altitude + 0.0387
    ghi = cg1 * i0 * cos_z * np.exp(-cg2 * am * (fh1 + fh2 * (tl - 1)))
    bnci = i0 * (0.664 + 0.163 / fh1) * np.exp(-0.09 * am * (tl - 1))
    limit = ghi * (1 - (0.1 - 0.2 * np.exp(-tl)) / (0.1 + 0.882 / fh1)) / cos_z
    return ghi, bnci, limit


@pytest.mark.parametrize('zenith, am, tl, altitude, beam_limited', [
    (30., 1.15, 2., 1500., False),
    (20., 1.06, 1., 0., True),
])
def test_ineichen_both_dni_branches(zenith, am, tl, altitude, beam_limited):
    ghi, bnci, limit = _ineichen_by_hand(zenith, am, tl, altitude, 1400.)
    assert (limit < bnci) == beam_limited
    dni = min(bnci, limit)
    out = clearsky.ineichen(zenith, am, tl, altitude=altitude,
                            dni_extra=1400.)
    assert_allclose(out['ghi'], ghi)
    assert_allclose(out['dni'], dni)
    assert_allclose(out['dhi'], ghi - dni * np.cos(np.radians(zenith)))


def test_ineichen_perez_factor():
    am = np.array([1., 3., 6.])
    base = clearsky.ineichen(40., am, 3.)
    enhanced = clearsky.ineichen(40., am, 3., perez_enhancement=True)
    assert_allclose(enhanced['ghi'] / base['ghi'], np.exp(0.01 * am**1.8))


def test_ineichen_night_is_zero():
    out = clearsky.ineichen(np.array([95., 120.]), np.array([np.nan, np.nan]),
                            3.)
    for key in ('ghi', 'dni', 'dhi'):
        assert_allclose(out[key], 0.)


def test_haurwitz_formula_and_index():
    index = pd.date_range('2020-06-01 12:00', periods=3, freq='h')
    out = clearsky.haurwitz(pd.Series([0., 60., 90.], index=index))
    expected = [1098 * np.exp(-0.059), 1098 * 0.5 * np.exp(-0.118), 0.]
    assert out.index.equals(index)
    assert_allclose(out['ghi'].values, expected, atol=1e-10)


def test_simplified_solis_array_pw_clamped():
    out = clearsky.simplified_solis(45., precipitable_water=np.array(
        [0., 0.1, 0.2, 0.3]))
    for key in ('ghi', 'dni', 'dhi'):
        assert_allclose(out[key][:2], out[key][2])
        assert out[key][3] != out[key][2]


@pytest.mark.parametrize('aod, coefficients', [
    # (td0, td1, td2, td3, td4, tdp) from Ineichen (2008) at w = 2 cm
    (0.02, (3.1284, -8.676, 74.34, 73.18, -13628., -0.83 * 1.02**-17.2)),
    # aod700 = 0.05 belongs to the upper coefficient set
    (0.05, (2.9514, -5.5992, 15.232, -20.16, 11.18, -0.71 * 1.05**-15)),
])
def test_calc_taud_coefficient_sets(aod, coefficients):
    td0, td1, td2, td3, td4, tdp = coefficients
    expected = (td4 * aod**4 + td3 * aod**3 + td2 * aod**2 + td1 * aod + td0
                + tdp * np.log(80000. / 101325.))
    assert_allclose(clearsky._calc_taud(2., aod, 80000.), expected)


def test_calendar_month_middles():
    middles = clearsky._calendar_month_middles(2015)
    assert_allclose(middles[[0, 1, 2, 3, 12, 13]],
                    [-15.5, 15.5, 45., 74.5, 349.5, 380.5])
    leap = clearsky._calendar_month_middles(2016)
    assert_allclose(leap[[2, 3, 13]], [45.5, 75.5, 381.5])


def test_interpolate_turbidity_year_ends_and_leap():
    lts = np.arange(1., 13.) * 10
    times = pd.DatetimeIndex(['2015-01-01', '2015-12-31', '2015-03-01',
                              '2016-03-01'])
    out = clearsky._interpolate_turbidity(lts, times)
    expected = [
        120 - 110 * 16.5 / 31,         # Dec (day -15.5) to Jan (day 15.5)
        120 - 110 * 15.5 / 31,         # Dec (349.5) to Jan (380.5), day 365
        20 + 10 * (60 - 45) / 29.5,    # Feb (45) to Mar (74.5), day 60
        20 + 10 * (61 - 45.5) / 30,    # Feb (45.5) to Mar (75.5), day 61
    ]
    assert_allclose(out.values, expected)
    assert out.index.equals(times)


@pytest.mark.parametrize('interp, expected', [
    # local 31 Jan 20:00 at UTC-7 is 1 Feb UTC, day of year 32
    (False, 2.0),
    (True, (20 + 20 * (32 - 15.5) / 29.5) / 20),
])
def test_lookup_linke_turbidity_custom_file_utc(tmp_path, interp, expected):
    path = tmp_path / 'lt.h5'
    with h5py.File(path, 'w') as f:
        data = f.create_dataset('LinkeTurbidity', shape=(2160, 4320, 12),
                                dtype='uint8', chunks=(10, 10, 12))
        # cell containing latitude 0.04, longitude 0.04
        data[1079, 2160] = np.arange(1, 13) * 20
    times = pd.DatetimeIndex(['2015-01-31 20:00']).tz_localize('Etc/GMT+7')
    out = clearsky.lookup_linke_turbidity(
        times, 0.04, 0.04, filepath=str(path), interp_turbidity=interp)
    assert_allclose(out.values, [expected])


@pytest.mark.parametrize('interval, expected', [
    # Table 1 of Jordan & Hansen (2023), as tabulated in the module
    (1, (50, 75, 60, -45, 80, 0.005, 50)),
    (15, (90, 75, 75, -45, 80, 0.032, 75)),
    (30, (120, 75, 90, -45, 80, 0.07, 96)),
])
def test_clearsky_get_threshold_table(interval, expected):
    assert_allclose(clearsky._clearsky_get_threshold(interval), expected)


def test_clearsky_get_threshold_too_long():
    with pytest.raises(ValueError, match='from 1 to 30 minutes'):
        clearsky._clearsky_get_threshold(31)


def _profile(freq='1min', periods=60):
    times = pd.date_range('2020-06-01 10:00', periods=periods, freq=freq)
    return pd.Series(np.linspace(500., 600., periods), index=times)


@pytest.mark.parametrize('factor', [0.97, 1.03])
def test_detect_clearsky_recovers_scale(factor):
    clear = _profile()
    samples, components, alpha = clearsky.detect_clearsky(
        clear * factor, clear.values, return_components=True)
    assert samples.all()
    assert_allclose(alpha, factor)
    # reported differences are relative to the rescaled clear sky
    assert_allclose(components['mean_diff'].dropna(), 0., atol=1e-9)
    assert_allclose(components['max_diff'].dropna(), 0., atol=1e-9)
    assert_allclose(components['slope_max'].dropna(), 0., atol=1e-9)


@pytest.mark.parametrize('kwargs', [
    {'mean_diff': 0}, {'max_diff': 0}, {'slope_dev': 0}, {'var_diff': 0},
    {'lower_line_length': 0}, {'upper_line_length': 0},
])
def test_detect_clearsky_thresholds_are_strict(kwargs):
    # constant and identical series: every statistic is exactly zero
    clear = _profile() * 0 + 500.
    assert clearsky.detect_clearsky(clear, clear).all()
    assert not clearsky.detect_clearsky(clear, clear, **kwargs).any()


def test_detect_clearsky_zero_clearsky_never_clear():
    zero = _profile() * 0
    samples, components, alpha = clearsky.detect_clearsky(
        zero, zero, return_components=True)
    assert not samples.any()
    assert not components['mean_nan_flag'].any()
    assert alpha == 1


def test_detect_clearsky_infer_limits_overrides_arguments():
    clear = _profile('5min')
    samples = clearsky.detect_clearsky(
        clear, clear, infer_limits=True, window_length=1, mean_diff=0,
        max_diff=0, slope_dev=0, var_diff=0)
    assert samples.all()
