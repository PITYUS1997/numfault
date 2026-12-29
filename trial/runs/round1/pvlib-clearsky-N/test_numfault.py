"""Checks of limits and boundaries in pvlib.clearsky.

Expected values come from physical limits, the docstrings, or formulas from
the cited publications, worked out here.
"""
import warnings

import h5py
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pvlib import clearsky


@pytest.mark.parametrize('perez', [False, True])
def test_ineichen_sun_below_horizon_is_zero(perez):
    # physical limit: no irradiance with the sun below the horizon, even if
    # a finite airmass is supplied
    zenith = np.array([90.01, 92.09, 124., 180., 248.08])
    out = clearsky.ineichen(zenith, np.full(5, 7.), 3.,
                            perez_enhancement=perez)
    for key in ['ghi', 'dni', 'dhi']:
        assert_allclose(out[key], 0., atol=1e-9)


def test_ineichen_just_above_horizon_and_nan_airmass():
    out = clearsky.ineichen(89., 26., 3.)
    assert out['ghi'] > 0
    assert out['dni'] > 0
    assert out['dhi'] >= 0
    # nighttime airmass is NaN and must give zeros (documented in the code)
    night = clearsky.ineichen(np.array([100.]), np.array([np.nan]), 3.)
    for key in ['ghi', 'dni', 'dhi']:
        assert_array_equal(night[key], 0.)


@pytest.mark.parametrize('zenith, am', [(30., 1.154), (85., 10.3)])
def test_ineichen_dni_is_lesser_of_two_estimates(zenith, am):
    # Ineichen and Perez (2002): DNI = min(b exp(-0.09 AM (TL-1)) I0,
    # GHI (1 - (0.1 - 0.2 exp(-TL)) / (0.1 + 0.882/fh1)) / cos(z))
    tl, alt, i0 = 7., 1000., 1364.
    fh1, fh2 = np.exp(-alt / 8000), np.exp(-alt / 1250)
    cos_z = np.cos(np.radians(zenith))
    ghi = ((5.09e-5 * alt + 0.868) * i0 * cos_z *
           np.exp(-(3.92e-5 * alt + 0.0387) * am * (fh1 + fh2 * (tl - 1))))
    beam = (0.664 + 0.163 / fh1) * i0 * np.exp(-0.09 * am * (tl - 1))
    corr = ghi * (1 - (0.1 - 0.2 * np.exp(-tl)) / (0.1 + 0.882 / fh1)) / cos_z
    out = clearsky.ineichen(zenith, am, tl, altitude=alt, dni_extra=i0)
    assert_allclose(out['ghi'], ghi)
    assert_allclose(out['dni'], min(beam, corr))
    assert_allclose(out['dhi'], ghi - min(beam, corr) * cos_z)


def test_haurwitz_horizon():
    index = pd.date_range('2020-01-01', periods=5, freq='1h')
    zenith = pd.Series([89., 90., 91., 180., np.nan], index=index)
    out = clearsky.haurwitz(zenith)['ghi']
    # Haurwitz (1945): 1098 cos(z) exp(-0.059 / cos(z)), zero at night
    cos_z = np.cos(np.radians(89.))
    assert_allclose(out.iloc[0], 1098 * cos_z * np.exp(-0.059 / cos_z))
    assert_allclose(out.iloc[1:4], 0., atol=1e-9)
    assert np.isnan(out.iloc[4])


def test_simplified_solis_precipitable_water_floor():
    # docstring: values less than 0.2 cm are assumed equal to 0.2 cm
    floor = clearsky.simplified_solis(40., precipitable_water=0.2)
    above = clearsky.simplified_solis(40., precipitable_water=0.21)
    for w in [0., 0.1, 0.199]:
        out = clearsky.simplified_solis(40., precipitable_water=w)
        for key in ['ghi', 'dni', 'dhi']:
            assert_allclose(out[key], floor[key])
    assert above['dni'] < floor['dni']


def test_simplified_solis_horizon():
    # physical limit: nothing from a sun at or below the horizon
    out = clearsky.simplified_solis(np.array([-60., -1., 0.]))
    for key in ['ghi', 'dni', 'dhi']:
        assert_allclose(out[key], 0., atol=1e-9)
    low = clearsky.simplified_solis(1.)
    assert low['ghi'] > 0 and low['dni'] > 0 and low['dhi'] > 0


def test_simplified_solis_array_matches_scalar_around_aod_split():
    # an element-wise model gives the same values for arrays and scalars,
    # including both sides of the aod700 = 0.05 coefficient split
    aod = np.array([0.01, 0.0499, 0.05, 0.3])
    out = clearsky.simplified_solis(30., aod700=aod, precipitable_water=2.)
    for i, a in enumerate(aod):
        one = clearsky.simplified_solis(30., aod700=a, precipitable_water=2.)
        for key in ['ghi', 'dni', 'dhi']:
            assert_allclose(out[key][i], one[key])


def test_bird_horizon():
    # physical limit: no horizontal irradiance at or below the horizon, even
    # if a finite airmass is supplied
    zenith = np.array([90., 95., 120.])
    out = clearsky.bird(zenith, np.full(3, 30.), 0.15, 0.1, 1.5)
    for key in ['direct_horizontal', 'ghi', 'dhi']:
        assert_allclose(out[key], 0., atol=1e-9)
    low = clearsky.bird(89., 27., 0.15, 0.1, 1.5)
    assert_allclose(low['direct_horizontal'],
                    low['dni'] * np.cos(np.radians(89.)))
    assert low['ghi'] > 0


@pytest.fixture(scope='module')
def turbidity_file(tmp_path_factory):
    # LT file layout: 2160 x 4320 x 12, values are 20 * turbidity.
    # Month m has turbidity m at the north-west and south-east corners.
    path = str(tmp_path_factory.mktemp('lt') / 'lt.h5')
    with h5py.File(path, 'w') as f:
        data = f.create_dataset('LinkeTurbidity', (2160, 4320, 12),
                                dtype='uint8', chunks=(10, 10, 12))
        data[0, 0] = 20 * np.arange(1, 13)
        data[2159, 4319] = 20 * np.arange(1, 13)
    return path


@pytest.mark.parametrize('latitude, longitude', [(90, -180), (-90, 180)])
def test_linke_turbidity_grid_edges_and_year_wrap(turbidity_file, latitude,
                                                  longitude):
    # monthly values sit at mid-month; Jan 1 lies between Dec and Jan,
    # Dec 31 between Dec and Jan
    times = pd.DatetimeIndex(['2015-01-01', '2015-12-31'])
    out = clearsky.lookup_linke_turbidity(times, latitude, longitude,
                                          filepath=turbidity_file)
    jan1 = 12 + (1 - 12) * (1 + 15.5) / 31
    dec31 = 12 + (1 - 12) * (365 - 349.5) / 31
    assert_allclose(out, [jan1, dec31])


def test_linke_turbidity_leap_year(turbidity_file):
    # March 1: February and March mid-points move in leap years
    times = pd.DatetimeIndex(['2015-03-01', '2016-03-01'])
    out = clearsky.lookup_linke_turbidity(times, 90, -180,
                                          filepath=turbidity_file)
    assert_allclose(out, [2 + (60 - 45) / 29.5, 2 + (61 - 45.5) / 30])


@pytest.mark.parametrize('interp, expected', [
    (True, 12 + (1 - 12) * (1 + 15.5) / 31), (False, 1.)])
def test_linke_turbidity_uses_utc(turbidity_file, interp, expected):
    # docstring: day of year is determined by UTC
    times = pd.DatetimeIndex(['2014-12-31 20:00'], tz='Etc/GMT+7')
    out = clearsky.lookup_linke_turbidity(times, 90, -180,
                                          filepath=turbidity_file,
                                          interp_turbidity=interp)
    assert_allclose(out, [expected])


def _ramp(freq, periods=60):
    index = pd.date_range('2020-06-01 10:00', periods=periods, freq=freq)
    return pd.Series(np.linspace(500., 600., periods), index=index)


@pytest.mark.parametrize('freq', ['1min', '30min'])
def test_detect_clearsky_infer_limits_accepts_range_ends(freq):
    # infer_limits is valid for time steps from 1 to 30 minutes
    data = _ramp(freq)
    out = clearsky.detect_clearsky(data, data, infer_limits=True)
    assert out.all()


@pytest.mark.parametrize('freq', ['30s', '31min'])
def test_detect_clearsky_infer_limits_rejects_outside(freq):
    data = _ramp(freq)
    with pytest.raises(ValueError, match='from 1 to 30 minutes'):
        clearsky.detect_clearsky(data, data, infer_limits=True)


def test_detect_clearsky_minimum_window_and_length():
    # docstring: each window needs at least three points, and the data must
    # fill a window
    data = _ramp('1min', 4)
    assert clearsky.detect_clearsky(data, data, window_length=3).all()
    with pytest.raises(ValueError, match='at least 3 data'):
        clearsky.detect_clearsky(data, data, window_length=2)
    with pytest.raises(ValueError, match='must'):
        clearsky.detect_clearsky(data, data,
                                 window_length=5)


def test_detect_clearsky_zero_clearsky_is_never_clear():
    # night: nothing to scale, so no clear samples and alpha stays 1
    zero = _ramp('1min') * 0
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        out, _, alpha = clearsky.detect_clearsky(
            zero, zero, return_components=True)
    assert not out.any()
    assert alpha == 1


def test_detect_clearsky_scaling_and_arrays():
    # measured = 1.05 * clearsky must be recovered by the scaling factor
    clear = _ramp('1min')
    out, _, alpha = clearsky.detect_clearsky(
        1.05 * clear.values, clear.values, times=clear.index,
        return_components=True)
    assert isinstance(out, np.ndarray)
    assert out.all()
    assert_allclose(alpha, 1.05)
    with pytest.raises(ValueError, match='times is required'):
        clearsky.detect_clearsky(clear.values, clear.values)
