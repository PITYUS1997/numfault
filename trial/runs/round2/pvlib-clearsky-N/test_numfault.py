"""Extra checks for pvlib.clearsky: limits, boundaries and published formulas."""
import calendar

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pvlib import clearsky


def _times(n, freq='1min', start='2020-06-01 12:00'):
    return pd.date_range(start, periods=n, freq=freq, tz='Etc/GMT+7')


def test_ineichen_sun_below_horizon_is_zero():
    # physical limit: no irradiance below the horizon, never negative or NaN
    zenith = np.array([90., 95., 120., 180.])
    for enhance in (False, True):
        out = clearsky.ineichen(zenith, np.full(4, 5.), 3,
                                perez_enhancement=enhance)
        for key in ('ghi', 'dhi'):
            assert_allclose(out[key], 0, atol=1e-9)
        # at 90 deg the direct normal beam may still be seen
        assert_allclose(out['dni'][1:], 0, atol=1e-9)
    # just above the horizon there is still some light
    out = clearsky.ineichen(89., 26., 3)
    assert out['ghi'] > 0


def test_ineichen_nan_handling():
    # documented: NaN airmass (night) maps to 0, other NaNs propagate
    out = clearsky.ineichen(95., np.nan, 3)
    for key in ('ghi', 'dni', 'dhi'):
        assert out[key] == 0
    for out in (clearsky.ineichen(np.nan, 2., 3),
                clearsky.ineichen(30., 2., np.nan)):
        for key in ('ghi', 'dni', 'dhi'):
            assert np.isnan(out[key])


@pytest.mark.parametrize('zenith, am, tl, alt, enhance', [
    (30., 1.15, 3., 0., False),
    (30., 1.15, 3., 2500., True),
    (87., 15., 6., 500., False),
    (20., 1.06, 1., 4000., False),
])
def test_ineichen_published_formula(zenith, am, tl, alt, enhance):
    # Ineichen and Perez (2002) eqs.; Perez et al. (2002) enhancement term
    i0 = 1400.
    cz = np.cos(np.radians(zenith))
    fh1, fh2 = np.exp(-alt / 8000), np.exp(-alt / 1250)
    cg1 = 5.09e-5 * alt + 0.868
    cg2 = 3.92e-5 * alt + 0.0387
    ghi = cg1 * i0 * cz * np.exp(-cg2 * am * (fh1 + fh2 * (tl - 1)))
    if enhance:
        ghi *= np.exp(0.01 * am**1.8)
    b = 0.664 + 0.163 / fh1
    bnci = i0 * b * np.exp(-0.09 * am * (tl - 1))
    bnci2 = ghi * (1 - (0.1 - 0.2*np.exp(-tl)) / (0.1 + 0.882/fh1)) / cz
    dni = min(bnci, bnci2)
    out = clearsky.ineichen(zenith, am, tl, altitude=alt, dni_extra=i0,
                            perez_enhancement=enhance)
    assert_allclose([out['ghi'], out['dni'], out['dhi']],
                    [ghi, dni, ghi - dni * cz], rtol=1e-9)


def test_haurwitz_horizon():
    # Haurwitz (1945): 1098 cos(z) exp(-0.059 / cos(z)), zero from horizon
    z = pd.Series([89., 90., 91., 180.])
    c = np.cos(np.radians(89.))
    out = clearsky.haurwitz(z)['ghi'].values
    assert_allclose(out, [1098 * c * np.exp(-0.059 / c), 0, 0, 0])


@pytest.mark.parametrize('aod, w, p', [
    (0.02, 2., 80000.), (0.05, 2., 80000.), (0.3, 0.2, 70000.),
    (0.3, 4., 101325.),
])
def test_simplified_solis_published_formula(aod, w, p):
    # Ineichen (2008), simplified Solis equations
    i0, el = 1400., 35.
    lw, lp = np.log(w), np.log(p / 101325.)
    i0p = i0 * (0.12*w**0.56 * aod**2 + 0.97*w**0.032 * aod
                + 1.08*w**0.0051 + 0.071*lp)
    taub = ((1.82 + 0.056*lw + 0.0071*lw**2) * aod
            + 0.33 + 0.045*lw + 0.0096*lw**2 + (0.0089*w + 0.13)*lp)
    b = ((0.00925*aod**2 + 0.0148*aod - 0.0172) * lw
         - 0.7565*aod**2 + 0.5057*aod + 0.4557)
    taug = ((1.24 + 0.047*lw + 0.0061*lw**2) * aod
            + 0.27 + 0.043*lw + 0.0090*lw**2 + (0.0079*w + 0.1)*lp)
    g = -0.0147*lw - 0.3079*aod**2 + 0.2846*aod + 0.3798
    if aod < 0.05:
        t4, t3 = 86*w - 13800, -3.11*w + 79.4
        t2, t1 = -0.23*w + 74.8, 0.092*w - 8.86
        t0, tp = 0.0042*w + 3.12, -0.83*(1 + aod)**-17.2
    else:
        t4, t3 = -0.21*w + 11.6, 0.27*w - 20.7
        t2, t1 = -0.134*w + 15.5, 0.0554*w - 5.71
        t0, tp = 0.0057*w + 2.94, -0.71*(1 + aod)**-15.0
    taud = t4*aod**4 + t3*aod**3 + t2*aod**2 + t1*aod + t0 + tp*lp
    d = -0.337*aod**2 + 0.63*aod + 0.116 + lp / (18 + 152*aod)
    s = np.sin(np.radians(el))
    out = clearsky.simplified_solis(el, aod, w, p, i0)
    assert_allclose(
        [out['dni'], out['ghi'], out['dhi']],
        [i0p*np.exp(-taub/s**b), i0p*np.exp(-taug/s**g)*s,
         i0p*np.exp(-taud/s**d)], rtol=1e-9)


def test_simplified_solis_limits():
    # documented: pw below 0.2 cm is treated as 0.2; no light below horizon
    low = clearsky.simplified_solis(40., precipitable_water=0.)
    floor = clearsky.simplified_solis(40., precipitable_water=0.2)
    above = clearsky.simplified_solis(40., precipitable_water=0.3)
    for key in ('ghi', 'dni', 'dhi'):
        assert_allclose(low[key], floor[key])
        assert not np.isclose(above[key], floor[key], rtol=1e-6)
    out = clearsky.simplified_solis(np.array([-90., -1., 0.]))
    for key in ('ghi', 'dni', 'dhi'):
        assert_allclose(out[key], 0, atol=1e-9)


def test_bird_sun_at_and_below_horizon():
    # physical limit: no horizontal direct or global light below horizon
    out = clearsky.bird(np.array([90., 100.]), np.array([37., 37.]),
                        0.15, 0.1, 1.5)
    for key in ('direct_horizontal', 'ghi', 'dhi'):
        assert_allclose(out[key], 0, atol=1e-9)
    out = clearsky.bird(89., 26., 0.15, 0.1, 1.5)
    assert out['direct_horizontal'] > 0


def test_linke_turbidity_interpolation_year_ends():
    # documented: monthly values sit at mid-month and are interpolated on
    # day of year, wrapping December to January
    lat, lon = 32.125, -110.875
    monthly = clearsky.lookup_linke_turbidity(
        pd.DatetimeIndex(['2015-%02d-15' % m for m in range(1, 13)]),
        lat, lon, interp_turbidity=False).values
    for year in (2015, 2016):
        ndays = 366 if calendar.isleap(year) else 365
        feb = 29 if calendar.isleap(year) else 28
        times = pd.DatetimeIndex(['%d-01-01' % year, '%d-03-01' % year,
                                  '%d-12-31' % year])
        out = clearsky.lookup_linke_turbidity(times, lat, lon).values
        dec, jan = monthly[11], monthly[0]
        # Dec middle is day -15.5, Jan middle is day 15.5
        first = dec + (jan - dec) * (1 + 15.5) / 31
        mid_feb, mid_mar = 31 + feb / 2, 31 + feb + 15.5
        doy = 31 + feb + 1
        march = (monthly[1] + (monthly[2] - monthly[1])
                 * (doy - mid_feb) / (mid_mar - mid_feb))
        last = dec + (jan - dec) * (ndays - (ndays - 15.5)) / 31
        assert_allclose(out, [first, march, last])


@pytest.mark.parametrize('interval, expected', [
    # Table 1 of Jordan and Hansen (2023), including both end points
    (1, (50, 75, 60, -45, 80, 0.005, 50)),
    (5, (60, 75, 65, -45, 80, 0.01, 60)),
    (15, (90, 75, 75, -45, 80, 0.032, 75)),
    (30, (120, 75, 90, -45, 80, 0.07, 96)),
])
def test_threshold_table(interval, expected):
    assert_allclose(clearsky._clearsky_get_threshold(interval), expected)


def test_threshold_outside_range():
    for interval in (0.99, 30.5, 31, 60):
        with pytest.raises(ValueError, match='1 to 30 minutes'):
            clearsky._clearsky_get_threshold(interval)


def test_detect_clearsky_smallest_window_and_data():
    # documented: at least three points per window, data must fill a window
    ghi = pd.Series([500., 501., 502.], index=_times(3))
    out = clearsky.detect_clearsky(ghi, ghi, window_length=3)
    assert out.all()
    with pytest.raises(ValueError, match='Samples per window'):
        clearsky.detect_clearsky(ghi, ghi, window_length=2)
    with pytest.raises(ValueError, match='times has only'):
        clearsky.detect_clearsky(ghi, ghi, window_length=4)


def test_detect_clearsky_night_is_not_clear():
    # zero clear-sky irradiance is never a clear period; scaling stays 1
    ghi = pd.Series(np.zeros(20), index=_times(20))
    out, comp, alpha = clearsky.detect_clearsky(ghi, ghi,
                                                return_components=True)
    assert not out.any()
    assert alpha == 1


@pytest.mark.parametrize('name, diff', [
    ('mean_diff_flag', 'mean_diff'), ('max_diff_flag', 'max_diff'),
    ('slope_max_flag', 'slope_max'),
])
def test_detect_clearsky_thresholds_are_strict(name, diff):
    # Reno and Hansen (2016): criteria are differences below a threshold.
    # A constant offset of 10 gives mean and max differences of exactly 10;
    # an alternating offset gives a slope difference of exactly 10.
    clear = pd.Series(np.full(12, 500.), index=_times(12))
    if diff == 'slope_max':
        meas = clear + np.tile([0., 10.], 6)
        kw = 'slope_dev'
    else:
        meas = clear + 10
        kw = diff
    for limit, expected in ((10., False), (10.5, True)):
        _, comp, _ = clearsky.detect_clearsky(
            meas, clear, max_iterations=1 if diff == 'slope_max' else 20,
            return_components=True, **{kw: limit, 'window_length': 5})
        # the first pass is judged before any rescaling of clearsky
        flags = comp[name].iloc[2:-2]
        assert flags.all() if expected else not flags.any()


def test_detect_clearsky_line_length_and_nstd_limits():
    # identical series: line length difference is 0, slope std is 0
    ghi = pd.Series(np.full(12, 500.), index=_times(12))

    def flags(**kwargs):
        return clearsky.detect_clearsky(
            ghi, ghi, window_length=5, return_components=True, **kwargs)[1]

    assert not flags(lower_line_length=0)['line_length_flag'].any()
    assert not flags(upper_line_length=0)['line_length_flag'].any()
    assert not flags(var_diff=0)['slope_nstd_flag'].any()
    good = flags()
    assert good['line_length_flag'].iloc[2:-2].all()
    assert good['slope_nstd_flag'].iloc[2:-2].all()
