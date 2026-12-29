import h5py
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pvlib import atmosphere, clearsky


def _ineichen_ref(zenith, am, tl, alt, i0, perez=False):
    cz = max(np.cos(np.radians(zenith)), 0)
    fh1, fh2 = np.exp(-alt / 8000), np.exp(-alt / 1250)
    cg1, cg2 = 5.09e-5 * alt + 0.868, 3.92e-5 * alt + 0.0387
    ghi = np.exp(-cg2 * am * (fh1 + fh2 * (tl - 1)))
    if perez:
        ghi *= np.exp(0.01 * am**1.8)
    ghi *= cg1 * i0 * cz
    b = 0.664 + 0.163 / fh1
    beam = i0 * max(b * np.exp(-0.09 * am * (tl - 1)), 0)
    corr = (1 - (0.1 - 0.2 * np.exp(-tl)) / (0.1 + 0.882 / fh1)) / cz
    dni = min(beam, ghi * min(max(corr, 0), 1e20))
    return {'ghi': ghi, 'dni': dni, 'dhi': ghi - dni * cz}


@pytest.mark.parametrize('zenith, am, tl, alt, perez', [
    (0, 1, 1, 0, False),
    (30, 1.15, 2, 500, False),
    (60, 2, 7, 3000, False),
    (85, 10, 4, 1500, True),
    (45, 1.4, 1.2, 5000, True),
])
def test_ineichen_matches_equations(zenith, am, tl, alt, perez):
    out = clearsky.ineichen(zenith, am, tl, altitude=alt, dni_extra=1400,
                            perez_enhancement=perez)
    expected = _ineichen_ref(zenith, am, tl, alt, 1400, perez)
    for key in expected:
        assert_allclose(out[key], expected[key])


@pytest.mark.parametrize('interp', [True, False])
def test_lookup_linke_turbidity_custom_file(tmp_path, interp):
    path = tmp_path / 'lt.h5'
    months = np.arange(1, 13) * 20
    with h5py.File(path, 'w') as f:
        ds = f.create_dataset('LinkeTurbidity', (2160, 4320, 12),
                              dtype='uint8', chunks=(10, 10, 12))
        # latitude 45.04, longitude 10.04
        ds[539, 2280] = months
    times = pd.DatetimeIndex(['2015-03-16 12:00'])
    out = clearsky.lookup_linke_turbidity(times, 45.04, 10.04, filepath=path,
                                          interp_turbidity=interp)
    # 16 March is day 75, the middle of March is day 74.5
    expected = 3 + 0.5 / 30.5 if interp else 3.
    assert_allclose(out.values, [expected])


@pytest.mark.parametrize('date, doy, mids', [
    ('2015-01-01', 1, (-15.5, 15.5)),
    ('2015-12-31', 365, (349.5, 380.5)),
    ('2016-12-31', 366, (350.5, 381.5)),
    ('2016-03-01', 61, (45.5, 75.5)),
    ('2015-03-01', 60, (45.0, 74.5)),
])
def test_interpolate_turbidity_year_edges_and_leap(date, doy, mids):
    lts = np.arange(1., 13.) ** 2
    ends = {1: (lts[11], lts[0]), 61: (lts[1], lts[2]),
            60: (lts[1], lts[2]), 365: (lts[11], lts[0]),
            366: (lts[11], lts[0])}[doy]
    out = clearsky._interpolate_turbidity(lts, pd.DatetimeIndex([date]))
    assert_allclose(out.iloc[0], np.interp(doy, mids, ends))


def test_lookup_uses_utc_date():
    local = pd.DatetimeIndex(['2015-01-31 20:00'], tz='Etc/GMT+7')
    utc = pd.DatetimeIndex(['2015-02-01 03:00'], tz='UTC')
    for interp in (True, False):
        a = clearsky.lookup_linke_turbidity(local, 32.125, -110.875,
                                            interp_turbidity=interp)
        b = clearsky.lookup_linke_turbidity(utc, 32.125, -110.875,
                                            interp_turbidity=interp)
        assert_allclose(a.values, b.values)
        assert a.index.equals(local)


@pytest.mark.parametrize('year, expected', [
    (2015, [-15.5, 15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258,
            288.5, 319, 349.5, 380.5]),
    (2016, [-15.5, 15.5, 45.5, 75.5, 106, 136.5, 167, 197.5, 228.5, 259,
            289.5, 320, 350.5, 381.5]),
])
def test_calendar_month_middles(year, expected):
    assert_allclose(clearsky._calendar_month_middles(year), expected)


def test_haurwitz_low_sun():
    zenith = pd.Series([89.0, 90.5], index=[3, 7], name='z')
    out = clearsky.haurwitz(zenith)
    cz = np.cos(np.radians(89.0))
    assert list(out.columns) == ['ghi']
    assert list(out.index) == [3, 7]
    assert_allclose(out['ghi'], [1098 * cz * np.exp(-0.059 / cz), 0])


@pytest.mark.parametrize('elev, aod, w, p', [
    (10, 0.02, 0.5, 70000),
    (25, 0.049, 3, 101325),
    (5, 0.3, 6, 50000),
])
def test_simplified_solis_matches_equations(elev, aod, w, p):
    lw, lp = np.log(w), np.log(p / 101325)
    i0 = 1400 * (0.12 * w**0.56 * aod**2 + 0.97 * w**0.032 * aod
                 + 1.08 * w**0.0051 + 0.071 * lp)
    tb = ((1.82 + 0.056 * lw + 0.0071 * lw**2) * aod + 0.33 + 0.045 * lw
          + 0.0096 * lw**2 + (0.0089 * w + 0.13) * lp)
    b = ((0.00925 * aod**2 + 0.0148 * aod - 0.0172) * lw
         - 0.7565 * aod**2 + 0.5057 * aod + 0.4557)
    tg = ((1.24 + 0.047 * lw + 0.0061 * lw**2) * aod + 0.27 + 0.043 * lw
          + 0.009 * lw**2 + (0.0079 * w + 0.1) * lp)
    g = -0.0147 * lw - 0.3079 * aod**2 + 0.2846 * aod + 0.3798
    if aod < 0.05:
        c = [86 * w - 13800, -3.11 * w + 79.4, -0.23 * w + 74.8,
             0.092 * w - 8.86, 0.0042 * w + 3.12]
        tdp = -0.83 * (1 + aod)**-17.2
    else:
        c = [-0.21 * w + 11.6, 0.27 * w - 20.7, -0.134 * w + 15.5,
             0.0554 * w - 5.71, 0.0057 * w + 2.94]
        tdp = -0.71 * (1 + aod)**-15
    td = np.polyval(c, aod) + tdp * lp
    d = -0.337 * aod**2 + 0.63 * aod + 0.116 + lp / (18 + 152 * aod)
    s = np.sin(np.radians(elev))
    out = clearsky.simplified_solis(elev, aod, w, p, 1400)
    assert_allclose(out['dni'], i0 * np.exp(-tb / s**b))
    assert_allclose(out['ghi'], i0 * np.exp(-tg / s**g) * s)
    assert_allclose(out['dhi'], i0 * np.exp(-td / s**d))


def test_simplified_solis_mixed_scalar_array():
    aod = np.array([0.01, 0.2])
    pw = np.array([0.5, 4.0])
    by_aod = clearsky.simplified_solis(40, aod700=aod, precipitable_water=2.)
    by_pw = clearsky.simplified_solis(40, aod700=0.02, precipitable_water=pw)
    for i in range(2):
        one = clearsky.simplified_solis(40, aod[i], 2.)
        two = clearsky.simplified_solis(40, 0.02, pw[i])
        for key in ('ghi', 'dni', 'dhi'):
            assert_allclose(by_aod[key][i], one[key])
            assert_allclose(by_pw[key][i], two[key])


@pytest.mark.parametrize('interval, expected', [
    (1, (50, 75, 60, -45, 80, 0.005, 50)),
    (5, (60, 75, 65, -45, 80, 0.01, 60)),
    (15, (90, 75, 75, -45, 80, 0.032, 75)),
    (30, (120, 75, 90, -45, 80, 0.07, 96)),
])
def test_clearsky_threshold_table(interval, expected):
    assert_allclose(clearsky._clearsky_get_threshold(interval), expected)
    with pytest.raises(ValueError):
        clearsky._clearsky_get_threshold(30.5)


def _flat(measured=600., clear=500., n=12):
    times = pd.date_range('2020-06-01 12:00', periods=n, freq='1min')
    return (pd.Series(measured, index=times), pd.Series(clear, index=times))


@pytest.mark.parametrize('limit, is_clear', [(100, False), (101, True)])
@pytest.mark.parametrize('name', ['mean_diff', 'max_diff'])
def test_detect_clearsky_thresholds_are_strict(name, limit, is_clear):
    meas, clear = _flat()
    kwargs = {'mean_diff': 1000, 'max_diff': 1000, name: limit}
    out = clearsky.detect_clearsky(meas, clear, **kwargs)
    assert out.all() if is_clear else not out.any()


@pytest.mark.parametrize('kwargs', [
    {'lower_line_length': 0}, {'upper_line_length': 0},
    {'var_diff': 0}, {'slope_dev': 0},
])
def test_detect_clearsky_each_criterion_can_reject(kwargs):
    meas, clear = _flat(500.)
    assert clearsky.detect_clearsky(meas, clear).all()
    assert not clearsky.detect_clearsky(meas, clear, **kwargs).any()


def test_detect_clearsky_zero_clearsky_is_not_clear():
    meas, clear = _flat(0., 0.)
    out, comp, alpha = clearsky.detect_clearsky(meas, clear,
                                                return_components=True)
    assert not out.any()
    assert not comp['mean_nan_flag'].any()
    assert alpha == 1


def test_detect_clearsky_components_use_final_alpha():
    meas, clear = _flat(550.)
    out, comp, alpha = clearsky.detect_clearsky(meas.values, clear.values,
                                                times=meas.index,
                                                return_components=True)
    assert out.all()
    assert_allclose(alpha, 1.1)
    for key in ('mean_diff', 'max_diff', 'line_length', 'slope_max'):
        assert_allclose(comp[key].dropna(), 0, atol=1e-9)
    flags = [v for k, v in comp.items() if k.endswith('_flag')]
    assert len(flags) == 6
    assert (np.logical_and.reduce(flags) == comp['windows']).all()


def test_detect_clearsky_minimum_length():
    meas, clear = _flat(500., n=3)
    assert clearsky.detect_clearsky(meas, clear, window_length=3).all()


def test_detect_clearsky_infer_limits_uses_each_limit():
    times = pd.date_range('2020-06-01 12:00', periods=40, freq='5min')
    clear = pd.Series(800 + 100 * np.sin(np.arange(40) / 10), index=times)
    rng = np.random.default_rng(1)
    meas = clear + rng.normal(0, 25, 40)
    limits = clearsky._clearsky_get_threshold(5)
    names = ('window_length', 'mean_diff', 'max_diff', 'lower_line_length',
             'upper_line_length', 'var_diff', 'slope_dev')
    _, inferred, a1 = clearsky.detect_clearsky(
        meas, clear, infer_limits=True, return_components=True)
    _, explicit, a2 = clearsky.detect_clearsky(
        meas, clear, return_components=True, **dict(zip(names, limits)))
    assert a1 == a2
    for key in explicit:
        pd.testing.assert_series_equal(inferred[key], explicit[key])


def test_bird_matches_equations():
    z, am, w, o3, p, i0, asym, alb = 50., 1.55, 2., 0.35, 80000., 1400., .8, .6
    amp = atmosphere.get_absolute_airmass(am, p)
    tr = np.exp(-0.0903 * amp**0.84 * (1 + amp - amp**1.01))
    xo = o3 * am
    to = (1 - 0.1611 * xo * (1 + 139.48 * xo)**-0.3034
          - 0.002715 * xo / (1 + 0.044 * xo + 0.0003 * xo**2))
    tg = np.exp(-0.0127 * amp**0.26)
    xw = am * w
    tw = 1 - 2.4959 * xw / ((1 + 79.034 * xw)**0.6828 + 6.385 * xw)
    tau = 0.27583 * 0.2 + 0.35 * 0.1
    ta = np.exp(-tau**0.873 * (1 + tau - tau**0.7088) * am**0.9108)
    taa = 1 - 0.1 * (1 - am + am**1.06) * (1 - ta)
    rs = 0.0685 + (1 - asym) * (1 - ta / taa)
    cz = np.cos(np.radians(z))
    dni = 0.9662 * i0 * ta * tw * tg * to * tr
    ias = (i0 * cz * 0.79 * to * tg * tw * taa
           * (0.5 * (1 - tr) + asym * (1 - ta / taa)) / (1 - am + am**1.02))
    ghi = (dni * cz + ias) / (1 - alb * rs)
    out = clearsky.bird(z, am, 0.2, 0.1, w, o3, p, i0, asym, alb)
    assert_allclose(out['dni'], dni)
    assert_allclose(out['direct_horizontal'], dni * cz)
    assert_allclose(out['ghi'], ghi)
    assert_allclose(out['dhi'], ghi - dni * cz)


def test_bird_series_and_sun_below_horizon():
    zenith = pd.Series([90., 100.])
    out = clearsky.bird(zenith, pd.Series([30., 30.]), 0.15, 0.1, 1.5)
    assert isinstance(out, pd.DataFrame)
    assert_allclose(out['direct_horizontal'], 0)
    assert_allclose(out['ghi'], 0)
