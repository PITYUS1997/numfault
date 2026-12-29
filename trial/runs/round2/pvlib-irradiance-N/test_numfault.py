"""Checks derived from published formulas, documented rules and physical
limits."""
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pvlib import irradiance

cosd = lambda x: np.cos(np.radians(x))  # noqa: E731
sind = lambda x: np.sin(np.radians(x))  # noqa: E731


def _times(n, start='2019-06-20 06:00'):
    return pd.date_range(start, periods=n, freq='1h', tz='Etc/GMT+7')


def test_beam_ground_and_king_limits():
    # documented: beam = max(dni * cos(aoi), 0)
    assert irradiance.beam_component(90, 0, 60, 180, 800) == 0
    assert_allclose(irradiance.beam_component(90, 180, 60, 180, 800),
                    800 * sind(60))
    res = irradiance.poa_components(np.array([120., 60.]), 800, 50, 10)
    assert_allclose(res['poa_direct'], [0, 400])
    # King formula; a sky irradiance cannot be negative
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert irradiance.king(40, -100, 100, 30) == 0
        expected = (100 * (1 + cosd(40)) / 2
                    + 500 * (0.012 * 30 - 0.04) * (1 - cosd(40)) / 2)
        assert_allclose(irradiance.king(40, 100, 500, 30), expected)


def test_klucher():
    # Klucher 1979; sun behind the surface gives cos(aoi) -> 0; ghi=0 -> F=0
    iso = 100 * (1 + cosd(90)) / 2
    F = 1 - (100 / 400)**2
    expected = iso * (1 + F * sind(45)**3)
    assert_allclose(irradiance.klucher(90, 0, 100, 400, 60, 180), expected)
    zero = irradiance.klucher(90, 180, 0., 0., 60, 180)
    assert zero == 0
    for dhi, ghi in [(pd.Series([100.]), pd.Series([400.])),
                     (np.array([100.]), np.array([400.]))]:
        assert_allclose(irradiance.klucher(90, 0, dhi, ghi, 60, 180),
                        expected)
    res = irradiance.klucher(40, 180, pd.Series([0.]), pd.Series([0.]),
                             60, 180)
    assert res.iloc[0] == 0


def test_haydavies_and_reindl_limits():
    # Hay & Davies / Reindl formulas; Rb = 0 when the sun is behind
    AI = 700 / 1400
    res = irradiance.haydavies(90, 0, 100, 700, 1400, 60, 180,
                               return_components=True)
    assert res['poa_circumsolar'] == 0
    assert_allclose(res['poa_sky_diffuse'], 100 * (1 - AI) * 0.5)
    # documented cos(zenith) floor of 0.01745 near the horizon (GH 432)
    res = irradiance.haydavies(90, 180, 100, 700, 1400, 89.9, 180,
                               return_components=True)
    assert_allclose(res['poa_circumsolar'],
                    100 * AI * sind(89.9) / 0.01745)
    # dni above dni_extra: components never negative
    res = irradiance.haydavies(40, 180, 100, 1500, 1400, 30, 180,
                               return_components=True)
    assert res['poa_isotropic'] == 0

    res = irradiance.reindl(90, 0, 100, 700, 400, 1400, 60, 180)
    h = np.sqrt(700 * cosd(60) / 400) * sind(45)**3
    assert_allclose(res, 100 * (1 - AI) * 0.5 * (1 + h))
    res = irradiance.reindl(90, 180, 100, 700, 400, 1400, 89.9, 180)
    h = np.sqrt(700 * cosd(89.9) / 400) * sind(45)**3
    assert_allclose(res, 100 * ((1 - AI) * 0.5 * (1 + h)
                                + AI * sind(89.9) / 0.01745))
    # sun below horizon: no beam on the horizontal, no horizon brightening
    res = irradiance.reindl(90, 0, 100, 700, 400, 1400, 100, 180)
    assert_allclose(res, 100 * (1 - AI) * 0.5)
    # ghi == 0: horizon term vanishes
    res = irradiance.reindl(90, 0, 100, 700, 0, 1400, 60, 180)
    assert_allclose(res, 100 * (1 - AI) * 0.5)


def test_perez_limits():
    args = dict(surface_tilt=90, surface_azimuth=0, dni=900, dni_extra=1400,
                solar_azimuth=180, airmass=2.)
    # sun behind the surface: no circumsolar
    res = irradiance.perez(dhi=100, solar_zenith=60, return_components=True,
                           **args)
    assert res['poa_circumsolar'] == 0
    assert res['poa_sky_diffuse'] >= 0
    # missing airmass -> documented zero output, all components
    args['airmass'] = np.nan
    res = irradiance.perez(dhi=100, solar_zenith=60, return_components=True,
                           **args)
    assert all(v == 0 for v in res.values())
    # overcast (bin 1, Perez 1990 table): F1 would be negative -> 0
    res = irradiance.perez(40, 180, 10, 0, 1400, 60, 180, 1.1,
                           return_components=True)
    assert res['poa_circumsolar'] == 0
    assert_allclose(res['poa_isotropic'], 10 * (1 + cosd(40)) / 2)
    # Perez 1990: the circumsolar divisor is max(cos 85, cos zenith)
    res = irradiance.perez(90, 180, 100, 900, 1400, 88, 180, 10.,
                           return_components=True)
    F1 = (res['poa_circumsolar'] / 100) * cosd(85) / sind(88)
    assert_allclose(res['poa_isotropic'], 0.5 * (1 - F1) * 100)


def test_perez_driesse_limits():
    kw = dict(surface_azimuth=180, solar_azimuth=180, dni_extra=1400)
    res = irradiance.perez_driesse(90, dhi=100, dni=900, solar_zenith=88,
                                   return_components=True, **kw)
    F1 = 1 - 2 * res['poa_isotropic'] / 100
    assert -1e-9 <= F1 <= 0.9 + 1e-9
    assert_allclose(res['poa_circumsolar'], 100 * F1 * sind(88) / cosd(85))
    res = irradiance.perez_driesse(90, 0, 100, 900, 1400, 60, 180,
                                   return_components=True)
    assert res['poa_circumsolar'] == 0
    # F1 is limited to [0, 0.9]
    zen = np.array([0., 30., 60., 80., 85.])
    for dhi, dni in [(5, 1000), (800, 0), (20, 900)]:
        res = irradiance.perez_driesse(
            0, 180, dhi, dni, 1400, zen, 180, return_components=True)
        F1 = 1 - res['poa_isotropic'] / dhi
        assert np.all(F1 >= -1e-9) and np.all(F1 <= 0.9 + 1e-9)
    assert irradiance.perez_driesse(40, 180, -100, 900, 1400, 30, 180) == 0
    # dhi = 0 gives no diffuse, not NaN
    assert irradiance.perez_driesse(40, 180, 0, 900, 1400, 30, 180) == 0


def test_perez_driesse_night_airmass():
    # documented (Driesse 2024): beyond 90 deg airmass is held at its
    # horizon value, so a supplied value is irrelevant there
    a = irradiance.perez_driesse(40, 180, 10, 0, 1400, 95, 180, airmass=1.)
    b = irradiance.perez_driesse(40, 180, 10, 0, 1400, 95, 180, airmass=30.)
    assert_allclose(a, b)
    assert np.isfinite(a)


def test_index_limits():
    res = irradiance.clearsky_index(
        np.array([-10., 500., 100., 3000., np.nan, 100.]),
        np.array([500., 1000., 0., 1000., 1000., np.nan]))
    assert_allclose(res, [0, 0.5, 0, 2, np.nan, np.nan])
    res = irradiance.clearness_index(np.array([-5., 500., 500., 5000.]),
                                     np.array([30., 60., 100., 30.]), 1400)
    assert_allclose(res, [0, 500 / 700, 2, 2])
    assert_allclose(irradiance.clearness_index(50, 100, 1400), 50 / 91)
    res = irradiance.clearness_index_zenith_independent(
        np.array([-0.1, 5.]), 1.5)
    assert_allclose(res, [0, 2])


@pytest.mark.parametrize('func', [
    irradiance.erbs, irradiance.erbs_driesse, irradiance.orgill_hollands,
    irradiance.boland, irradiance.louche])
def test_decomposition_bad_values(func):
    # documented: night, negative ghi -> dni = 0 and dhi = ghi
    times = _times(4)
    ghi = pd.Series([600., -5., 30., 500.], times)
    zen = pd.Series([30., 40., 95., 60.], times)
    res = func(ghi, zen, times)
    assert_allclose(res['dni'].iloc[1:3], 0)
    # erbs_driesse documents that negative ghi is first set to zero
    low = ghi.clip(lower=0) if func is irradiance.erbs_driesse else ghi
    assert_allclose(res['dhi'].iloc[1:3], low.iloc[1:3])
    # closure with a realistic angle
    good = [0, 3]
    assert_allclose((res['dni'] * cosd(zen) + res['dhi']).iloc[good],
                    ghi.iloc[good])
    assert (res['dni'] >= 0).all()


def test_erbs_orgill_boundaries():
    kt = np.array([0.1, 0.22, 0.5, 0.8, 0.9, 1.3])
    # Erbs 1982 and Orgill & Hollands 1977 piecewise correlations
    times = _times(6)
    I0 = irradiance.get_extra_radiation(times)
    ghi = pd.Series(kt, times) * I0
    k = np.minimum(kt, 1)
    poly = (0.9511 - 0.1604 * k + 4.388 * k**2 - 16.638 * k**3
            + 12.336 * k**4)
    df = np.where(k <= 0.22, 1 - 0.09 * k, np.where(k <= 0.8, poly, 0.165))
    res = irradiance.erbs(ghi, 0, times)
    assert_allclose(res['kt'], k)
    assert_allclose(res['dhi'], df * ghi)

    kt = np.array([0.1, 0.35, 0.5, 0.75, 0.9, 1.3])
    ghi = pd.Series(kt, times) * I0
    k = np.minimum(kt, 1)
    df = np.where(k < 0.35, 1 - 0.249 * k,
                  np.where(k <= 0.75, 1.557 - 1.84 * k, 0.177))
    # avoid floating point ambiguity exactly on the breakpoints
    res = irradiance.orgill_hollands(ghi, 0, times)
    assert_allclose(res['dhi'], df * ghi, rtol=3e-3)


def test_disc():
    times = _times(4)
    res = irradiance.disc(pd.Series([600., 30., -1., 1500.], times),
                          pd.Series([30., 88., 30., 30.], times), times)
    assert_allclose(res['dni'].iloc[1:3], 0)
    assert res['kt'].iloc[3] == 1
    assert res['kt'].iloc[2] == 0
    # documented max_airmass limit (GH 450)
    res = irradiance.disc(20, 86, 172)
    assert res['airmass'] == 12
    assert res['dni'] >= 0
    res = irradiance.disc(20, 86, 172, max_airmass=5)
    assert res['airmass'] == 5
    assert irradiance.disc(1, 20, 172)['dni'] >= 0


def test_dirint_bins_and_night():
    # Perez 1992 DIRINT: result is NaN where ghi missing, zero at night
    times = _times(4)
    ghi = pd.Series([600., 30., np.nan, 30.], times)
    zen = pd.Series([30., 95., 95., 88.], times)
    res = irradiance.dirint(ghi, zen, times)
    assert res.iloc[1] == 0 and res.iloc[3] == 0
    assert np.isnan(res.iloc[2])
    # a missing dew point is the same as no dew point
    a = irradiance.dirint(ghi, zen, times,
                          temp_dew=pd.Series(np.nan, times))
    pd.testing.assert_series_equal(a, irradiance.dirint(ghi, zen, times))
    res = irradiance.dirindex(
        ghi, ghi_clear=ghi * 1.1, dni_clear=pd.Series(900., times),
        zenith=zen, times=times)
    assert res.iloc[1] == 0
    assert (res.dropna() >= 0).all()


def test_gti_dirint_missing_and_non_negative():
    times = pd.DatetimeIndex(['2014-06-24 06:00', '2014-06-24 09:00',
                              '2014-06-24 12:00']).tz_localize('Etc/GMT+7')
    aoi = pd.Series([100., 45., 10.], times)
    zen = pd.Series([80., 45., 20.], times)
    azi = pd.Series([90., 135., 180.], times)
    poa = pd.Series([20., 300., 1000.], times)
    # no AOI in the 65-80 window: documented as missing, not zero
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = irradiance.gti_dirint(poa, aoi, zen, azi, times, 30, 180)
        assert res.iloc[0].isna().all()
        # physical limit: irradiance is never negative
        for pressure in [0., 93193.]:
            res = irradiance.gti_dirint(
                poa, aoi, zen, azi, times, 30, 180, pressure=pressure,
                calculate_gt_90=False)
            assert (res.dropna() >= 0).all().all()
        aoi = pd.Series([100., 70., 10.], times)
        res = irradiance.gti_dirint(pd.Series([20., 900., 1000.], times),
                                    aoi, zen, azi, times, 30, 180)
        assert (res.dropna() >= 0).all().all()
        # closure ghi = dni*cos(zenith) + dhi for the AOI >= 90 point
        row = res.iloc[0]
        assert_allclose(row['ghi'], row['dni'] * cosd(80) + row['dhi'])


def test_ghi_from_poa():
    # documented: NaN stays NaN, non-positive poa gives zero ghi
    res = irradiance.ghi_from_poa_driesse_2024(
        30, 180, 40, 180, np.array([np.nan, 0., -5.]), 1366,
        full_output=True)
    assert_allclose(res[0], [np.nan, 0, 0])
    assert list(res[1]) == [False, True, True]
    # unreachable poa: no solution
    ghi, conv, niter = irradiance.ghi_from_poa_driesse_2024(
        30, 180, 40, 180, 5000., 1366, full_output=True)
    assert np.isnan(ghi) and not conv and niter == -1
    with pytest.raises(ValueError):
        irradiance.ghi_from_poa_driesse_2024(30, 180, 40, 180, 500, 1366,
                                             xtol=0)


def test_dni_and_complete():
    ghi = pd.Series([500., 50., 100., 100., 900., 900.])
    dhi = pd.Series([100., 80., 50., 100., 100., 100.])
    zen = pd.Series([60., 60., 89., 89., 85., 60.])
    clear = pd.Series(900.)
    res = irradiance.dni(ghi, dhi, zen)
    assert_allclose(res.iloc[:4], [800, np.nan, np.nan, 0])
    res = irradiance.dni(ghi, dhi, zen, dni_clear=clear.repeat(6).set_axis(
        ghi.index))
    assert_allclose(res.iloc[4], 990)
    assert_allclose(res.iloc[5], 1600)
    res = irradiance.complete_irradiance(zen, dhi=dhi, dni=ghi)
    assert_allclose(res['ghi'], dhi + ghi * cosd(zen))
    res = irradiance.complete_irradiance(zen, ghi=ghi, dni=dhi)
    assert_allclose(res['dhi'], ghi - dhi * cosd(zen))


def test_extra_radiation_methods():
    # ASCE formula: 1 + 0.033 cos(2 pi doy / 365)
    assert_allclose(irradiance.get_extra_radiation(100, method='asce'),
                    1366.1 * (1 + 0.033 * np.cos(2 * np.pi * 100 / 365)))
    res = irradiance.get_extra_radiation(np.array([1, 182]), method='nrel')
    assert res[0] > 1366.1 > res[1]


def test_campbell_norman_and_spitters():
    # Campbell & Norman 1998 eq 11.11-11.13
    res = irradiance.campbell_norman(60., 0.7, pressure=80000.,
                                     dni_extra=1400.)
    m = 80000 / 101325 / cosd(60)
    dhi = 0.3 * (1 - 0.7**m) * 1400 * cosd(60)
    assert_allclose(res['dni'], 1400 * 0.7**m)
    assert_allclose(res['dhi'], dhi)
    assert_allclose(res['ghi'], dhi + 1400 * 0.7**m * cosd(60))
    # Spitters 1986 eq 9, elevation = 90 - zenith
    f = 0.5
    expected = ((1 + 0.3 * (1 - f**2)) * f
                / (1 + (1 - f**2) * cosd(35)**2 * cosd(55)**3))
    assert_allclose(irradiance.diffuse_par_spitters(35, f), expected)


def test_ground_and_dispatch():
    assert_allclose(irradiance.get_ground_diffuse(40, 800, 0.3),
                    800 * 0.3 * (1 - cosd(40)) / 2)
    with pytest.raises(ValueError):
        irradiance.get_sky_diffuse(30, 180, 40, 180, 800, 500, 100,
                                   model='king', return_components=True)
    for model in ['haydavies', 'reindl', 'perez', 'perez-driesse']:
        with pytest.raises(ValueError):
            irradiance.get_sky_diffuse(30, 180, 40, 180, 800, 500, 100,
                                       model=model)


def test_sky_diffuse_never_negative():
    # physical limit: irradiance cannot be negative, even where the fitted
    # horizon term is strongly negative
    with np.errstate(divide='ignore'):
        res = irradiance.perez_driesse(40, 180, 118.458, 939.954, 0.0,
                                       10.564, 144.765, 1.016)
    assert res >= 0
    assert irradiance.perez(90, 0, 500, 900, 700, 30, 180, 10.) >= 0

    # DHI limit inside gti_dirint: low pressure drives DNI up
    times = pd.DatetimeIndex(['2014-06-24 06:00', '2014-06-24 09:00',
                              '2014-06-24 12:00']).tz_localize('Etc/GMT+7')
    args = [pd.Series(v, times) for v in
            ([20., 300., 1000.], [100., 70., 10.], [80., 45., 20.],
             [90., 135., 180.])]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = irradiance.gti_dirint(*args, times, 30, 180, pressure=0.,
                                    calculate_gt_90=False)
    assert (res.dropna() >= 0).all().all()

    # AOI >= 90: DNI projected with cos of the zenith in degrees. A large
    # kt' gives a large DNI, which must not turn GHI negative.
    args = [pd.Series(v, times) for v in
            ([20., 300., 1000.], [100., 70., 10.], [80., 45., 20.],
             [90., 135., 180.])]
    args[0].iloc[1] = 500.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = irradiance.gti_dirint(*args, times, 30, 180, pressure=93193.)
    assert (res.dropna() >= 0).all().all()
    row = res.iloc[0]
    assert_allclose(row['ghi'], row['dni'] * cosd(80) + row['dhi'])


def test_gti_dirint_dhi_floor_and_night():
    times = pd.DatetimeIndex(['2014-06-24 06:00', '2014-06-24 09:00',
                              '2014-06-24 12:00']).tz_localize('Etc/GMT+7')

    def s(*v):
        return pd.Series(v, times, dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # physical limit: DHI is never negative
        res = irradiance.gti_dirint(
            s(72, 261, 136), s(30, 61, 53), s(60, 43, 14), s(139, 182, 179),
            times, 22, 180, pressure=0., calculate_gt_90=False)
        assert (res['dhi'] >= 0).all()
        # sun below the horizon and AOI >= 90: kt' cannot be estimated, so
        # the result is documented as missing rather than zero
        res = irradiance.gti_dirint(
            s(20, 300, 1000), s(100, 45, 10), s(91, 45, 20),
            s(90, 135, 180), times, 30, 180)
    assert res.iloc[0].isna().all()
    # The public result hides which value kt' took, so check the helper: only
    # times with zenith < 90 and AOI >= 90 are assigned an average kt'; all
    # others stay missing (not zero).
    kt_prime = irradiance._gti_dirint_gte_90_kt_prime(
        s(100, 70, 10), s(80, 45, 20), s(90, 135, 180), times,
        s(0.2, 0.3, 0.7))
    assert_allclose(kt_prime, [0.3, np.nan, np.nan])
