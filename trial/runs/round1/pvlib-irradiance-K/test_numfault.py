"""Extra tests for pvlib.irradiance.

Expected values are written out from the published model equations.
"""
import datetime

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pvlib import irradiance
from pvlib._deprecation import pvlibDeprecationWarning


def cosd(x):
    return np.cos(np.radians(x))


def sind(x):
    return np.sin(np.radians(x))


def test_extra_radiation_asce_and_output_types():
    doy = 100
    expected = 1000 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365))
    result = irradiance.get_extra_radiation(doy, 1000, method='ASCE')
    assert_allclose(result, expected)
    arr = irradiance.get_extra_radiation(np.array([doy, doy]), 1000, method='asce')
    assert isinstance(arr, np.ndarray)
    assert_allclose(arr, [expected, expected])
    day = datetime.date(2014, 4, 10)  # day of year 100
    assert_allclose(irradiance.get_extra_radiation(day, 1000, 'asce'),
                    expected)
    index = pd.DatetimeIndex(['2014-04-10'])
    pd.testing.assert_series_equal(
        irradiance.get_extra_radiation(index, 1000, 'asce'),
        pd.Series([expected], index=index))


def test_beam_component_front_and_back():
    # tilt 30 facing south, sun south at zenith 50 -> aoi 20
    assert_allclose(irradiance.beam_component(30, 180, 50, 180, 800),
                    800 * cosd(20))
    # sun behind a vertical surface
    assert irradiance.beam_component(90, 0, 50, 180, 800) == 0
    projection = irradiance.aoi_projection(
        30, 180, pd.Series([50.]), pd.Series([180.]))
    assert projection.name == 'aoi_projection'


def test_klucher_back_side_and_dark_sky():
    tilt, zenith, dhi, ghi = 90, 60, 100, 300
    F = 1 - (dhi / ghi)**2
    # sun is behind the surface, so the circumsolar term drops out
    expected = dhi * 0.5 * (1 + F * sind(45)**3)
    result = irradiance.klucher(tilt, 0, dhi, ghi, zenith, 180)
    assert_allclose(result, expected)
    dark = irradiance.klucher(tilt, 180, np.array([0.]), np.array([0.]),
                              zenith, 180)
    assert_allclose(dark, [0.])


def test_haydavies_limits():
    # AI = 1.2 makes the isotropic part negative, which is clipped to zero
    result = irradiance.haydavies(30, 180, 100, 1200, 1000,
                                  projection_ratio=2.,
                                  return_components=True)
    assert result['poa_isotropic'] == 0
    assert_allclose(result['poa_circumsolar'], 100 * 1.2 * 2)
    assert_allclose(result['poa_sky_diffuse'], 240)
    # at zenith 90 the horizontal projection is floored at 0.01745
    result = irradiance.haydavies(90, 180, 100, 500, 1000, 90, 180,
                                  return_components=True)
    assert_allclose(result['poa_circumsolar'], 100 * 0.5 / 0.01745)


def test_reindl_formula_and_zero_ghi():
    tilt, zen, dhi, dni, ghi, extra = 40, 30, 100, 600, 620, 1360
    ai = dni / extra
    rb = cosd(10) / cosd(30)
    iso = (1 - ai) * (1 + cosd(tilt)) / 2
    horizon = iso * np.sqrt(dni * cosd(zen) / ghi) * sind(20)**3
    result = irradiance.reindl(tilt, 180, dhi, dni, ghi, extra, zen, 180,
                               return_components=True)
    assert_allclose(result['poa_isotropic'], dhi * iso)
    assert_allclose(result['poa_circumsolar'], dhi * ai * rb)
    assert_allclose(result['poa_horizon'], dhi * horizon)
    assert_allclose(result['poa_sky_diffuse'],
                    dhi * (iso + ai * rb + horizon))
    no_ghi = irradiance.reindl(tilt, 180, dhi, dni, 0, extra, zen, 180,
                               return_components=True)
    assert no_ghi['poa_horizon'] == 0


def test_king_value_and_clip():
    with pytest.warns(pvlibDeprecationWarning):
        result = irradiance.king(60, np.array([100., 0.]),
                                 np.array([400., 400.]),
                                 np.array([50., 0.]))
    # second point is negative before clipping
    assert_allclose(result, [100 * 0.75 + 400 * 0.56 * 0.25, 0])


def test_perez_overcast_bin_and_missing_airmass():
    dhi, extra, airmass, zen, tilt = 200., 1364., 2., 60., 30.
    delta = dhi * airmass / extra
    z = np.radians(zen)
    # first row of allsitescomposite1990 (dni = 0 gives epsilon = 1)
    F1 = -0.008 + 0.588 * delta - 0.062 * z
    F2 = -0.060 + 0.072 * delta - 0.022 * z
    F1 = max(F1, 0)
    iso = dhi * 0.5 * (1 - F1) * (1 + cosd(tilt))
    circ = dhi * F1 * cosd(zen - tilt) / cosd(zen)
    horizon = dhi * F2 * sind(tilt)
    result = irradiance.perez(
        tilt, 180, dhi, 0., extra, zen, 180, np.array([airmass, np.nan]),
        return_components=True)
    assert_allclose(result['poa_isotropic'], [iso, 0])
    assert_allclose(result['poa_circumsolar'], [circ, 0])
    assert_allclose(result['poa_horizon'], [horizon, 0])
    assert_allclose(result['poa_sky_diffuse'], [iso + circ + horizon, 0])


def test_perez_driesse_series_components_sum():
    index = pd.date_range('2020-06-01 12:00', periods=2, freq='h')
    result = irradiance.perez_driesse(
        35, 180, pd.Series([100., 300.], index), pd.Series([800., 0.], index),
        1360, pd.Series([30., 60.], index), 180, return_components=True)
    assert isinstance(result, pd.DataFrame)
    total = result[['poa_isotropic', 'poa_circumsolar',
                    'poa_horizon']].sum(axis=1)
    assert_allclose(total, result['poa_sky_diffuse'])


def test_surface_type_overrides_albedo_and_dataframe_components():
    ground = irradiance.get_ground_diffuse(90, 1000, albedo=0.9,
                                           surface_type='sea')
    assert_allclose(ground, 1000 * 0.06 * 0.5)
    sky = pd.DataFrame({'poa_sky_diffuse': [50.], 'poa_isotropic': [50.]})
    result = irradiance.poa_components(
        pd.Series([120.]), pd.Series([700.]), sky, pd.Series([10.]))
    assert result['poa_direct'].iloc[0] == 0
    assert result['poa_global'].iloc[0] == 60
    assert result['poa_isotropic'].iloc[0] == 50


def test_disc_bad_inputs_and_pressure_none():
    result = irradiance.disc(np.array([500., -5., 500.]),
                             np.array([40., 40., 88.]),
                             np.array([180, 180, 180]), pressure=None)
    assert result['dni'][0] > 0
    assert_allclose(result['dni'][1:], 0)
    # Kasten (1966) relative airmass, not pressure corrected
    am = 1 / (cosd(40) + 0.15 * (93.885 - 40)**-1.253)
    assert_allclose(result['airmass'][0], am)


@pytest.mark.parametrize('kt,a,b,c', [
    # cloudy and clear branches of Maxwell (1987)
    (0.5, 0.512 - 1.56*0.5 + 2.286*0.25 - 2.222*0.125,
     0.37 + 0.962*0.5, -0.28 + 0.932*0.5 - 2.048*0.25),
    (0.7, -5.743 + 21.77*0.7 - 27.49*0.49 + 11.56*0.343,
     41.4 - 118.5*0.7 + 66.05*0.49 + 31.9*0.343,
     -47.01 + 184.2*0.7 - 222.0*0.49 + 73.81*0.343),
])
def test_disc_kn_branches_and_airmass_cap(kt, a, b, c):
    Kn, am = irradiance._disc_kn(kt, 20., max_airmass=3)
    knc = 0.866 - 0.122*3 + 0.0121*9 - 0.000653*27 + 1.4e-05*81
    assert am == 3
    assert_allclose(Kn, knc - (a + b * np.exp(c * 3)))


@pytest.mark.parametrize('func,kt,fraction', [
    (irradiance.erbs, 0.1, 1 - 0.009),
    (irradiance.erbs, 0.5,
     0.9511 - 0.1604*0.5 + 4.388*0.25 - 16.638*0.125 + 12.336*0.0625),
    (irradiance.erbs, 0.9, 0.165),
    (irradiance.orgill_hollands, 0.2, 1 - 0.249*0.2),
    (irradiance.orgill_hollands, 0.5, 1.557 - 1.84*0.5),
    (irradiance.orgill_hollands, 0.9, 0.177),
])
def test_decomposition_regimes(func, kt, fraction):
    doy, zen = 100, 45.
    ghi = kt * irradiance.get_extra_radiation(doy) * cosd(zen)
    result = func(ghi, zen, doy)
    assert_allclose(result['kt'], kt)
    assert_allclose(result['dhi'], fraction * ghi)
    assert_allclose(result['dni'], (1 - fraction) * ghi / cosd(zen))


def test_boland_coefficients_and_louche():
    doy, zen, kt = 100, 45., 0.5
    extra = irradiance.get_extra_radiation(doy)
    ghi = kt * extra * cosd(zen)
    result = irradiance.boland(ghi, zen, doy, a_coeff=7.997, b_coeff=0.586)
    assert_allclose(result['dhi'], ghi / (1 + np.exp(7.997 * (kt - 0.586))))
    kb = (-10.627*kt**5 + 15.307*kt**4 - 5.205*kt**3 + 0.994*kt**2
          - 0.059*kt + 0.002)
    result = irradiance.louche(ghi, zen, doy)
    assert_allclose(result['dni'], kb * extra)
    assert_allclose(result['dhi'], ghi - kb * extra * cosd(zen))
    night = irradiance.louche(10., 95., doy)
    assert night['dni'] == 0
    assert night['dhi'] == 10


def test_erbs_driesse_inputs():
    with pytest.raises(ValueError, match='Either datetime_or_doy or dni'):
        irradiance.erbs_driesse(500, 30)
    index = pd.date_range('2020-06-01', periods=2, freq='h')
    result = irradiance.erbs_driesse(pd.Series([900., -10.], index),
                                     pd.Series([30., 30.], index),
                                     dni_extra=1000.)
    pd.testing.assert_index_equal(result.index, index)
    # first point has kt > 0.792
    assert_allclose(result['dhi'], [0.165 * 900, 0])
    assert_allclose(result['dni'], [0.835 * 900 / cosd(30), 0])


def test_campbell_norman_values():
    # zenith 60 gives airmass 2 at standard pressure
    result = irradiance.campbell_norman(60., 0.7, dni_extra=1000.)
    assert_allclose(result['dni'], 490)
    assert_allclose(result['dhi'], 0.3 * 510 * 0.5)
    assert_allclose(result['ghi'], 0.3 * 510 * 0.5 + 245)


def test_dni_thresholds():
    ghi = pd.Series([500., 50., 100., 100.])
    dhi = pd.Series([100., 60., 10., 100.])
    zenith = pd.Series([85., 40., 89., 89.])
    result = irradiance.dni(ghi, dhi, zenith, dni_clear=pd.Series([200.] * 4),
                            clearsky_tolerance=1.5)
    assert_allclose(result, [300, np.nan, np.nan, 0])


def test_ghi_from_poa_round_trip_and_edges():
    args = (30, 180, 40, 180)
    poa = irradiance._poa_from_ghi(*args, 600., 1360, None, 0.25)
    poa_series = pd.Series([poa, 0., np.nan, 5000.])
    ghi, conv, niter = irradiance.ghi_from_poa_driesse_2024(
        *args, poa_series, 1360, xtol=0.001, full_output=True)
    assert_allclose(ghi, [600, 0, np.nan, np.nan], atol=0.002)
    assert conv.tolist() == [True, True, False, False]
    assert niter.iloc[3] == -1
    with pytest.raises(ValueError, match='xtol too small'):
        irradiance.ghi_from_poa_driesse_2024(*args, poa, 1360, xtol=0)


def test_clearsky_index_special_values():
    result = irradiance.clearsky_index(
        np.array([10., 0., -5., 900., np.nan]),
        np.array([0., 0., 100., 300., 100.]))
    assert_allclose(result, [0, 0, 0, 2, np.nan])


def test_complete_irradiance_requires_one_missing():
    with pytest.raises(ValueError, match='exactly one'):
        irradiance.complete_irradiance(pd.Series([30.]), ghi=pd.Series([1.]))


def test_dirint_delta_kt_prime_edges_and_dew_point():
    times = pd.date_range('2020-06-01', periods=4, freq='h')
    kt_prime = pd.Series([0.2, 0.5, 0.6, np.nan], times)
    delta = irradiance._delta_kt_prime_dirint(kt_prime, True, times)
    assert_allclose(delta, [0.3, 0.2, 0.1, np.nan])
    w = irradiance._temp_dew_dirint(np.array([10, 20, 0, np.nan]), times)
    assert_allclose(w, [np.exp(0.625), np.exp(1.325), np.exp(-0.075), -1])
