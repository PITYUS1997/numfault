"""Additional tests for pvlib.irradiance."""
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pvlib import irradiance


def cosd(x):
    return np.cos(np.radians(x))


def sind(x):
    return np.sin(np.radians(x))


def test_klucher_formula_and_zero_ghi():
    tilt, zen = 40., 50.
    dhi = np.array([100., 0.])
    ghi = np.array([400., 0.])
    out = irradiance.klucher(tilt, 180., dhi, ghi, zen, 180.)
    f = 1 - (100 / 400)**2
    expected = (100 * 0.5 * (1 + cosd(tilt)) * (1 + f * sind(tilt / 2)**3)
                * (1 + f * cosd(zen - tilt)**2 * sind(zen)**3))
    assert_allclose(out, [expected, 0.])


def test_haydavies_components_and_projection_ratio():
    out = irradiance.haydavies(30., 180., 100., 700., 1400.,
                               projection_ratio=1.5, return_components=True)
    iso = 100 * 0.5 * 0.5 * (1 + cosd(30))
    assert_allclose(out['poa_isotropic'], iso)
    assert_allclose(out['poa_circumsolar'], 75.)
    assert_allclose(out['poa_sky_diffuse'], iso + 75.)


def test_haydavies_low_sun_rb_is_limited():
    # cos(zenith) is floored at 0.01745 near the horizon
    out = irradiance.haydavies(90., 180., 100., 700., 1400., 89.9, 180.,
                               return_components=True)
    assert_allclose(out['poa_circumsolar'],
                    100 * 0.5 * sind(89.9) / 0.01745)


def test_reindl_components_formula():
    tilt, zen = 35., 40.
    dhi, dni, ghi, i0 = 150., 600., 600., 1360.
    out = irradiance.reindl(tilt, 180., dhi, dni, ghi, i0, zen, 180.,
                            return_components=True)
    ai = dni / i0
    iso = dhi * (1 - ai) * (1 + cosd(tilt)) / 2
    circ = dhi * ai * cosd(zen - tilt) / cosd(zen)
    horizon = iso * np.sqrt(dni * cosd(zen) / ghi) * sind(tilt / 2)**3
    assert_allclose(out['poa_isotropic'], iso)
    assert_allclose(out['poa_circumsolar'], circ)
    assert_allclose(out['poa_horizon'], horizon)
    assert_allclose(out['poa_sky_diffuse'], iso + circ + horizon)


def test_king_formula_and_clipping():
    with pytest.warns(Warning, match='king'):
        out = irradiance.king(np.array([60., 180.]), np.array([100., 0.]),
                              np.array([500., 500.]), np.array([50., 0.]))
    expected = 100 * 0.75 + 500 * (0.012 * 50 - 0.04) * 0.25
    assert_allclose(out, [expected, 0.])


def test_get_sky_diffuse_errors():
    args = (30, 180, 40, 180, 500, 600, 100)
    with pytest.raises(ValueError, match='not supported'):
        irradiance.get_sky_diffuse(*args, model='Klucher',
                                   return_components=True)
    for model in ['haydavies', 'reindl', 'perez', 'perez-driesse']:
        with pytest.raises(ValueError, match='dni_extra is required'):
            irradiance.get_sky_diffuse(*args, model=model)
    with pytest.raises(ValueError):
        irradiance.get_sky_diffuse(*args, model='nonsense')


def test_get_total_irradiance_components_and_surface_type():
    out = irradiance.get_total_irradiance(
        30, 180, 40, 180, dni=500, ghi=600, dhi=100, dni_extra=1360,
        surface_type='snow', model='haydavies', diffuse_components=True)
    albedo = irradiance.SURFACE_ALBEDOS['snow']
    ground = 600 * albedo * (1 - cosd(30)) / 2
    assert_allclose(out['poa_ground_diffuse'], ground)
    assert_allclose(out['poa_direct'], 500 * cosd(10))
    assert_allclose(out['poa_sky_diffuse'],
                    out['poa_isotropic'] + out['poa_circumsolar'])
    assert_allclose(out['poa_global'], out['poa_direct'] + ground
                    + out['poa_sky_diffuse'])


def test_poa_components_dataframe_and_sun_behind():
    index = pd.date_range('2020-06-01 12:00', periods=2, freq='h')
    sky = pd.DataFrame({'poa_sky_diffuse': [50., 60.],
                        'poa_isotropic': [40., 45.]}, index=index)
    out = irradiance.poa_components(
        pd.Series([60., 120.], index=index), 800.,
        sky, pd.Series([10., 20.], index=index))
    assert_allclose(out['poa_direct'], [400., 0.])
    assert_allclose(out['poa_global'], [460., 80.])
    assert_allclose(out['poa_isotropic'], [40., 45.])


def test_perez_nan_airmass_gives_zero_components():
    out = irradiance.perez(
        30., 180., np.array([100., 100.]), np.array([500., 500.]), 1360.,
        np.array([40., 40.]), 180., np.array([1.3, np.nan]),
        return_components=True)
    assert out['poa_sky_diffuse'][0] > 0
    for value in out.values():
        assert value[1] == 0
    assert_allclose(out['poa_sky_diffuse'][0],
                    out['poa_isotropic'][0] + out['poa_circumsolar'][0]
                    + out['poa_horizon'][0])


def test_perez_driesse_horizontal_and_zero_dhi():
    # on a horizontal surface with the sun up, sky diffuse equals DHI
    out = irradiance.perez_driesse(0., 180., np.array([120., 0.]),
                                   np.array([600., 600.]), 1360., 45., 180.)
    assert_allclose(out, [120., 0.])


def test_ghi_from_poa_edge_inputs():
    ghi, conv, niter = irradiance.ghi_from_poa_driesse_2024(
        30, 180, 40, 180, np.array([np.nan, 0., -5., 1e5]), 1360,
        airmass=1.3, full_output=True)
    assert_allclose(ghi, [np.nan, 0., 0., np.nan])
    assert list(conv) == [False, True, True, False]
    assert list(niter) == [0, 0, 0, -1]
    with pytest.raises(ValueError, match='xtol'):
        irradiance.ghi_from_poa_driesse_2024(30, 180, 40, 180, 500, 1360,
                                             xtol=0)


def test_clearsky_index_invalid_and_limits():
    ghi = np.array([500., -10., 500., 900., np.nan, 500.])
    clear = np.array([1000., 1000., 0., 300., 1000., np.inf])
    out = irradiance.clearsky_index(ghi, clear, max_clearsky_index=2.5)
    assert_allclose(out, [0.5, 0., 0., 2.5, np.nan, np.nan])


def test_clearness_index_limits():
    out = irradiance.clearness_index(
        np.array([-10., 50., 5000.]), np.array([30., 89., 30.]), 1000.)
    assert_allclose(out, [0., 50 / 65, 2.0])


def test_disc_bad_values_are_zero():
    out = irradiance.disc(np.array([500., -1., 100.]),
                          np.array([30., 30., 88.]), 172)
    assert out['dni'][0] > 0
    assert_allclose(out['dni'][1:], 0.)
    no_pressure = irradiance.disc(500., 60., 172, pressure=None)
    half = irradiance.disc(500., 60., 172, pressure=101325 / 2)
    assert_allclose(half['airmass'], no_pressure['airmass'] / 2)


def test_erbs_driesse_requires_date_or_dni_extra_and_keeps_index():
    with pytest.raises(ValueError, match='must be provided'):
        irradiance.erbs_driesse(500., 30.)
    ghi = pd.Series([100., -5.], index=[3, 7])
    out = irradiance.erbs_driesse(ghi, 30., dni_extra=1360.)
    assert list(out.index) == [3, 7]
    assert_allclose(out['dni'].iloc[1], 0.)
    assert_allclose(out['dhi'].iloc[1], 0.)


def test_orgill_hollands_branches():
    zen, i0 = 30., 1000.
    kt = np.array([0.2, 0.5, 0.8])
    ghi = kt * i0 * cosd(zen)
    out = irradiance.orgill_hollands(ghi, zen, 1, dni_extra=i0)
    fraction = np.array([1 - 0.249 * 0.2, 1.557 - 1.84 * 0.5, 0.177])
    assert_allclose(out['kt'], kt)
    assert_allclose(out['dhi'], fraction * ghi)
    assert_allclose(out['dni'], (1 - fraction) * ghi / cosd(zen))


def test_boland_coefficients_and_max_zenith():
    # with a_coeff=0 the diffuse fraction is exactly one half
    out = irradiance.boland(np.array([400., 400.]), np.array([60., 70.]), 1,
                            a_coeff=0., max_zenith=65)
    assert_allclose(out['dhi'], [200., 400.])
    assert_allclose(out['dni'], [400., 0.])


def test_campbell_norman_series():
    zen = pd.Series([0., 60.])
    out = irradiance.campbell_norman(zen, 0.7, dni_extra=1000.)
    am = 1 / cosd(zen)
    dni = 1000 * 0.7**am
    dhi = 0.3 * (1 - 0.7**am) * 1000 * cosd(zen)
    assert_allclose(out['dni'], dni)
    assert_allclose(out['dhi'], dhi)
    assert_allclose(out['ghi'], dhi + dni * cosd(zen))


def test_dni_thresholds_and_clearsky_limit():
    zen = pd.Series([60., 85., 89., 89., 60.])
    dhi = pd.Series([100., 100., 100., 100., 300.])
    ghi = pd.Series([300., 200., 200., 100., 200.])
    out = irradiance.dni(ghi, dhi, zen, dni_clear=pd.Series(500., zen.index))
    assert_allclose(out, [400., 550., np.nan, 0., np.nan])


def test_complete_irradiance_solves_missing_component():
    zen = pd.Series([60.])
    ghi = irradiance.complete_irradiance(zen, dhi=pd.Series([100.]),
                                         dni=pd.Series([600.]))
    assert_allclose(ghi['ghi'], 400.)
    dhi = irradiance.complete_irradiance(zen, ghi=pd.Series([400.]),
                                         dni=pd.Series([600.]))
    assert_allclose(dhi['dhi'], 100.)
    with pytest.raises(ValueError, match='exactly one'):
        irradiance.complete_irradiance(zen, ghi=pd.Series([400.]))
