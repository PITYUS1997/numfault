"""Extra checks for pvlib.irradiance: limits, special cases, missing data.

Expected values come from the published formulas, physical limits or the
docstrings, never from the output of the code under test.
"""
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from pvlib import irradiance

TIMES = pd.date_range('2014-06-24 06:00', periods=3, freq='3h',
                      tz='Etc/GMT+7')


def cosd(x):
    return np.cos(np.radians(x))


def sind(x):
    return np.sin(np.radians(x))


def test_king_formula_and_floor():
    # King model: DHI(1+cos b)/2 + GHI(0.012 z - 0.04)(1-cos b)/2, >= 0
    tilt, z = 40, 35
    expected = (100*(1 + cosd(tilt))/2
                + 500*(0.012*z - 0.04)*(1 - cosd(tilt))/2)
    assert_allclose(irradiance.king(tilt, 100, 500, z), expected)
    assert irradiance.king(tilt, 0, 1000, 0) == 0


def test_perez_models_never_negative():
    # physical limit: sky diffuse irradiance cannot be negative. Under an
    # overcast sky F2 < 0, so for a steeply inclined plane the raw sum of
    # the Perez terms drops below zero
    for func in (irradiance.perez_driesse, irradiance.perez):
        assert func(172, 0, 100., 0., 1360., 35., 180., 1.2) == 0
        assert func(40, 180, 100., 0., 1360., 35., 180., 1.2) > 0


def test_perez_driesse_night_and_zero_dhi():
    # no diffuse light on the horizontal means none on the tilted plane
    assert irradiance.perez_driesse(40, 180, 0., 0., 1360., 95., 0.) == 0


def test_gti_dirint_low_aoi_nonnegative():
    # irradiance components are non-negative by definition. The helper is
    # used so that every row of the AOI < 90 calculation is visible;
    # pressure=0 is the vacuum limit, where DNI cos(z) can exceed GHI
    aoi = np.array([100, 70, 10])
    for pressure in (0., 93193.):
        ghi, dni, dhi, _ = irradiance._gti_dirint_lt_90(
            np.array([20, 300, 1000]), aoi, aoi < 90,
            np.array([80, 45, 20]), np.array([90, 135, 180]), TIMES,
            30, 180, pressure=pressure)
        for component in (ghi, dni, dhi):
            assert (component >= 0).all()


def test_gti_dirint_high_aoi_closure():
    # Marion 2015 sec. 2.2: GHI = DNI cos(z) + DHI, and for AOI >= 90 the
    # plane sees only isotropic sky and ground-reflected light
    poa = np.array([20, 500, 600])
    zen = np.array([80, 45, 20])
    out = irradiance.gti_dirint(
        poa, np.array([100, 70, 10]), zen, np.array([90, 135, 180]), TIMES,
        30, 180, albedo=0.25)
    first = out.iloc[0]
    assert first['dni'] > 0
    assert_allclose(first['ghi'], first['dni']*cosd(zen[0]) + first['dhi'])
    modeled = (first['dhi']*(1 + cosd(30))/2
               + first['ghi']*0.25*(1 - cosd(30))/2)
    assert_allclose(modeled, poa[0])


def test_gti_dirint_kt_prime_undefined_below_90():
    # docstring of the helper: "For AOI < 90 deg: NaN"
    kt_prime = pd.Series([0.2, 0.4, 0.7], index=TIMES)
    out = irradiance._gti_dirint_gte_90_kt_prime(
        np.array([100, 70, 10]), np.array([80, 45, 20]),
        np.array([90, 135, 180]), TIMES, kt_prime)
    assert_allclose(out.iloc[0], 0.4)
    assert out.iloc[1:].isna().all()


def test_orgill_hollands_pieces():
    # Orgill & Hollands (1977) piecewise diffuse fraction
    dni_extra, zen = 1400., 30.
    kt = np.array([0.2, 0.349, 0.35, 0.5, 0.75, 0.76])
    ghi = kt*dni_extra*cosd(zen)
    out = irradiance.orgill_hollands(ghi, zen, None, dni_extra=dni_extra)
    df = np.where(kt < 0.35, 1 - 0.249*kt, 1.557 - 1.84*kt)
    df = np.where(kt > 0.75, 0.177, df)
    assert_allclose(out['dhi']/ghi, df, rtol=1e-3)


def test_decomposition_bad_values():
    # docstrings: DNI is 0 beyond max_zenith or for negative GHI, and the
    # closure relation then gives DHI = GHI
    ghi = np.array([100., -5., 600.])
    zen = np.array([88., 40., 40.])
    doy = 172
    outs = [irradiance.erbs(ghi, zen, doy),
            irradiance.orgill_hollands(ghi, zen, doy),
            irradiance.boland(ghi, zen, doy),
            irradiance.louche(ghi, zen, doy, max_zenith=87)]
    for out in outs:
        assert_allclose(out['dni'][:2], 0)
        assert_allclose(out['dhi'][:2], ghi[:2])
        assert out['dni'][2] > 0
    out = irradiance.erbs_driesse(ghi, zen, doy)
    assert_allclose(out['dni'][:2], 0)
    # erbs_driesse clips negative GHI to zero
    assert_allclose(out['dhi'][:2], [100, 0])
    disc = irradiance.disc(ghi, zen, doy)
    assert_allclose(disc['dni'][:2], 0)


def test_clearness_indices_limits():
    # docstrings: clipped to [0, max]; cos(z) floored at min_cos_zenith
    kt = irradiance.clearness_index(np.array([-10., 5000., 50.]),
                                    np.array([30., 30., 89.]), 1400.)
    assert_allclose(kt, [0, 2, 50/(1400*0.065)])
    kt_prime = irradiance.clearness_index_zenith_independent(
        np.array([-0.5, 1.9]), np.array([1., 10.]))
    assert_allclose(kt_prime, [0, 2])


def test_clearsky_index_special_values():
    # docstring: non-finite ratios are 0, NaN inputs stay NaN, clipped
    out = irradiance.clearsky_index(
        np.array([10., np.nan, 100., -10., 900.]),
        np.array([0., 500., np.nan, 500., 100.]))
    assert_allclose(out, [0, np.nan, np.nan, 0, 2])


def test_beam_and_projection_behind_plane():
    # sun behind the plane gives no beam; a cosine lies within [-1, 1]
    assert irradiance.beam_component(90, 180, 45, 0, 800) == 0
    assert irradiance.poa_components(120, 800, 50, 10)['poa_direct'] == 0
    angles = np.linspace(0, 180, 1801)
    proj = irradiance.aoi_projection(angles, 180, angles, 180)
    assert np.all(proj <= 1)


def test_klucher_night_and_back_sun():
    # no light in gives none out; cos(AOI) is floored at 0 (GH 526)
    assert irradiance.klucher(40, 180, 0., 0., 95., 0.) == 0
    dhi, ghi, z, tilt = 100., 400., 60., 90.
    f = 1 - (dhi/ghi)**2
    expected = dhi*0.5*(1 + cosd(tilt))*(1 + f*sind(tilt/2)**3)
    assert_allclose(irradiance.klucher(tilt, 180, dhi, ghi, z, 0.), expected)


def test_haydavies_reindl_limits():
    # Rb = cos(AOI)/max(cos z, 0.01745) with cos(AOI) >= 0 (GH 432, 526)
    out = irradiance.haydavies(90, 180, 100., 700., 1400., 89.9, 180.,
                               return_components=True)
    assert_allclose(out['poa_circumsolar'],
                    100*0.5*sind(89.9)/0.01745)
    back = irradiance.haydavies(90, 180, 100., 700., 1400., 45., 0.,
                                return_components=True)
    assert back['poa_circumsolar'] == 0
    night = irradiance.reindl(40, 180, 0., 0., 0., 1400., 95., 0.)
    assert night == 0
    # sun below horizon: horizontal beam is floored at zero
    below = irradiance.reindl(40, 180, 50., 100., 20., 1400., 95., 0.)
    assert_allclose(below, 50*(1 - 100/1400)*(1 + cosd(40))/2)


def test_dirint_night_and_missing():
    # docstring: DNI is 0 beyond max_zenith; missing GHI stays missing
    times = pd.date_range('2014-06-24 03:00', periods=4, freq='3h',
                          tz='Etc/GMT+7')
    ghi = pd.Series([0., 600., 800., np.nan], index=times)
    zen = pd.Series([95., 50., 30., 40.], index=times)
    out = irradiance.dirint(ghi, zen, times)
    assert out.iloc[0] == 0
    assert np.isnan(out.iloc[3])
    assert (out.iloc[1:3] > 0).all()
    # dirindex: 0/0 at night is 0
    idx = irradiance.dirindex(ghi, ghi, ghi, zen, times)
    assert idx.iloc[0] == 0


def test_dni_rejects_unphysical():
    # docstring: negative DNI and zenith >= 88 deg become NaN, zero stays
    ghi = pd.Series([50., 200., 100.])
    dhi = pd.Series([100., 100., 100.])
    zen = pd.Series([40., 89., 89.])
    out = irradiance.dni(ghi, dhi, zen)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2] == 0


def test_ghi_from_poa_special_values():
    # missing in gives missing out; no light in gives zero GHI;
    # an unreachable POA is reported as NaN and not converged
    ghi, conv, _ = irradiance.ghi_from_poa_driesse_2024(
        30, 180, 40, 180, np.array([np.nan, 0., 1e5]), 1360,
        full_output=True)
    assert_allclose(ghi, [np.nan, 0, np.nan])
    assert list(conv) == [False, True, False]


def test_diffuse_par_spitters_formula():
    # Ma Lu et al. 2022, doi:10.1016/j.solener.2022.05.046
    z, k = 35., 0.4
    expected = ((1 + 0.3*(1 - k**2))*k
                / (1 + (1 - k**2)*cosd(z)**2*sind(z)**3))
    assert_allclose(irradiance.diffuse_par_spitters(z, k), expected)
