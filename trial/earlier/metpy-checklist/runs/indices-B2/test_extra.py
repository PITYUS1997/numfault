"""Science checks for `metpy.calc.indices` with independently derived expected values."""
import numpy as np
import pytest

from metpy.calc import (bulk_shear, bunkers_storm_motion, corfidi_storm_motion, critical_angle,
                        mean_pressure_weighted, precipitable_water, significant_tornado,
                        supercell_composite, weighted_continuous_average)
from metpy.testing import assert_almost_equal, assert_array_almost_equal
from metpy.units import units

P = np.array([1000., 900., 800., 700.])
TD = np.array([20., 14., 6., -3.])


def _trapz(y, x):
    """Trapezoid rule written out by hand."""
    y, x = np.asarray(y), np.asarray(x)
    return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))


def _pw_mm(p_hpa, td_c):
    """PW = 1/(rho_w g) int r dp (Salby 1996), with Bolton (1980) vapor pressure."""
    e = 6.112 * np.exp(17.67 * td_c / (td_c + 243.5))
    r = 0.622 * e / (p_hpa - e)
    # hPa -> Pa is 100, m -> mm is 1000; rho_w = 1000 kg/m^3, g = 9.80665 m/s^2
    return -_trapz(r, p_hpa * 100) / (1000 * 9.80665) * 1000


def _winds(p_hpa):
    """Winds linear in pressure, so layer means are known analytically."""
    return 5 + 0.04 * (1000 - p_hpa), -3 + 0.02 * (1000 - p_hpa)


def test_precipitable_water_formula_order_and_bounds():
    """Hand-integrated PW, independent of level order, and restricted by bottom/top."""
    order = [2, 0, 3, 1]
    pw = precipitable_water(P[order] * units.hPa, TD[order] * units.degC)
    assert_almost_equal(pw, _pw_mm(P, TD) * units.mm, 1)
    part = precipitable_water(P * units.hPa, TD * units.degC,
                              bottom=900 * units.hPa, top=800 * units.hPa)
    assert_almost_equal(part, _pw_mm(P[1:3], TD[1:3]) * units.mm, 1)


def test_precipitable_water_missing_levels():
    """A level missing either pressure or dewpoint is dropped, not counted as zero."""
    p = np.array([1000., np.nan, 900., 850., 800., 700.]) * units.hPa
    td = np.array([20., 17., 14., np.nan, 6., -3.]) * units.degC
    assert_almost_equal(precipitable_water(p, td), _pw_mm(P, TD) * units.mm, 1)


@pytest.mark.parametrize('kwargs', [{'top': 1001}, {'top': 699}, {'bottom': 1001},
                                    {'bottom': 699}])
def test_precipitable_water_bounds_both_sides(kwargs):
    """Each bound is rejected on either side of the profile."""
    with pytest.raises(ValueError, match='outside'):
        precipitable_water(P * units.hPa, TD * units.degC,
                           **{k: v * units.hPa for k, v in kwargs.items()})


def test_layer_means_default_and_pressure_depth():
    """Means over a layer, using the default 100 hPa depth and a specified layer."""
    p = np.arange(1000., 490., -10.)
    a = (2 * p) * units.kelvin
    # Mean of a linear function in dp is its value at the mid-pressure
    assert_almost_equal(weighted_continuous_average(p * units.hPa, a)[0],
                        1900 * units.kelvin, 6)
    assert_almost_equal(weighted_continuous_average(
        p * units.hPa, a, bottom=900 * units.hPa, depth=200 * units.hPa)[0],
        1600 * units.kelvin, 6)
    # int 2p p dp / int p dp = 4/3 (b^3 - t^3) / (b^2 - t^2)
    expected = 4 / 3 * (1000**3 - 900**3) / (1000**2 - 900**2)
    assert_almost_equal(mean_pressure_weighted(p * units.hPa, a)[0],
                        expected * units.kelvin, 1)


def _bunkers_profile():
    p = np.array([950., 900., 700., 500., 450., 400.])
    h = np.array([300., 800., 3000., 5800., 6300., 7500.]) * units.m
    u = 5 + 0.04 * (950 - p)
    v = -3 + 0.02 * (950 - p)
    return p * units.hPa, u, v, h


def test_bunkers_analytic_elevated_station_knots():
    """Bunkers et al. (2000) for a straight hodograph above a 300 m station, in knots."""
    p, u, v, h = _bunkers_profile()
    ms_to_kt = 3600 / 1852
    right, left, mean = bunkers_storm_motion(p, u * units.knot, v * units.knot, h)
    # 6 km AGL is 6300 m (450 hPa); mean wind is that at (950 + 450) / 2 = 700 hPa
    mean_exp = np.array([15., 2.])
    # Shear is along (2, 1); the right mover deviates 7.5 m/s clockwise from it
    dev = 7.5 * ms_to_kt * np.array([1., -2.]) / np.sqrt(5)
    assert_array_almost_equal(mean, mean_exp * units.knot, 6)
    assert_array_almost_equal(right, (mean_exp + dev) * units.knot, 3)
    assert_array_almost_equal(left, (mean_exp - dev) * units.knot, 3)


def test_bunkers_missing_height_and_pressure():
    """Levels with missing pressure or height are removed."""
    p, u, v, h = _bunkers_profile()
    clean = bunkers_storm_motion(p, u * units.m / units.s, v * units.m / units.s, h)
    p2 = np.insert(p.m, 2, np.nan) * units.hPa
    h2 = np.insert(h.m, 2, 2000.) * units.m
    u2 = np.insert(u, 2, 80.) * units.m / units.s
    v2 = np.insert(v, 2, -80.) * units.m / units.s
    p3 = np.insert(p2.m, 4, 600.) * units.hPa
    h3 = np.insert(h2.m, 4, np.nan) * units.m
    u3 = np.insert(u2.m, 4, 70.) * u2.units
    v3 = np.insert(v2.m, 4, 70.) * v2.units
    for got, want in zip(bunkers_storm_motion(p3, u3, v3, h3), clean):
        assert_array_almost_equal(got, want, 6)


def test_corfidi_analytic_llj_at_850():
    """Corfidi (2003): jet may sit exactly at 850 hPa; stronger winds above are ignored."""
    p = np.array([1000., 925., 850., 700., 500., 300., 200.])
    u = np.array([2., 4., -6., 10., 20., 30., 60.])
    v = np.array([3., 8., 18., 5., 2., 1., 0.])
    up, down = corfidi_storm_motion(p * units.hPa, u * units.knot, v * units.knot)
    layer = slice(2, 6)  # 850 to 300 hPa
    norm = (300**2 - 850**2) / 2
    cloud = np.array([_trapz(u[layer] * p[layer], p[layer]),
                      _trapz(v[layer] * p[layer], p[layer])]) / norm
    jet = np.array([-6., 18.])
    assert_array_almost_equal(up, (cloud - jet) * units.knot, 6)
    assert_array_almost_equal(down, (2 * cloud - jet) * units.knot, 6)


def test_corfidi_shallow_elevated_profile():
    """With data only from 800 to 400 hPa, the cloud layer is trimmed to the data."""
    p = np.array([800., 700., 600., 500., 400.])
    u, v = _winds(p)
    up, down = corfidi_storm_motion(p * units.hPa, u * units.knot, v * units.knot,
                                    u_llj=4 * units.knot, v_llj=9 * units.knot)
    norm = (400**2 - 800**2) / 2
    cloud = np.array([_trapz(u * p, p), _trapz(v * p, p)]) / norm
    jet = np.array([4., 9.])
    assert_array_almost_equal(up, (cloud - jet) * units.knot, 6)
    assert_array_almost_equal(down, (2 * cloud - jet) * units.knot, 6)


def test_bulk_shear_pressure_layer():
    """Shear is top minus bottom wind, for pressure-defined layers."""
    p = np.array([1000., 900., 800., 700., 600.])
    u, v = _winds(p)
    us, vs = bulk_shear(p * units.hPa, u * units.knot, v * units.knot,
                        bottom=900 * units.hPa, depth=200 * units.hPa)
    assert_almost_equal(us, 8 * units.knot, 6)
    assert_almost_equal(vs, 4 * units.knot, 6)


def test_supercell_composite_shear_limits():
    """Thompson et al. (2004): zero below 10 m/s, linear to 20 m/s, then capped."""
    shear = [9.99, 10., 15., 20., 25.] * units('m/s')
    result = supercell_composite([3000.] * 5 * units('J/kg'),
                                 [100.] * 5 * units('m^2/s^2'), shear)
    # CAPE term 3, SRH term 2
    assert_array_almost_equal(result, [0., 3., 4.5, 6., 6.], 6)


def test_supercell_composite_sign_units_and_missing():
    """Negative (left-moving) SRH stays negative, knots convert, NaN stays missing."""
    result = supercell_composite([3000., np.nan, 3000.] * units('J/kg'),
                                 [-100., 100., np.nan] * units('m^2/s^2'),
                                 [30., 30., 30.] * units.knot)
    # 30 kt = 15.4333 m/s
    assert_array_almost_equal(result, [-6 * 30 * 1852 / 3600 / 20, np.nan, np.nan], 6)


def test_sigtor_limits():
    """LCL term is clipped to 1000-2000 m; shear term is 0 below 12.5 and capped at 30 m/s."""
    lcl = [999., 1000., 1200., 2000., 2001.] * units.m
    result = significant_tornado([1500.] * 5 * units('J/kg'), lcl,
                                 [150.] * 5 * units('m^2/s^2'), [20.] * 5 * units('m/s'))
    assert_array_almost_equal(result, [1., 1., 0.8, 0., 0.], 6)
    shear = [12.49, 12.5, 24., 30., 31.] * units('m/s')
    result = significant_tornado([1500.] * 5 * units('J/kg'), [800.] * 5 * units.m,
                                 [150.] * 5 * units('m^2/s^2'), shear)
    assert_array_almost_equal(result, [0., 0.625, 1.2, 1.5, 1.5], 6)


def test_sigtor_sign_and_missing():
    """Negative SRH gives a negative value and each missing input stays missing."""
    base = np.array([[1500.] * 5, [1000.] * 5, [-300.] + [150.] * 4, [20.] * 5])
    for i in range(4):
        base[i, i + 1] = np.nan
    result = significant_tornado(base[0] * units('J/kg'), base[1] * units.m,
                                 base[2] * units('m^2/s^2'), base[3] * units('m/s'))
    assert_array_almost_equal(result, [-2.] + [np.nan] * 4, 6)


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 1, 0]])
def test_critical_angle_geometry(order):
    """Angle between 0-500 m shear and storm-relative inflow, with a nonzero surface wind."""
    p = np.array([1000., 942., 850.])[order] * units.hPa
    h = np.array([100., 600., 1600.])[order] * units.m
    u = np.array([4., 4., 20.])[order] * units('m/s')
    v = np.array([3., 13., 20.])[order] * units('m/s')
    # Shear points north; storm relative to surface wind is 30 degrees east of north
    ca = critical_angle(p, u, v, h, 9 * units('m/s'), (3 + 5 * np.sqrt(3)) * units('m/s'))
    assert_almost_equal(ca, 30 * units.degree, 4)
