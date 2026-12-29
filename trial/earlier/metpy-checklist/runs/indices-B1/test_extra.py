"""Science checks for `metpy.calc.indices`."""

import numpy as np
import pytest

from metpy.calc import (bulk_shear, bunkers_storm_motion, corfidi_storm_motion, critical_angle,
                        mean_pressure_weighted, precipitable_water, significant_tornado,
                        supercell_composite, weighted_continuous_average)
from metpy.testing import assert_almost_equal, assert_array_almost_equal
from metpy.units import units


def _pw_by_hand(p_hpa, td_c):
    """Integrate PW in mm by hand, independent of the package formulas."""
    p = np.array(p_hpa, dtype=float)
    td = np.array(td_c, dtype=float)
    # Bolton (1980) saturation vapor pressure (hPa); w = 0.622 e / (p - e)
    e = 6.112 * np.exp(17.67 * td / (td + 243.5))
    w = 0.622 * e / (p - e)
    # PW = 1 / (rho_l g) * integral(w dp); kg m^-2 of water equals mm
    total = np.sum((w[1:] + w[:-1]) / 2 * (p[:-1] - p[1:]) * 100)
    return total / 9.80665 / 1000 * 1000


def test_precipitable_water_layer_and_order():
    """PW of chosen layers matches a hand integration, in any level order."""
    p = [1000, 900, 800, 700]
    td = [22, 16, 9, 1]
    order = [2, 0, 3, 1]
    pres = np.array(p)[order] * units.hPa
    dewp = np.array(td)[order] * units.degC

    full = precipitable_water(pres, dewp)
    assert full.units == units.mm
    assert full.m == pytest.approx(_pw_by_hand(p, td), rel=0.01)

    inner = precipitable_water(pres, dewp, bottom=900 * units.hPa, top=800 * units.hPa)
    assert inner.m == pytest.approx(_pw_by_hand(p[1:3], td[1:3]), rel=0.01)


def test_precipitable_water_missing_levels():
    """A level missing either value is skipped, not counted as zero."""
    pres = [1000, 900, np.nan, 700] * units.hPa
    dewp = [22, np.nan, 9, 1] * units.degC
    pw = precipitable_water(pres, dewp)
    assert pw.m == pytest.approx(_pw_by_hand([1000, 700], [22, 1]), rel=0.01)


def test_precipitable_water_bounds_outside():
    """Bounds beyond either end of the profile raise."""
    pres = [1000, 900, 800] * units.hPa
    dewp = [20, 15, 10] * units.degC
    for kwargs in ({'top': 799 * units.hPa}, {'top': 1001 * units.hPa},
                   {'bottom': 1001 * units.hPa}, {'bottom': 799 * units.hPa}):
        with pytest.raises(ValueError, match='outside'):
            precipitable_water(pres, dewp, **kwargs)


def test_layer_means_of_linear_profile():
    """Both means match the analytic integrals for a field linear in pressure."""
    p = np.arange(1000., 499., -5.)
    field = (2 + 0.03 * p) * units('m/s')
    pres = p * units.hPa
    kwargs = {'bottom': 900 * units.hPa, 'depth': 300 * units.hPa}

    # integral(A dp) / integral(dp) is the value at mid-pressure
    wca, = weighted_continuous_average(pres, field, **kwargs)
    assert_almost_equal(wca, (2 + 0.03 * 750) * units('m/s'), 6)

    # integral(A p dp) / integral(p dp)
    expected = 2 + 0.03 * (2 / 3) * (900**3 - 600**3) / (900**2 - 600**2)
    mpw, = mean_pressure_weighted(pres, field, **kwargs)
    assert_almost_equal(mpw, expected * units('m/s'), 3)


def _straight_hodograph():
    """Westerly shear of 5 m/s per km, constant southerly 4 m/s, surface at 300 m."""
    agl = np.arange(0., 7001., 500.)
    pres = (1000 - 0.075 * agl) * units.hPa
    u = (0.005 * agl) * units('m/s')
    v = np.full(agl.shape, 4.) * units('m/s')
    return pres, u, v, (agl + 300) * units.m


def test_bunkers_straight_hodograph():
    """Right mover deviates 7.5 m/s to the right of the shear, left mover to the left."""
    # Bunkers et al. (2000); 0-6 km mean of u is 0.005 * 3000 = 15 m/s
    right, left, mean = bunkers_storm_motion(*_straight_hodograph())
    assert_array_almost_equal(mean, [15, 4] * units('m/s'), 5)
    assert_array_almost_equal(right, [15, -3.5] * units('m/s'), 5)
    assert_array_almost_equal(left, [15, 11.5] * units('m/s'), 5)


def test_bunkers_knots_and_missing_height():
    """Deviation is 7.5 m/s whatever the wind units; a missing level is dropped."""
    pres, u, v, height = _straight_hodograph()
    height = height.copy()
    height[4] = np.nan * units.m
    right, left, _ = bunkers_storm_motion(pres, u.to('knots'), v.to('knots'), height)
    assert_array_almost_equal(right.to('m/s'), [15, -3.5] * units('m/s'), 4)
    assert_array_almost_equal(left.to('m/s'), [15, 11.5] * units('m/s'), 4)


def test_corfidi_uniform_cloud_layer():
    """LLJ is the fastest wind at or below 850 hPa; vectors follow Corfidi (2003)."""
    pres = [1000, 925, 850, 700, 500, 300, 200] * units.hPa
    # The jet sits exactly at 850 hPa; cloud layer winds above are uniform
    u = [1, 2, 20, 20, 20, 20, 90] * units('m/s')
    v = [3, 5, 10, 10, 10, 10, 90] * units('m/s')
    up, down = corfidi_storm_motion(pres, u, v)
    # cloud mean (20, 10), LLJ (20, 10)
    assert_array_almost_equal(up, [0, 0] * units('m/s'), 5)
    assert_array_almost_equal(down, [20, 10] * units('m/s'), 5)

    up, down = corfidi_storm_motion(pres, u, v, u_llj=-3 * units('m/s'),
                                    v_llj=8 * units('m/s'))
    assert_array_almost_equal(up, [23, 2] * units('m/s'), 5)
    assert_array_almost_equal(down, [43, 12] * units('m/s'), 5)


def test_corfidi_elevated_base_with_llj():
    """A profile starting above 850 hPa uses its first level as the cloud base."""
    pres = [800, 600, 400] * units.hPa
    u = [10, 10, 10] * units('m/s')
    v = [-4, -4, -4] * units('m/s')
    up, down = corfidi_storm_motion(pres, u, v, u_llj=2 * units('m/s'),
                                    v_llj=1 * units('m/s'))
    assert_array_almost_equal(up, [8, -5] * units('m/s'), 5)
    assert_array_almost_equal(down, [18, -9] * units('m/s'), 5)


def test_bulk_shear_direction():
    """Shear is top minus bottom."""
    pres, u, v, height = _straight_hodograph()
    du, dv = bulk_shear(pres, u, v, height=height, depth=3000 * units.m)
    assert_almost_equal(du, 15 * units('m/s'), 6)
    assert_almost_equal(dv, 0 * units('m/s'), 6)


def test_supercell_shear_limits():
    """Shear term is zero below 10 m/s, linear to 20 m/s, then capped at one."""
    shear = [9.9, 10, 10.1, 19.9, 20, 25] * units('m/s')
    result = supercell_composite(np.full(6, 3000) * units('J/kg'),
                                 np.full(6, 100) * units('m^2/s^2'), shear)
    # Thompson et al. (2004): (3000/1000) * (100/50) * term
    assert_array_almost_equal(result, 6 * np.array([0, 0.5, 0.505, 0.995, 1, 1]), 6)


def test_supercell_missing_and_sign():
    """Missing inputs stay missing and negative helicity gives a negative value."""
    result = supercell_composite([np.nan, 2000, 2000, 2000] * units('J/kg'),
                                 [100, np.nan, 100, -100] * units('m^2/s^2'),
                                 [20, 20, np.nan, 20] * units('m/s'))
    assert_array_almost_equal(result, [np.nan, np.nan, np.nan, -4], 6)


def test_sigtor_limits():
    """LCL and shear terms at and around each limit."""
    lcl = [900, 1000, 1100, 1900, 2000, 2100] * units.m
    result = significant_tornado(np.full(6, 1500) * units('J/kg'), lcl,
                                 np.full(6, 150) * units('m^2/s^2'),
                                 np.full(6, 20) * units('m/s'))
    assert_array_almost_equal(result, [1, 1, 0.9, 0.1, 0, 0], 6)

    shear = [12.4, 12.5, 12.6, 29.9, 30, 31] * units('m/s')
    result = significant_tornado(np.full(6, 1500) * units('J/kg'), np.full(6, 800) * units.m,
                                 np.full(6, 150) * units('m^2/s^2'), shear)
    assert_array_almost_equal(result, [0, 0.625, 0.63, 1.495, 1.5, 1.5], 6)


def test_sigtor_missing():
    """A NaN in any input gives NaN only for that element."""
    nan = np.nan
    result = significant_tornado([nan, 1500, 1500, 1500, 1500] * units('J/kg'),
                                 [800, nan, 800, 800, 800] * units.m,
                                 [150, 150, nan, 150, 150] * units('m^2/s^2'),
                                 [20, 20, 20, nan, 20] * units('m/s'))
    assert_array_almost_equal(result, [nan, nan, nan, nan, 1], 6)


@pytest.mark.parametrize('order', [slice(None), slice(None, None, -1)])
def test_critical_angle_geometry(order):
    """Angle between surface inflow and 0-500 m shear, for either profile direction."""
    pres = np.array([1000, 942, 887])[order] * units.hPa
    height = np.array([100, 600, 1100])[order] * units.m
    u = np.array([3, 13, 30])[order] * units('m/s')
    v = np.array([2, 2, 25])[order] * units('m/s')
    # Shear points east; storm minus surface wind is at 60 degrees from east
    angle = critical_angle(pres, u, v, height, 8 * units('m/s'),
                           (2 + 5 * np.sqrt(3)) * units('m/s'))
    assert_almost_equal(angle, 60 * units.degree, 5)
