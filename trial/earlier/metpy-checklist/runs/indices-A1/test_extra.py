"""Additional tests for the `indices` module, using hand-derived expected values."""

import numpy as np
import pytest
import xarray as xr

from metpy.calc import (bulk_shear, bunkers_storm_motion, corfidi_storm_motion, critical_angle,
                        mean_pressure_weighted, mixing_ratio, precipitable_water,
                        saturation_vapor_pressure, significant_tornado, supercell_composite,
                        weighted_continuous_average)
from metpy.constants import g, rho_l
from metpy.testing import assert_almost_equal, assert_array_almost_equal
from metpy.units import units


def _linear_profile():
    """Make a profile with pressure linear in height and u increasing with height."""
    height = np.arange(0, 6001, 500) * units.m
    pressure = (1000 - height.m / 12) * units.hPa
    u = (height.m / 200) * units('m/s')
    v = np.zeros(height.size) * units('m/s')
    return pressure, u, v, height


def test_precipitable_water_two_levels():
    """Test PW against a hand-computed single trapezoid."""
    p = [1000, 900] * units.hPa
    td = [20, 10] * units.degC
    w = mixing_ratio(saturation_vapor_pressure(td), p)
    truth = (0.5 * (w[0] + w[1]) * (100 * units.hPa) / (g * rho_l)).to('mm')
    assert_almost_equal(precipitable_water(p, td), truth, 8)


def test_precipitable_water_unsorted_input():
    """Test that PW does not depend on the order of the levels."""
    p = [1000, 900, 800, 700] * units.hPa
    td = [20, 14, 8, -2] * units.degC
    order = [2, 0, 3, 1]
    assert_almost_equal(precipitable_water(p[order], td[order]),
                        precipitable_water(p, td), 8)


def test_precipitable_water_layers_add():
    """Test that adjacent layers split at an observed level sum to the whole."""
    p = [1000, 900, 800, 700] * units.hPa
    td = [20, 14, 8, -2] * units.degC
    lower = precipitable_water(p, td, top=800 * units.hPa)
    upper = precipitable_water(p, td, bottom=800 * units.hPa)
    assert_almost_equal(lower + upper, precipitable_water(p, td), 8)


@pytest.mark.parametrize('kwargs', [{'top': 600 * units.hPa}, {'bottom': 1050 * units.hPa}])
def test_precipitable_water_outside_profile(kwargs):
    """Test errors for bounds beyond the other side of the profile."""
    p = [1000, 900, 800, 700] * units.hPa
    td = [20, 14, 8, -2] * units.degC
    with pytest.raises(ValueError, match='outside this range'):
        precipitable_water(p, td, **kwargs)


def test_mean_pressure_weighted_hand_value():
    """Test pressure weighting on two levels, with the default 100 hPa depth."""
    p = [1000, 900] * units.hPa
    a = [10, 20] * units('m/s')
    result, = mean_pressure_weighted(p, a)
    assert_almost_equal(result, (10 * 1000 + 20 * 900) / 1900 * units('m/s'), 8)


def test_weighted_continuous_average_linear():
    """Test that a variable linear in pressure averages to its midpoint value."""
    p = [1000, 950, 900, 800] * units.hPa
    a = p.m / 10 * units('m/s')
    result, = weighted_continuous_average(p, a, depth=200 * units.hPa)
    assert_almost_equal(result, 90 * units('m/s'), 8)


def test_bulk_shear_pressure_bounds():
    """Test bulk shear with a layer given in pressure."""
    p = [1000, 900, 800, 700] * units.hPa
    u = [1, 4, 9, 16] * units('m/s')
    v = [0, -2, -3, 5] * units('m/s')
    u_shr, v_shr = bulk_shear(p, u, v, bottom=900 * units.hPa, depth=200 * units.hPa)
    assert_almost_equal(u_shr, 12 * units('m/s'), 8)
    assert_almost_equal(v_shr, 7 * units('m/s'), 8)


def test_bunkers_straight_hodograph():
    """Test Bunkers motion for a unidirectional, linear shear profile."""
    right, left, mean = bunkers_storm_motion(*_linear_profile())
    assert_array_almost_equal(right, [15, -7.5] * units('m/s'), 8)
    assert_array_almost_equal(left, [15, 7.5] * units('m/s'), 8)
    assert_array_almost_equal(mean, [15, 0] * units('m/s'), 8)


def test_corfidi_specified_llj():
    """Test Corfidi vectors for a uniform wind and a given low-level jet."""
    p = [1000, 850, 700, 500, 300] * units.hPa
    u = np.full(5, 10) * units('m/s')
    v = np.full(5, 5) * units('m/s')
    up, down = corfidi_storm_motion(p, u, v, u_llj=3 * units('m/s'), v_llj=4 * units('m/s'))
    assert_array_almost_equal(up, [7, 1] * units('m/s'), 8)
    assert_array_almost_equal(down, [17, 6] * units('m/s'), 8)


def test_corfidi_llj_includes_850():
    """Test that the 850 hPa level counts as low level and stronger winds aloft do not."""
    p = [1000, 850, 700, 500, 300] * units.hPa
    u = [5, 20, 30, 40, 50] * units('m/s')
    v = np.zeros(5) * units('m/s')
    auto = corfidi_storm_motion(p, u, v)
    manual = corfidi_storm_motion(p, u, v, u_llj=20 * units('m/s'), v_llj=0 * units('m/s'))
    assert_array_almost_equal(auto[0], manual[0], 8)
    assert_array_almost_equal(auto[1], manual[1], 8)


def test_corfidi_profile_starting_above_850():
    """Test that the 550 hPa deep cloud layer starts at the first level if above 850 hPa."""
    p = [800, 700, 500, 250, 200] * units.hPa
    u = [10, 15, 25, 40, 45] * units('m/s')
    v = np.zeros(5) * units('m/s')
    cloud_u, _ = mean_pressure_weighted(p, u, v, bottom=800 * units.hPa,
                                        depth=550 * units.hPa)
    up, down = corfidi_storm_motion(p, u, v, u_llj=2 * units('m/s'), v_llj=0 * units('m/s'))
    assert_almost_equal(up[0], cloud_u - 2 * units('m/s'), 8)
    assert_almost_equal(down[0], 2 * cloud_u - 2 * units('m/s'), 8)


def test_supercell_composite_shear_limits():
    """Test the effective shear cutoff and cap at their boundaries."""
    shear = [9.99, 10, 15, 20, 25] * units('m/s')
    result = supercell_composite(np.full(5, 1000) * units('J/kg'),
                                 np.full(5, 50) * units('m^2/s^2'), shear)
    assert_array_almost_equal(result, [0, 0.5, 0.75, 1, 1], 8)


def test_supercell_composite_negative_helicity():
    """Test that left-moving (negative) helicity keeps its sign."""
    result = supercell_composite(2000 * units('J/kg'), -100 * units('m^2/s^2'),
                                 20 * units('m/s'))
    assert_almost_equal(result, -4, 8)


def test_sigtor_shear_limits():
    """Test the 6 km shear cutoff and cap at their boundaries."""
    shear = [12.4, 12.5, 30, 31] * units('m/s')
    result = significant_tornado(np.full(4, 1500) * units('J/kg'),
                                 np.full(4, 1000) * units.m,
                                 np.full(4, 150) * units('m^2/s^2'), shear)
    assert_array_almost_equal(result, [0, 0.625, 1.5, 1.5], 8)


def test_sigtor_xarray_keeps_coords():
    """Test that the result is wrapped like the CAPE input."""
    cape = xr.DataArray([1500., 3000.], dims=('x',), coords={'x': [3, 7]},
                        attrs={'units': 'J/kg'})
    result = significant_tornado(cape, [1000, 1500] * units.m,
                                 [150, 150] * units('m^2/s^2'), [20, 20] * units('m/s'))
    assert isinstance(result, xr.DataArray)
    assert_array_almost_equal(result.x, [3, 7])
    assert_array_almost_equal(result.data, [1, 1] * units.dimensionless, 8)


@pytest.mark.parametrize('storm, angle', [((0, 10), 90), ((10, 0), 0), ((-10, 0), 180),
                                          ((10, -10), 45)])
def test_critical_angle_geometry(storm, angle):
    """Test critical angle for simple geometries."""
    p = [1000, 940] * units.hPa
    h = [0, 500] * units.m
    u = [0, 10] * units('m/s')
    v = [0, 0] * units('m/s')
    result = critical_angle(p, u, v, h, storm[0] * units('m/s'), storm[1] * units('m/s'))
    assert_almost_equal(result, angle * units.degree, 5)


def test_critical_angle_ascending_pressure():
    """Test that a top-down profile gives the same angle."""
    p = [1000, 940, 880] * units.hPa
    h = [0, 500, 1000] * units.m
    u = [2, 8, 15] * units('m/s')
    v = [1, 9, 11] * units('m/s')
    storm = (5 * units('m/s'), -3 * units('m/s'))
    assert_almost_equal(critical_angle(p[::-1], u[::-1], v[::-1], h[::-1], *storm),
                        critical_angle(p, u, v, h, *storm), 8)
