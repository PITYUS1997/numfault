# Copyright (c) 2026 MetPy Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
"""Additional tests for the `indices` module."""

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


def _profile():
    """Return a simple veering wind profile."""
    pressure = np.array([1000., 925., 850., 700., 500., 400., 300., 250.]) * units.hPa
    height = np.array([100., 750., 1500., 3100., 5700., 7200., 9200., 10400.]) * units.m
    u = np.array([0., 3., 6., 10., 18., 22., 30., 33.]) * units('m/s')
    v = np.array([8., 10., 11., 9., 6., 5., 4., 3.]) * units('m/s')
    return pressure, u, v, height


def test_precipitable_water_two_levels():
    """PW of a two-level layer equals the hand-computed trapezoid."""
    pressure = [1000, 900] * units.hPa
    dewpoint = [20, 10] * units.degC
    w = mixing_ratio(saturation_vapor_pressure(dewpoint), pressure)
    expected = (w[0] + w[1]) / 2 * (100 * units.hPa) / (g * rho_l)
    assert_almost_equal(precipitable_water(pressure, dewpoint), expected.to('mm'), 6)


def test_precipitable_water_order_independent_and_additive():
    """PW ignores level order, and adjacent layers sum to the whole column."""
    pressure = [1000, 900, 800, 700, 600] * units.hPa
    dewpoint = [20, 14, 8, -2, -12] * units.degC
    total = precipitable_water(pressure, dewpoint)
    assert_almost_equal(precipitable_water(pressure[::-1], dewpoint[::-1]), total, 8)
    lower = precipitable_water(pressure, dewpoint, top=800 * units.hPa)
    upper = precipitable_water(pressure, dewpoint, bottom=800 * units.hPa)
    assert_almost_equal(lower + upper, total, 8)


@pytest.mark.parametrize('kwargs', [{'bottom': 1100 * units.hPa}, {'top': 500 * units.hPa}])
def test_precipitable_water_bounds_outside_both_sides(kwargs):
    """Bounds beyond either end of the profile raise."""
    with pytest.raises(ValueError, match='outside this range'):
        precipitable_water([1000, 900, 800] * units.hPa, [20, 10, 0] * units.degC, **kwargs)


def test_averages_of_constant_field():
    """A constant averages to itself (unweighted and pressure weighted)."""
    pressure = [1000, 900, 800, 700] * units.hPa
    field = [5, 5, 5, 5] * units('m/s')
    for func in (weighted_continuous_average, mean_pressure_weighted):
        result, = func(pressure, field, depth=300 * units.hPa)
        assert_almost_equal(result, 5 * units('m/s'), 8)


def test_averages_of_linear_in_pressure_field():
    """Check both averages against analytic values for a field linear in pressure."""
    pressure = np.linspace(1000, 600, 401) * units.hPa
    field = pressure.m * units('m/s')
    plain, = weighted_continuous_average(pressure, field, depth=400 * units.hPa)
    weighted, = mean_pressure_weighted(pressure, field, depth=400 * units.hPa)
    assert_almost_equal(plain, 800 * units('m/s'), 6)
    # integral(p^2) / integral(p)
    expected = (2 / 3) * (1000**3 - 600**3) / (1000**2 - 600**2)
    assert_almost_equal(weighted, expected * units('m/s'), 3)


def test_bulk_shear_pressure_coordinates():
    """Shear over a pressure layer is the top wind minus the bottom wind."""
    pressure, u, v, _ = _profile()
    u_shr, v_shr = bulk_shear(pressure, u, v, bottom=850 * units.hPa, depth=350 * units.hPa)
    assert_almost_equal(u_shr, 12 * units('m/s'), 8)
    assert_almost_equal(v_shr, -5 * units('m/s'), 8)


def test_bunkers_deviation_geometry():
    """Right and left movers sit 7.5 m/s either side of the mean, normal to the shear."""
    pressure, u, v, height = _profile()
    right, left, mean = bunkers_storm_motion(pressure, u, v, height)
    deviation = right - mean
    assert_array_almost_equal(mean - left, deviation, 8)
    assert_almost_equal(np.hypot(*deviation), 7.5 * units('m/s'), 8)

    tail = weighted_continuous_average(pressure, u, v, height=height, depth=500 * units.m)
    head = weighted_continuous_average(pressure, u, v, height=height, depth=500 * units.m,
                                       bottom=height[0] + 5500 * units.m)
    shear_u, shear_v = head[0] - tail[0], head[1] - tail[1]
    dot = deviation[0] * shear_u + deviation[1] * shear_v
    assert_almost_equal(dot, 0 * units('m^2/s^2'), 8)
    # Right of the shear vector
    assert (shear_u * deviation[1] - shear_v * deviation[0]).m < 0


def test_bunkers_galilean_invariance():
    """Adding a constant wind shifts all three motions by that wind."""
    pressure, u, v, height = _profile()
    base = bunkers_storm_motion(pressure, u, v, height)
    shifted = bunkers_storm_motion(pressure, u + 4 * units('m/s'), v - 3 * units('m/s'),
                                   height)
    for before, after in zip(base, shifted):
        assert_array_almost_equal(after - before, [4, -3] * units('m/s'), 8)


def test_corfidi_specified_llj_vectors():
    """Upwind and downwind vectors follow from the cloud-layer mean and the given jet."""
    pressure, u, v, _ = _profile()
    u_llj, v_llj = 2 * units('m/s'), 15 * units('m/s')
    upwind, downwind = corfidi_storm_motion(pressure, u, v, u_llj=u_llj, v_llj=v_llj)
    cloud = units.Quantity.from_list(mean_pressure_weighted(
        pressure, u, v, bottom=850 * units.hPa, depth=550 * units.hPa))
    llj = units.Quantity.from_list((u_llj, v_llj))
    assert_array_almost_equal(upwind, cloud - llj, 8)
    assert_array_almost_equal(downwind, 2 * cloud - llj, 8)


def test_corfidi_automatic_llj_is_strongest_low_level_wind():
    """The automatic jet is the fastest wind at or below the 850 hPa level."""
    pressure, u, v, _ = _profile()
    automatic = corfidi_storm_motion(pressure, u, v)
    manual = corfidi_storm_motion(pressure, u, v, u_llj=u[2], v_llj=v[2])
    for auto, expected in zip(automatic, manual):
        assert_array_almost_equal(auto, expected, 8)


def test_corfidi_cloud_layer_starting_above_850():
    """With data only above 850 hPa the cloud layer starts at the first level."""
    pressure, u, v, _ = _profile()
    pressure, u, v = pressure[3:6], u[3:6], v[3:6]  # 700 to 400 hPa
    zero = 0 * units('m/s')
    upwind, _ = corfidi_storm_motion(pressure, u, v, u_llj=zero, v_llj=zero)
    cloud = units.Quantity.from_list(mean_pressure_weighted(
        pressure, u, v, bottom=700 * units.hPa, depth=300 * units.hPa))
    assert_array_almost_equal(upwind, cloud, 8)


@pytest.mark.parametrize('shear, factor', [(9.99, 0), (10, 0.5), (15, 0.75), (20, 1),
                                           (40, 1)])
def test_supercell_composite_shear_thresholds(shear, factor):
    """The shear term is zero below 10 m/s and capped above 20 m/s."""
    result = supercell_composite(2000 * units('J/kg'), 100 * units('m^2/s^2'),
                                 shear * units('m/s'))
    assert_almost_equal(result, 4 * factor, 8)


def test_supercell_composite_negative_helicity_and_inputs_unchanged():
    """Left-moving (negative) helicity keeps its sign and the shear input is not modified."""
    shear = [5., 30.] * units('m/s')
    result = supercell_composite([1000., 1000.] * units('J/kg'),
                                 [-50., -50.] * units('m^2/s^2'), shear)
    assert_array_almost_equal(result, [0, -1], 8)
    assert_array_almost_equal(shear, [5., 30.] * units('m/s'), 8)


@pytest.mark.parametrize('lcl, shear, expected', [
    (1000, 20, 1), (500, 20, 1), (1750, 20, 0.25), (2000, 20, 0),
    (1000, 12.4, 0), (1000, 12.5, 0.625), (1000, 30, 1.5), (1000, 45, 1.5)])
def test_sigtor_thresholds(lcl, shear, expected):
    """Check the LCL and shear limits of the significant tornado parameter."""
    result = significant_tornado(1500 * units('J/kg'), lcl * units.m,
                                 150 * units('m^2/s^2'), shear * units('m/s'))
    assert_almost_equal(result, expected, 8)


def test_sigtor_xarray_wrapping():
    """Output is wrapped like the CAPE input."""
    cape = xr.DataArray([1500., 3000.], coords={'x': [1, 2]}, dims='x',
                        attrs={'units': 'J/kg'})
    result = significant_tornado(cape, [1000, 1000] * units.m,
                                 [150, 150] * units('m^2/s^2'), [20, 20] * units('m/s'))
    assert isinstance(result, xr.DataArray)
    assert result.dims == ('x',)
    assert_array_almost_equal(result.data, [1, 2], 8)


@pytest.mark.parametrize('storm, angle', [((0, 10), 0), ((10, 0), 90), ((-10, 0), 90),
                                          ((0, -10), 180)])
def test_critical_angle_known_geometry(storm, angle):
    """With northward shear the angle follows directly from the storm motion."""
    pressure = [1000, 950, 900] * units.hPa
    height = [0, 500, 1000] * units.m
    u = [0, 0, 0] * units('m/s')
    v = [0, 10, 20] * units('m/s')
    result = critical_angle(pressure, u, v, height, storm[0] * units('m/s'),
                            storm[1] * units('m/s'))
    assert_almost_equal(result, angle * units.degree, 5)


def test_critical_angle_increasing_pressure_order():
    """A top-down sounding gives the same angle as a bottom-up one."""
    pressure, u, v, height = _profile()
    storm = 7 * units('m/s'), 2 * units('m/s')
    expected = critical_angle(pressure, u, v, height, *storm)
    result = critical_angle(pressure[::-1], u[::-1], v[::-1], height[::-1], *storm)
    assert_almost_equal(result, expected, 8)
