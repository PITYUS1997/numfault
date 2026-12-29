# Copyright (c) 2026 MetPy Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
"""Additional tests for the `basic` module."""

import warnings

import numpy as np
import pytest
import xarray as xr

from metpy.calc import (add_height_to_pressure, add_pressure_to_height,
                        altimeter_to_station_pressure, apparent_temperature,
                        coriolis_parameter, geopotential_to_height, heat_index,
                        height_to_geopotential, height_to_pressure_std,
                        pressure_to_height_std, sigma_to_pressure, smooth_circular,
                        smooth_gaussian, smooth_n_point, smooth_rectangular, smooth_window,
                        wind_components, wind_direction, windchill, zoom_xarray)
from metpy.testing import assert_almost_equal, assert_array_almost_equal, assert_array_equal
from metpy.units import units


def _rothfusz(t, r):
    """Evaluate the published NWS regression (deg F, percent)."""
    return (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r
            - 6.83783e-3 * t**2 - 5.481717e-2 * r**2 + 1.22874e-3 * t**2 * r
            + 8.5282e-4 * t * r**2 - 1.99e-6 * t**2 * r**2)


def test_heat_index_low_humidity_adjustment():
    """Test the dry-air correction against the NWS formula."""
    hi = heat_index(100 * units.degF, 10 * units.percent)
    expected = _rothfusz(100, 10) - (13 - 10) / 4 * np.sqrt((17 - 5) / 17)
    assert_almost_equal(hi, [expected] * units.degF, 4)


def test_heat_index_high_humidity_adjustment():
    """Test the humid-air correction against the NWS formula."""
    hi = heat_index(82 * units.degF, 95 * units.percent)
    expected = _rothfusz(82, 95) + (95 - 85) / 10 * (87 - 82) / 5
    assert_almost_equal(hi, [expected] * units.degF, 4)


def test_heat_index_simple_formula_and_cold_branches():
    """Test the simple formula below the regression range and pass-through when cold."""
    hi = heat_index([30, 70] * units.degF, [50, 50] * units.percent, mask_undefined=False)
    simple = 0.5 * (70 + 61 + (70 - 68) * 1.2 + 50 * 0.094)
    assert_array_almost_equal(hi, [30, simple] * units.degF, 4)


def test_windchill_threshold_boundaries():
    """Test masking exactly at and just inside the wind chill limits."""
    temp = units.Quantity([10., 10.01, 0., 0.], 'degC')
    speed = units.Quantity([10., 10., 3., 3.01], 'mph')
    wc = windchill(temp, speed)
    assert_array_equal(wc.mask, [False, True, True, False])


def test_windchill_face_level_does_not_modify_speed():
    """Test that the face level correction leaves the input alone and equals 1.5x wind."""
    temp = units.Quantity([0., 10.], 'degF')
    speed = units.Quantity(np.array([10., 20.]), 'mph')
    result = windchill(temp, speed, face_level_winds=True)
    assert_array_equal(speed.m, [10., 20.])
    assert_array_almost_equal(result, windchill(temp, 1.5 * speed), 6)


def test_apparent_temperature_face_level_and_unmasked_fill():
    """Test face level winds are forwarded and undefined points keep the temperature."""
    temp = units.Quantity([20., 65.], 'degF')
    rh = units.Quantity([50., 50.], 'percent')
    speed = units.Quantity([10., 10.], 'mph')
    result = apparent_temperature(temp, rh, speed, face_level_winds=True,
                                  mask_undefined=False)
    chill = 35.74 + 0.6215 * 20 - 35.75 * 15**0.16 + 0.4275 * 20 * 15**0.16
    assert_array_almost_equal(result, [chill, 65.] * units.degF, 1)


def test_wind_direction_calm_oceanographic_and_input_unchanged():
    """Test calm wind under the 'to' convention without altering the inputs."""
    u = np.array([0., -1.]) * units('m/s')
    v = np.array([0., 0.]) * units('m/s')
    direction = wind_direction(u, v, convention='to')
    assert_array_almost_equal(direction, [0., 270.] * units.deg, 6)
    assert_array_equal(u.m, [0., -1.])
    assert_array_equal(v.m, [0., 0.])


def test_radian_input_warning_limits():
    """Test that inputs at the radian limits do not warn but larger ones do."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        wind_components(1 * units('m/s'), 4 * np.pi)
        coriolis_parameter(np.pi / 2)
    with pytest.warns(UserWarning):
        coriolis_parameter(1.6)


@pytest.mark.parametrize('sigma', [-0.01, 1.01])
def test_sigma_to_pressure_out_of_bounds(sigma):
    """Test that sigma outside of [0, 1] is rejected."""
    with pytest.raises(ValueError, match='Sigma values'):
        sigma_to_pressure(np.array([0.5, sigma]), 1000 * units.hPa, 10 * units.hPa)


@pytest.mark.parametrize('sfc, top', [(-1, 10), (1000, -1)])
def test_sigma_to_pressure_negative_pressure(sfc, top):
    """Test that negative pressures are rejected."""
    with pytest.raises(ValueError, match='non-negative'):
        sigma_to_pressure(0.5, sfc * units.hPa, top * units.hPa)


def test_standard_atmosphere_reference_and_roundtrip():
    """Test the sea level reference point and inversion of the standard atmosphere."""
    assert_almost_equal(height_to_pressure_std(0 * units.m), 1013.25 * units.hPa, 6)
    assert_almost_equal(pressure_to_height_std(1013.25 * units.hPa), 0 * units.m, 6)
    heights = np.array([-200., 1500., 9000.]) * units.m
    result = pressure_to_height_std(height_to_pressure_std(heights))
    assert_array_almost_equal(result, heights, 4)


def test_add_height_and_pressure_are_consistent():
    """Test that rising by a height and by the matching pressure drop agree."""
    start = 500 * units.m
    pressure = height_to_pressure_std(start)
    upper = add_height_to_pressure(pressure, 1000 * units.m)
    assert_almost_equal(add_pressure_to_height(start, pressure - upper), 1500 * units.m, 4)


def test_geopotential_roundtrip_below_sea_level():
    """Test geopotential conversions invert each other, including negative heights."""
    heights = np.array([-400., 0., 30000.]) * units.m
    result = geopotential_to_height(height_to_geopotential(heights))
    assert_array_almost_equal(result, heights, 5)


def test_altimeter_at_sea_level_is_unchanged():
    """Test that station pressure at zero elevation only gains the 0.3 hPa offset."""
    result = altimeter_to_station_pressure(1000 * units.hPa, 0 * units.m)
    assert_almost_equal(result, 1000.3 * units.hPa, 6)


def test_smooth_window_passes_and_input_unchanged():
    """Test repeated passes equal repeated calls and the input is not overwritten."""
    data = np.array([0., 0., 9., 0., 0.])
    result = smooth_window(data, np.ones(3), passes=2)
    assert_array_almost_equal(result, [0., 2., 3., 2., 0.])
    assert_array_equal(data, [0., 0., 9., 0., 0.])


def test_smooth_window_nan_propagation():
    """Test that NaN spreads only to points whose window includes it."""
    data = np.arange(7.)
    data[1] = np.nan
    result = smooth_rectangular(data, 3)
    assert_array_equal(np.isnan(result), [False, True, True, False, False, False, False])


def test_smooth_circular_and_n_point_weights():
    """Test the window shapes through the response to a single spike."""
    data = np.zeros((5, 5))
    data[2, 2] = 40.
    cross = np.zeros((5, 5))
    cross[1:4, 2] = cross[2, 1:4] = 8.
    assert_array_almost_equal(smooth_circular(data, 1), cross)
    expected = np.zeros((5, 5))
    expected[1:4, 2] = expected[2, 1:4] = 5.
    expected[2, 2] = 20.
    assert_array_almost_equal(smooth_n_point(data), expected)


def test_smooth_gaussian_minimum_degree_and_leading_axis():
    """Test small n is raised to 2 and leading dimensions are not mixed."""
    data = np.zeros((2, 5, 5))
    data[0, 2, 2] = 1.
    result = smooth_gaussian(data, 0)
    assert_array_almost_equal(result, smooth_gaussian(data, 2))
    assert_array_equal(result[1], np.zeros((5, 5)))
    assert result[0, 2, 2] < 1


def test_zoom_xarray_per_axis_factors_without_coords():
    """Test per-axis zoom factors on a DataArray lacking coordinates."""
    data = xr.DataArray(np.full((3, 4), 7.), dims=('y', 'x'), attrs={'units': 'K'})
    result = zoom_xarray(data, (2, 3), order=1, mode='nearest')
    assert result.shape == (6, 12)
    assert not result.coords
    assert result.attrs['units'] == 'K'
    np.testing.assert_allclose(result.values, 7.)
