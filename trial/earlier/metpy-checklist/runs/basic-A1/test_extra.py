"""Additional tests for the `basic` module."""

import numpy as np
import pytest
import xarray as xr

from metpy.calc import (altimeter_to_sea_level_pressure, altimeter_to_station_pressure,
                        apparent_temperature, coriolis_parameter, heat_index,
                        height_to_pressure_std, sigma_to_pressure, smooth_circular,
                        smooth_gaussian, smooth_n_point, smooth_rectangular, smooth_window,
                        wind_components, wind_direction, windchill, zoom_xarray)
from metpy.testing import assert_almost_equal, assert_array_almost_equal, assert_array_equal
from metpy.units import units


def test_direction_cardinal_points_both_conventions():
    """Test exact cardinal directions, including due north as 360 rather than 0."""
    u = np.array([0., -1., 0., 1.]) * units('m/s')
    v = np.array([-1., 0., 1., 0.]) * units('m/s')
    assert_array_almost_equal(wind_direction(u, v), [360, 90, 180, 270] * units.deg)
    assert_array_almost_equal(wind_direction(u, v, convention='to'),
                              [180, 270, 360, 90] * units.deg)


def test_components_large_angle_warns():
    """Test that directions over 4 pi radians warn about units."""
    with pytest.warns(UserWarning, match='Ensure proper units'):
        wind_components(1 * units('m/s'), 13 * units.radians)


def test_windchill_threshold_masking():
    """Test that 10 degC is defined but a 3 mph wind is not."""
    temp = np.array([10., 10.1, 0., 0.]) * units.degC
    speed = np.array([10., 10., 3., 3.1]) * units.mph
    assert_array_equal(windchill(temp, speed).mask, [False, True, True, False])


def test_windchill_unmasked_formula():
    """Test the unmasked value against the published metric formula."""
    result = windchill(20 * units.degC, 10 * units('km/hr'), mask_undefined=False)
    factor = 10**0.16
    expected = 13.12 + 0.6215 * 20 - 11.37 * factor + 0.3965 * 20 * factor
    assert_almost_equal(result, expected * units.degC, 6)


def test_heat_index_cold_returns_temperature():
    """Test that at or below 40 degF the temperature is returned."""
    temp = [-10., 40.] * units.degF
    result = heat_index(temp, [50., 90.] * units.percent, mask_undefined=False)
    assert_array_almost_equal(result, temp, 6)


def test_heat_index_low_humidity_adjustment():
    """Test the dry adjustment at 95 degF and 10 percent humidity."""
    t, r = 95., 10.
    regression = (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r
                  - 6.83783e-3 * t**2 - 5.481717e-2 * r**2 + 1.22874e-3 * t**2 * r
                  + 8.5282e-4 * t * r**2 - 1.99e-6 * t**2 * r**2)
    expected = regression - (13 - r) / 4
    assert_almost_equal(heat_index(t * units.degF, r * units.percent),
                        [expected] * units.degF, 3)


def test_apparent_temperature_face_level_winds():
    """Test that face level winds are passed on to the wind chill."""
    temp, rh, speed = 0 * units.degC, 50 * units.percent, 10 * units.mph
    result = apparent_temperature(temp, rh, speed, face_level_winds=True)
    assert_almost_equal(result, windchill(temp, 15 * units.mph), 6)


def test_height_to_pressure_std_tropopause():
    """Test the standard atmosphere at sea level and 11 km."""
    result = height_to_pressure_std([0., 11.] * units.km)
    assert_array_almost_equal(result, [1013.25, 226.32] * units.hPa, 0)


def test_coriolis_known_latitudes():
    """Test sign and magnitude of the Coriolis parameter."""
    result = coriolis_parameter([-90., 0., 30.] * units.deg)
    assert_array_almost_equal(result, np.array([-1.45842e-4, 0, 7.2921e-5]) / units.s, 8)


@pytest.mark.parametrize('sigma', [-0.1, 1.1])
def test_sigma_out_of_bounds(sigma):
    """Test that sigma outside of [0, 1] is rejected."""
    with pytest.raises(ValueError, match='Sigma values'):
        sigma_to_pressure(sigma * units.dimensionless, 1000 * units.hPa, 10 * units.hPa)


@pytest.mark.parametrize('sfc, top', [(-1, 10), (1000, -1)])
def test_sigma_negative_pressure(sfc, top):
    """Test that negative surface or top pressure is rejected."""
    with pytest.raises(ValueError, match='non-negative'):
        sigma_to_pressure(0.5 * units.dimensionless, sfc * units.hPa, top * units.hPa)


def test_smooth_gaussian_masked_keeps_mask():
    """Test that masked input keeps its mask and is not modified."""
    data = np.ma.array(np.arange(25.).reshape(5, 5), mask=np.eye(5, dtype=bool))
    original = data.data.copy()
    result = smooth_gaussian(data, 3)
    assert_array_equal(result.mask, data.mask)
    assert_array_equal(data.data, original)


def test_smooth_window_normalization():
    """Test normalized and raw weights and that the input is not modified."""
    data = np.ones((5, 5))
    data[2, 2] = 10.
    window = np.ones((3, 3))
    normalized = smooth_window(data, window)
    raw = smooth_window(data, window, normalize_weights=False)
    assert_almost_equal(normalized[2, 2], 2., 10)
    assert_almost_equal(raw[2, 2], 18., 10)
    assert normalized[0, 0] == 1.
    assert data[2, 2] == 10.


def test_smooth_rectangular_asymmetric_passes():
    """Test a 1x3 window applied twice acts only along the last axis."""
    data = np.zeros((3, 7))
    data[1, 3] = 9.
    result = smooth_rectangular(data, (1, 3), passes=2)
    expected = np.zeros((3, 7))
    expected[1, 1:6] = [1, 2, 3, 2, 1]
    # The first and last columns are never updated
    assert_array_almost_equal(result, expected, 10)


def test_smooth_circular_radius_one():
    """Test that a radius of one uses the five point plus shape."""
    data = np.zeros((5, 5))
    data[2, 2] = 5.
    expected = np.zeros((5, 5))
    expected[2, 1:4] = 1.
    expected[1:4, 2] = 1.
    assert_array_almost_equal(smooth_circular(data, 1), expected, 10)


def test_smooth_n_point_nine_weights():
    """Test the individual nine point weights."""
    data = np.zeros((5, 5))
    data[2, 2] = 16.
    expected = np.zeros((5, 5))
    expected[1:4, 1:4] = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
    assert_array_almost_equal(smooth_n_point(data, 9), expected, 10)


def test_zoom_xarray_per_axis_factors():
    """Test per-dimension zoom with units, attributes and a missing coordinate."""
    data = xr.DataArray(np.arange(12.).reshape(3, 4), dims=('y', 'x'),
                        coords={'x': [0., 1., 2., 3.]},
                        attrs={'units': 'K', 'long_name': 'temp'})
    result = zoom_xarray(data, (1, 2), order=1)
    assert result.shape == (3, 8)
    assert_array_almost_equal(result.x.values, np.linspace(0, 3, 8), 10)
    assert 'y' not in result.coords
    assert result.attrs['long_name'] == 'temp'
    assert result.metpy.units == units.kelvin


def test_altimeter_at_sea_level():
    """Test that at zero height only the 0.3 hPa offset is applied."""
    result = altimeter_to_station_pressure(1000 * units.hPa, 0 * units.m)
    assert_almost_equal(result, 1000.3 * units.hPa, 6)


def test_altimeter_to_sea_level_hypsometric():
    """Test the reduction to sea level against the hypsometric relation."""
    alt, height = 1000 * units.hPa, 500 * units.m
    station = altimeter_to_station_pressure(alt, height)
    result = altimeter_to_sea_level_pressure(alt, height, 15 * units.degC)
    expected = station.m * np.exp(9.80665 * 500 / (287.05 * 288.15))
    assert_almost_equal(result, expected * units.hPa, 1)
