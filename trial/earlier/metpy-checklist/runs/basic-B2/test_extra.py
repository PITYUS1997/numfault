"""Science checks for `metpy.calc.basic`."""
import warnings

import numpy as np
import pytest
import xarray as xr

from metpy.calc import (add_height_to_pressure, add_pressure_to_height,
                        altimeter_to_sea_level_pressure, altimeter_to_station_pressure,
                        apparent_temperature, coriolis_parameter, geopotential_to_height,
                        heat_index, height_to_geopotential, height_to_pressure_std,
                        pressure_to_height_std, sigma_to_pressure, smooth_circular,
                        smooth_gaussian, smooth_n_point, smooth_rectangular, smooth_window,
                        wind_components, wind_direction, windchill, zoom_xarray)
from metpy.units import units


def _rothfusz(t, rh):
    """NWS Rothfusz regression (Rothfusz 1990; WPC heat index page), degF and percent."""
    return (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
            - 6.83783e-3 * t**2 - 5.481717e-2 * rh**2 + 1.22874e-3 * t**2 * rh
            + 8.5282e-4 * t * rh**2 - 1.99e-6 * t**2 * rh**2)


def _nws_windchill(t, v):
    """NWS 2001 wind chill, degF and mph."""
    return 35.74 + 0.6215 * t - 35.75 * v**0.16 + 0.4275 * t * v**0.16


def _values(result):
    """Magnitudes of a smoother result, which may carry units."""
    return np.asarray(getattr(result, 'magnitude', result))


def test_direction_to_is_opposite_and_calm_is_zero():
    """'to' differs from 'from' by 180 degrees; calm stays 0 and due south is 180."""
    u = np.array([3., -3., 0., 0.]) * units('m/s')
    v = np.array([4., -4., 0., -2.]) * units('m/s')
    # atan(3/4) = 36.8699 deg east of north
    np.testing.assert_allclose(wind_direction(u, v, convention='to').m_as('deg'),
                               [36.8699, 216.8699, 0., 180.], atol=1e-4)


def test_angle_warning_limits():
    """Radian inputs inside the limits pass silently and those beyond them warn."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        wind_components(3 * units('m/s'), 4 * np.pi)
        coriolis_parameter(np.pi / 2)
    with pytest.warns(UserWarning):
        wind_components(3 * units('m/s'), 4 * np.pi + 0.1)
    with pytest.warns(UserWarning):
        coriolis_parameter(1.7)
    # f = 2 * Omega * sin(lat), Omega = 7.292115e-5 rad/s
    np.testing.assert_allclose(coriolis_parameter(-0.75).m_as('1/s'),
                               -2 * 7.292115e-5 * np.sin(0.75), rtol=1e-6)


def test_windchill_limits():
    """Wind chill is defined up to 50 degF and strictly above 3 mph."""
    temp = np.array([10., 10.1, 0., 0., 0.]) * units.degC
    speed = np.array([10., 10., 2.99, 3., 3.01]) * units.mph
    wc = windchill(temp, speed)
    np.testing.assert_array_equal(wc.mask, [False, True, True, True, False])
    assert wc.units == units.degC
    expected_f = _nws_windchill(50., 10.)
    np.testing.assert_allclose(wc.m[0], (expected_f - 32) / 1.8, atol=0.02)


def test_windchill_face_level_affects_mask_and_keeps_input():
    """The 1.5 factor applies before the calm limit and does not modify the input."""
    speed = np.array([2.5, 10.]) * units.mph
    wc = windchill(np.array([20., 20.]) * units.degF, speed, face_level_winds=True)
    assert not np.ma.is_masked(wc.m)
    np.testing.assert_allclose(wc.m_as('degF'),
                               [_nws_windchill(20, 3.75), _nws_windchill(20, 15.)], atol=0.05)
    np.testing.assert_array_equal(speed.m, [2.5, 10.])


def test_heat_index_simple_formula_and_cold():
    """Below the regression range use Steadman's simple formula, and T itself at <= 40 F."""
    hi = heat_index(np.array([30., 40., 70.]) * units.degF,
                    np.array([90., 90., 30.]) * units.percent, mask_undefined=False)
    # NWS: 0.5 * (T + 61 + 1.2 * (T - 68) + 0.094 * RH)
    simple = 0.5 * (70 + 61 + 1.2 * 2 + 0.094 * 30)
    np.testing.assert_allclose(hi.m_as('degF'), [30., 40., simple], atol=1e-6)


def test_heat_index_low_humidity_adjustment():
    """NWS dry adjustment applies for RH <= 13 % and 80 <= T <= 112 F only."""
    t = np.array([90., 90., 90., 113.])
    rh = np.array([10., 13., 14., 10.])
    hi = heat_index(t * units.degF, rh * units.percent)
    adj = np.where((rh <= 13) & (t <= 112),
                   (13 - rh) / 4 * np.sqrt(np.clip(17 - np.abs(t - 95), 0, None) / 17), 0)
    np.testing.assert_allclose(hi.m_as('degF'), _rothfusz(t, rh) - adj, atol=1e-4)


def test_heat_index_high_humidity_adjustment():
    """NWS humid adjustment applies for RH > 85 % and 80 <= T <= 87 F only."""
    t = np.array([80., 84., 84., 87.5])
    rh = np.array([95., 95., 85., 95.])
    hi = heat_index(t * units.degF, rh * units.percent)
    adj = np.where((rh > 85) & (t <= 87), (rh - 85) / 10 * (87 - t) / 5, 0)
    np.testing.assert_allclose(hi.m_as('degF'), _rothfusz(t, rh) + adj, atol=1e-4)


def test_heat_index_missing_values():
    """A NaN in either input stays NaN and does not affect its neighbours."""
    hi = heat_index(np.array([np.nan, 90., 90.]) * units.degF,
                    np.array([50., np.nan, 50.]) * units.percent, mask_undefined=False)
    np.testing.assert_array_equal(np.isnan(hi.m), [True, True, False])
    np.testing.assert_allclose(hi.m[2], _rothfusz(90, 50), atol=1e-4)


def test_apparent_temperature_branches_and_fill():
    """Face-level winds reach wind chill; undefined points are filled with temperature."""
    temp = np.array([20., 65., 90.]) * units.degF
    res = apparent_temperature(temp, np.array([50., 50., 50.]) * units.percent,
                               np.array([10., 10., 10.]) * units.mph,
                               face_level_winds=True, mask_undefined=False)
    np.testing.assert_allclose(res.m_as('degF'),
                               [_nws_windchill(20, 15), 65., _rothfusz(90, 50)], atol=0.05)


def test_standard_atmosphere_table():
    """Compare with U.S. Standard Atmosphere 1976 pressures at 1, 5 and 10 km."""
    height = np.array([1000., 5000., 10000.]) * units.m
    pressure = np.array([898.75, 540.20, 264.36]) * units.hPa
    np.testing.assert_allclose(height_to_pressure_std(height).m_as('hPa'), pressure.m,
                               rtol=3e-3)
    np.testing.assert_allclose(pressure_to_height_std(pressure).m_as('m'), height.m,
                               rtol=2e-3)


def test_geopotential_high_altitude():
    """Phi = g Re z / (Re + z), and the inverse recovers z."""
    z = 30000.
    phi = 9.80665 * 6371008.7714 * z / (6371008.7714 + z)
    np.testing.assert_allclose(height_to_geopotential(z * units.m).m_as('J/kg'), phi,
                               rtol=1e-6)
    np.testing.assert_allclose(geopotential_to_height(phi * units('J/kg')).m_as('m'), z,
                               rtol=1e-6)


def test_add_height_and_pressure_are_inverse():
    """Going up lowers pressure, and the pressure drop converts back to the same height."""
    start = 1500. * units.m
    p_start = height_to_pressure_std(start)
    p_top = add_height_to_pressure(p_start, 2000. * units.m)
    assert p_top < p_start
    np.testing.assert_allclose(add_pressure_to_height(start, p_start - p_top).m_as('m'),
                               3500., rtol=1e-6)


def test_sigma_nonzero_top_and_invalid_inputs():
    """Sigma spans top to surface; each out-of-range input is rejected."""
    p = sigma_to_pressure(np.array([0., 0.25, 1.]), 1000 * units.hPa, 200 * units.hPa)
    np.testing.assert_allclose(p.m_as('hPa'), [200., 400., 1000.])
    for sigma, sfc, top in [(-0.1, 1000, 200), (1.1, 1000, 200),
                            (0.5, -1, 200), (0.5, 1000, -1)]:
        with pytest.raises(ValueError):
            sigma_to_pressure(np.array([sigma]), sfc * units.hPa, top * units.hPa)


def test_smooth_gaussian_weights_and_minimum_n():
    """Impulse response follows a Gaussian with sigma = n / 2 pi; n below 2 acts as 2."""
    field = np.zeros((21, 21))
    field[10, 10] = 1.
    out = _values(smooth_gaussian(field, 6))
    sigma = 6 / (2 * np.pi)
    np.testing.assert_allclose(out[10, 11] / out[10, 10], np.exp(-0.5 / sigma**2))
    np.testing.assert_allclose(out.sum(), 1.)
    np.testing.assert_allclose(_values(smooth_gaussian(field, 0)),
                               _values(smooth_gaussian(field, 2)))


def test_smooth_window_nan_propagation_and_passes():
    """NaN spreads one point per pass and never becomes zero."""
    field = np.arange(9.)
    field[4] = np.nan
    one = _values(smooth_window(field, np.ones(3)))
    two = _values(smooth_window(field, np.ones(3), passes=2))
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(one)), [3, 4, 5])
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(two)), [2, 3, 4, 5, 6])
    np.testing.assert_allclose(one[[1, 7]], [1., 7.])


def test_circular_and_rectangular_shapes():
    """Radius 1 is a 5-point plus-shaped mean; rectangular passes repeat the filter."""
    field = np.zeros((5, 5))
    field[2, 2] = 90.
    circ = _values(smooth_circular(field, 1))
    np.testing.assert_allclose(circ[1:4, 1:4], [[0, 18, 0], [18, 18, 18], [0, 18, 0]])
    rect = _values(smooth_rectangular(field, (3, 3), passes=2))
    # 3x3 box twice: centre weight (3/9)**2
    np.testing.assert_allclose(rect[2, 2], 10.)


def test_zoom_xarray_linear_field():
    """Linear interpolation of a plane stays on the plane, with per-axis zoom."""
    y = np.array([0., 1., 2.])
    x = np.array([10., 20., 30.])
    data = xr.DataArray(2 * y[:, None] + 0.3 * x[None, :], dims=('y', 'x'),
                        coords={'y': y, 'x': x}, attrs={'units': 'K'})
    out = zoom_xarray(data, (2, 3), order=1)
    assert out.shape == (6, 9)
    np.testing.assert_allclose(out.x, np.linspace(10, 30, 9))
    np.testing.assert_allclose(out.values, 2 * out.y.values[:, None] + 0.3 * out.x.values)
    assert out.attrs['units'] == 'K'


def test_altimeter_reductions():
    """Smithsonian station pressure and hypsometric reduction to sea level."""
    altim, z, temp = 1010., 1200., 263.15
    n = 287.05 * 0.0065 / 9.80665
    station = (altim**n - 1013.25**n * 0.0065 * z / 288.)**(1 / n) + 0.3
    psfc = altimeter_to_station_pressure(altim * units.hPa, z * units.m)
    np.testing.assert_allclose(psfc.m_as('hPa'), station, rtol=1e-5)
    slp = altimeter_to_sea_level_pressure(altim * units.hPa, z * units.m, temp * units.K)
    np.testing.assert_allclose(slp.m_as('hPa'),
                               station * np.exp(9.80665 * z / (287.05 * temp)), rtol=1e-4)
