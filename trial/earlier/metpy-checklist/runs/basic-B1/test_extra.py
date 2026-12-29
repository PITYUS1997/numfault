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


def rothfusz(t, r):
    """Rothfusz (1990) regression as published by NWS; t in degF, r in percent."""
    return (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r
            - 6.83783e-3 * t**2 - 5.481717e-2 * r**2 + 1.22874e-3 * t**2 * r
            + 8.5282e-4 * t * r**2 - 1.99e-6 * t**2 * r**2)


def nws_windchill(t, v):
    """NWS 2001 wind chill chart formula; t in degF, v in mph."""
    return 35.74 + 0.6215 * t - 35.75 * v**0.16 + 0.4275 * t * v**0.16


def test_direction_to_is_opposite_and_calm_is_zero():
    """'to' is 180 degrees from 'from' in every quadrant; calm stays 0, not 180 or 360."""
    u = np.array([3., 3., -3., -3., 0.]) * units('m/s')
    v = np.array([4., -4., -4., 4., 0.]) * units('m/s')
    # Compass bearings of the 3-4-5 triangle: atan(3/4) = 36.8699 degrees
    a = np.degrees(np.arctan(0.75))
    np.testing.assert_allclose(wind_direction(u, v, convention='to').m_as('deg'),
                               [a, 180 - a, 180 + a, 360 - a, 0])
    np.testing.assert_allclose(wind_direction(u, v).m_as('deg'),
                               [180 + a, 360 - a, a, 180 - a, 0])


def test_components_radians_warning_limit_and_nan():
    """Radian input works, warns only beyond 4 pi, and NaN stays missing."""
    speed = np.array([10., 10.]) * units('m/s')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        u, v = wind_components(speed, np.array([4 * np.pi, np.nan]) * units.radian)
    # Northerly wind blows toward the south
    np.testing.assert_allclose(u.m, [0, np.nan], atol=1e-10)
    np.testing.assert_allclose(v.m, [-10, np.nan])
    with pytest.warns(UserWarning):
        wind_components(speed, np.array([12.6, 1.]) * units.radian)


def test_windchill_limits():
    """Defined up to and including 10 degC and strictly above 3 mph."""
    temp = np.array([9.9, 10., 10.1, -5., -5., -5.]) * units.degC
    speed = np.array([20., 20., 20., 2.9, 3., 3.1]) * units.mph
    wc = windchill(temp, speed)
    np.testing.assert_array_equal(wc.mask, [False, False, True, True, True, False])
    assert wc.units == units.degC


def test_windchill_face_level_formula_and_missing():
    """The 1.5 factor applies before the speed limit; NWS chart formula; NaN stays NaN."""
    temp = np.array([23., 23., np.nan]) * units.degF
    speed = np.array([2.5, 17., 17.]) * units.mph
    wc = windchill(temp, speed, face_level_winds=True)
    assert not np.ma.getmaskarray(wc.m)[:2].any()
    expected = nws_windchill(23., 1.5 * np.array([2.5, 17.]))
    np.testing.assert_allclose(wc.m_as('degF')[:2], expected, atol=0.05)
    assert np.isnan(np.ma.getdata(wc.m)[2])


def test_heat_index_humidity_adjustments():
    """NWS low and high humidity corrections, inside and outside their temperature ranges."""
    t = np.array([95., 113., 82., 88.])
    r = np.array([8., 8., 95., 95.])
    hi = heat_index(t * units.degF, r * units.percent, mask_undefined=False)
    # Low RH: subtract (13-RH)/4*sqrt((17-|T-95|)/17) for 80<=T<=112
    # High RH: add (RH-85)/10*(87-T)/5 for 80<=T<=87
    expected = rothfusz(t, r)
    expected[0] -= 5 / 4
    expected[2] += 10 / 10 * 5 / 5
    np.testing.assert_allclose(hi.m_as('degF'), expected, atol=1e-3)


def test_heat_index_branches_and_missing():
    """T <= 40 F returns T; simple formula below 79 F; NaN inputs stay NaN."""
    t = np.array([40., 41., 75., np.nan, 90.])
    r = np.array([60., 60., 60., 60., np.nan])
    hi = heat_index(t * units.degF, r * units.percent, mask_undefined=False).m_as('degF')
    # NWS simple formula: 0.5*(T + 61 + 1.2*(T-68) + 0.094*RH)
    simple = 0.5 * (t + 61 + 1.2 * (t - 68) + 0.094 * r)
    np.testing.assert_allclose(hi[:3], [40., simple[1], simple[2]])
    assert np.isnan(hi[3:]).all()


def test_apparent_temperature_selects_and_fills():
    """Heat index from 80 F, wind chill up to 50 F, air temperature elsewhere."""
    t = np.array([95., 65., 23.]) * units.degF
    r = np.array([55., 55., 55.]) * units.percent
    v = np.array([12., 12., 12.]) * units.mph
    res = apparent_temperature(t.to('kelvin'), r, v, face_level_winds=True,
                               mask_undefined=False)
    assert res.units == units.kelvin
    np.testing.assert_allclose(res.m_as('degF'),
                               [rothfusz(95, 55), 65, nws_windchill(23, 18)], atol=0.05)


def test_add_height_and_pressure_signs():
    """Going up lowers pressure, going down raises it, and the two functions are inverses."""
    start = 700 * units.hPa
    up = add_height_to_pressure(start, 1500 * units.m)
    down = add_height_to_pressure(start, -1500 * units.m)
    assert up < start < down
    # Height of `start` plus a pressure drop must land 1500 m higher
    z0 = pressure_to_height_std(start)
    z1 = add_pressure_to_height(z0, start - up)
    np.testing.assert_allclose((z1 - z0).m_as('m'), 1500)
    np.testing.assert_allclose(height_to_pressure_std(z1).m_as('hPa'), up.m_as('hPa'))


def test_geopotential_far_from_surface():
    """At z = Earth radius the geopotential is g*Re/2, and the inverse recovers z."""
    re, g = 6371008.7714, 9.80665  # IUGG mean radius and standard gravity
    phi = height_to_geopotential(re / 1000 * units.km)
    np.testing.assert_allclose(phi.m_as('J/kg'), g * re / 2, rtol=1e-6)
    np.testing.assert_allclose(geopotential_to_height(phi).m_as('m'), re, rtol=1e-6)


def test_coriolis_radians_and_limit():
    """f = 2 Omega sin(lat); unitless input is radians and warns beyond pi/2."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        f = coriolis_parameter(np.array([-0.75, np.pi / 2, np.nan]))
    np.testing.assert_allclose(f.m_as('1/s'),
                               2 * 7.292115e-5 * np.array([np.sin(-0.75), 1, np.nan]),
                               rtol=1e-6)
    with pytest.warns(UserWarning):
        coriolis_parameter(1.6)


def test_sigma_nonzero_top_and_mixed_units():
    """p = sigma*(psfc - ptop) + ptop with a nonzero top, mixed units and a NaN level."""
    p = sigma_to_pressure(np.array([0., 0.3, 1., np.nan]), 98000 * units.Pa, 50 * units.hPa)
    np.testing.assert_allclose(p.m_as('hPa'), [50, 0.3 * 930 + 50, 980, np.nan])


@pytest.mark.parametrize('sigma, sfc, top', [
    (-0.01, 1000, 10), (1.01, 1000, 10), (0.5, -1, 10), (0.5, 1000, -1)])
def test_sigma_invalid(sigma, sfc, top):
    """Out-of-range sigma and negative pressures are rejected."""
    with pytest.raises(ValueError):
        sigma_to_pressure(np.array([sigma]), sfc * units.hPa, top * units.hPa)


def test_gaussian_degree_and_leading_axis():
    """n is rounded with a minimum of 2; no smoothing across the leading axis."""
    field = np.zeros((3, 11, 11))
    field[1, 5, 5] = 100.
    res = smooth_gaussian(field, 4).m
    assert not res[0].any()
    assert not res[2].any()
    # Smoothing conserves the total and is symmetric in x and y
    np.testing.assert_allclose(res[1].sum(), 100)
    np.testing.assert_allclose(res[1], res[1].T)
    np.testing.assert_allclose(smooth_gaussian(field, 3.6).m, res)
    np.testing.assert_allclose(smooth_gaussian(field, 0).m, smooth_gaussian(field, 2).m)


def test_window_orientation_and_trailing_dim():
    """An off-centre weight picks the matching neighbour, along the last axis only."""
    data = np.array([[1., 2., 4., 8.], [16., 32., 64., 128.]])
    res = smooth_window(data, np.array([0., 0., 1.])).m
    np.testing.assert_array_equal(res, [[1, 4, 8, 8], [16, 64, 128, 128]])
    np.testing.assert_array_equal(data[0], [1, 2, 4, 8])


def test_n_point_default_is_five_point():
    """Default weights are GEMPAK SM5S: 1/2 at the centre and 1/8 at the four neighbours."""
    data = np.zeros((5, 5))
    data[2, 2] = 16.
    res = smooth_n_point(data)
    np.testing.assert_allclose(res.m[1:4, 1:4], [[0, 2, 0], [2, 8, 2], [0, 2, 0]])


def test_circular_and_rectangular_weights_and_passes():
    """An impulse shows equal weights and that `passes` is honoured."""
    data = np.zeros((7, 7))
    data[3, 3] = 45.
    circ = smooth_circular(data, 1)
    np.testing.assert_allclose(circ.m[2:5, 2:5], [[0, 9, 0], [9, 9, 9], [0, 9, 0]])
    np.testing.assert_allclose(smooth_rectangular(data, (3, 3)).m[2:5, 2:5], np.full((3, 3), 5))
    # Two 3x3 box passes: centre = 45 * 9 / 81
    np.testing.assert_allclose(smooth_rectangular(data, (3, 3), passes=2).m[3, 3], 5)


def test_zoom_per_axis_linear_field():
    """Linear interpolation of a plane reproduces the plane and its coordinates."""
    y, x = np.array([10., 20., 30.]), np.array([0., 6.])
    field = xr.DataArray(y[:, None] + 2 * x, coords={'y': y, 'x': x}, dims=('y', 'x'),
                         attrs={'units': 'm'})
    res = zoom_xarray(field, (1, 2), order=1)
    np.testing.assert_allclose(res.x, [0, 2, 4, 6])
    np.testing.assert_allclose(res.y, y)
    np.testing.assert_allclose(res.data, y[:, None] + 2 * np.array([0., 2, 4, 6]))
    assert res.attrs['units'] == 'm'


def test_altimeter_reductions():
    """Smithsonian (1951) p. 269 and the hypsometric equation."""
    alt, z = 1002., 1600.
    p = altimeter_to_station_pressure(alt * units.hPa, z * units.m).m_as('hPa')
    # Forward equation A = (p - 0.3) F must give back the altimeter setting
    n = 0.190284
    f = (1 + 1013.25**n * 0.0065 / 288 * z / (p - 0.3)**n)**(1 / n)
    np.testing.assert_allclose((p - 0.3) * f, alt, rtol=1e-4)
    slp = altimeter_to_sea_level_pressure(alt * units.hPa, z * units.m, 14 * units.degF)
    # 14 degF = 263.15 K; Rd = 287.05 J/(kg K)
    np.testing.assert_allclose(slp.m_as('hPa'),
                               p * np.exp(9.80665 * z / (287.05 * 263.15)), rtol=1e-4)
