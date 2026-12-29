"""Checks that missing values are skipped, and related behaviour of metpy.calc.tools.

Expected values come from symmetry (a missing level gives the same answer as removing it),
from analytic profiles, or from the documented behaviour of each function.
"""
import numpy as np
from numpy.testing import assert_array_almost_equal, assert_array_equal
import pytest

from metpy.calc import (angle_to_direction, find_intersections, find_peaks, get_layer,
                        get_layer_heights, parse_angle, peak_persistence,
                        reduce_point_density)
from metpy.testing import assert_almost_equal, assert_array_almost_equal as assert_q
from metpy.units import units

P = np.array([1000., 900., 800., 700., 600., 500., 400., 300., 200., 100.])
# Analytic profiles: linear in ln(p), so log-pressure interpolation is exact
T = 30. * np.log(P / 500.)
Z = -8000. * np.log(P / 1000.)


def _layers_equal(actual, expected):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert_q(a, e, 4)


@pytest.mark.parametrize('missing', [0, 9])
@pytest.mark.parametrize('bottom', [None, 850.])
def test_get_layer_missing_pressure(missing, bottom):
    """A NaN pressure level behaves like a removed level (symmetry)."""
    p = P.copy()
    p[missing] = np.nan
    keep = np.isfinite(p)
    kwargs = {'depth': 150 * units.hPa,
              'bottom': None if bottom is None else bottom * units.hPa}
    _layers_equal(get_layer(p * units.hPa, T * units.degC, **kwargs),
                  get_layer(P[keep] * units.hPa, T[keep] * units.degC, **kwargs))


@pytest.mark.parametrize('missing', [0, 9])
def test_get_layer_missing_height(missing):
    """A NaN height away from the layer behaves like a removed level (symmetry)."""
    z = Z.copy()
    z[missing] = np.nan
    keep = np.isfinite(z)
    kwargs = {'bottom': 850 * units.hPa, 'depth': 250 * units.hPa}
    _layers_equal(get_layer(P * units.hPa, T * units.degC, height=z * units.m, **kwargs),
                  get_layer(P[keep] * units.hPa, T[keep] * units.degC,
                            height=Z[keep] * units.m, **kwargs))


@pytest.mark.parametrize('missing', [0, 9])
def test_get_layer_missing_pressure_and_height(missing):
    """A sounding level missing entirely is skipped (symmetry)."""
    p, z = P.copy(), Z.copy()
    p[missing] = z[missing] = np.nan
    keep = np.isfinite(p)
    kwargs = {'bottom': 850 * units.hPa, 'depth': 250 * units.hPa}
    _layers_equal(get_layer(p * units.hPa, T * units.degC, height=z * units.m, **kwargs),
                  get_layer(P[keep] * units.hPa, T[keep] * units.degC,
                            height=Z[keep] * units.m, **kwargs))


def test_get_layer_interpolated_bounds_analytic():
    """Bounds between levels follow the analytic log-pressure profile."""
    p, t = get_layer(P * units.hPa, T * units.degC, bottom=850 * units.hPa,
                     depth=200 * units.hPa)
    expected_p = np.array([850., 800., 700., 650.])
    assert_q(p, expected_p * units.hPa, 6)
    assert_q(t, 30. * np.log(expected_p / 500.) * units.degC, 6)


def test_get_layer_nearest_levels():
    """Without interpolation the closest reported levels bound the layer (documentation)."""
    p, t = get_layer(P * units.hPa, T * units.degC, bottom=880 * units.hPa,
                     depth=280 * units.hPa, interpolate=False)
    assert_q(p, np.array([900., 800., 700., 600.]) * units.hPa, 6)
    assert_q(t, T[1:5] * units.degC, 6)


def test_get_layer_heights_unsorted_analytic():
    """Height layers are returned ascending with linear interpolation (documentation)."""
    z = np.array([3000., 0., 2000., 1000.]) * units.m
    t = (20. - 0.0065 * z.m) * units.degC
    heights, temp = get_layer_heights(z, 1000 * units.m, t, bottom=500 * units.m)
    expected = np.array([500., 1000., 1500.])
    assert_q(heights, expected * units.m, 6)
    assert_q(temp, (20. - 0.0065 * expected) * units.degC, 6)


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_reduce_point_density_missing_points(bad):
    """Non-finite points are dropped and do not affect the others (documentation)."""
    points = np.array([[bad, 0.], [0., 0.], [0.5, 0.], [5., 0.], [5., bad]])
    assert_array_equal(reduce_point_density(points, 1.),
                       [False, True, False, True, False])


def test_peak_persistence_ignores_nan():
    """NaN points are ignored (documentation); two peaks of 9 and 5 over a floor of 1."""
    data = np.array([[np.nan, 1., 1., 1., 1.],
                     [1., 9., 1., 5., 1.],
                     [1., 1., 1., 1., np.nan]])
    assert peak_persistence(data) == [((1, 1), np.inf), ((1, 3), 4.)]
    assert peak_persistence(-data, maxima=False) == [((1, 1), np.inf), ((1, 3), 4.)]


def test_find_peaks_ignores_nan():
    """A single dominant peak is found despite missing values (documentation)."""
    data = np.zeros((11, 11))
    data[1::2, 1::2] = 1.  # many insignificant bumps
    data[9, 9], data[9, 1] = 100., 90.
    data[0, 0] = data[4, 10] = np.nan
    rows, cols = find_peaks(data)
    assert sorted(zip(rows, cols)) == [(9, 1), (9, 9)]


def test_find_intersections_masked_point():
    """A masked sample away from the crossing does not disturb it; the lines y=x and y=4.5-x cross at x=2.25 (analytic)."""
    x = np.arange(6.)
    a = np.ma.array(x.copy(), mask=[False, False, False, False, True, False])
    xi, yi = find_intersections(x, a, 4.5 - x)
    assert_array_almost_equal(xi.m, [2.25])
    assert_array_almost_equal(yi.m, [2.25])


def test_find_intersections_log_pressure():
    """Lines linear in ln(x) cross exactly where ln(x) says (analytic)."""
    x = np.array([1000., 800., 600., 400.])
    a = np.log(x / 700.)
    xi, yi = find_intersections(x, a, -a, log_x=True)
    assert_array_almost_equal(xi.m, [700.])
    assert_array_almost_equal(yi.m, [0.])


def test_angle_to_direction_missing():
    """NaN and negative angles are undefined, others are compass points (documentation)."""
    angles = np.array([np.nan, 90., -5., 270.]) * units.deg
    assert_array_equal(angle_to_direction(angles), ['UND', 'E', 'UND', 'W'])


def test_parse_angle_missing():
    """A missing entry is NaN and leaves its neighbours intact (compass definition)."""
    result = parse_angle([None, 'South West', np.nan, 'east'])
    assert_almost_equal(result, np.array([np.nan, 225., np.nan, 90.]) * units.deg)
