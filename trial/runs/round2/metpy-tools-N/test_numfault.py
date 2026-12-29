# SPDX-License-Identifier: BSD-3-Clause
"""Checks that missing values are skipped by `metpy.calc.tools`.

Source of expected values: a level that is missing carries no information, so the result
must equal the result for the same data with that position removed. Other expected values
are worked out from the documentation in comments.
"""

import numpy as np
import pytest

from metpy.calc import (angle_to_direction, find_peaks, get_layer,
                        parse_angle, peak_persistence, reduce_point_density)
from metpy.calc.tools import _get_bound_pressure_height, _remove_nans
from metpy.testing import assert_array_almost_equal, assert_array_equal
from metpy.units import units

PRESSURE = np.arange(1000., 0., -100.)
# U.S. Standard Atmosphere 1976 tropospheric formula, in km
HEIGHT = 44.33077 * (1 - (PRESSURE / 1013.25)**0.190263)
TEMPERATURE = np.linspace(25., -50., 10)


def _with_nan(values, index):
    out = np.array(values, dtype=float)
    out[index] = np.nan
    return out


def _assert_same(result, expected):
    assert len(result) == len(expected)
    for res, exp in zip(result, expected, strict=True):
        assert res.units == exp.units
        assert_array_almost_equal(res, exp, 4)


@pytest.mark.parametrize('index', [0, 5, 9])
@pytest.mark.parametrize('use_height', [False, True])
def test_bound_pressure_missing_pressure(index, use_height):
    """A missing pressure level is ignored when finding a bound."""
    height = HEIGHT * units.km if use_height else None
    height_removed = np.delete(HEIGHT, index) * units.km if use_height else None
    result = _get_bound_pressure_height(_with_nan(PRESSURE, index) * units.hPa,
                                        800 * units.hPa, height=height)
    expected = _get_bound_pressure_height(np.delete(PRESSURE, index) * units.hPa,
                                          800 * units.hPa, height=height_removed)
    _assert_same(result, expected)


@pytest.mark.parametrize('index', [0, 5, 9])
def test_bound_pressure_missing_height(index):
    """A missing height is ignored when finding a bound away from it."""
    result = _get_bound_pressure_height(PRESSURE * units.hPa, 800 * units.hPa,
                                        height=_with_nan(HEIGHT, index) * units.km)
    expected = _get_bound_pressure_height(
        np.delete(PRESSURE, index) * units.hPa, 800 * units.hPa,
        height=np.delete(HEIGHT, index) * units.km)
    _assert_same(result, expected)


@pytest.mark.parametrize('index', [0, 5, 9])
def test_get_layer_missing_pressure(index):
    """A missing pressure level gives the same layer as removing that level."""
    result = get_layer(_with_nan(PRESSURE, index) * units.hPa, TEMPERATURE * units.degC,
                       depth=250 * units.hPa)
    expected = get_layer(np.delete(PRESSURE, index) * units.hPa,
                         np.delete(TEMPERATURE, index) * units.degC, depth=250 * units.hPa)
    _assert_same(result, expected)


@pytest.mark.parametrize('index', [5, 9])
def test_get_layer_missing_height(index):
    """A missing height above the layer does not change the layer."""
    result = get_layer(PRESSURE * units.hPa, TEMPERATURE * units.degC,
                       height=_with_nan(HEIGHT, index) * units.km, depth=250 * units.hPa)
    expected = get_layer(np.delete(PRESSURE, index) * units.hPa,
                         np.delete(TEMPERATURE, index) * units.degC,
                         height=np.delete(HEIGHT, index) * units.km, depth=250 * units.hPa)
    _assert_same(result, expected)


@pytest.mark.parametrize('maxima', [True, False])
def test_peak_persistence_ignores_nan(maxima):
    """NaN points are ignored, as documented."""
    sign = 1 if maxima else -1
    data = sign * np.array([[np.nan, 1., 1., 1., 1.],
                            [1., 9., 1., 1., 1.],
                            [1., 1., 1., 1., 1.],
                            [1., 1., 1., 5., 1.],
                            [1., 1., 1., 1., np.nan]])
    result = peak_persistence(data, maxima=maxima)
    # The global peak persists forever; the second lasts from 5 down to the background 1.
    assert result == [((1, 1), np.inf), ((3, 3), 4.0)]


def test_find_peaks_with_nan():
    """A missing value does not hide an isolated peak."""
    data = np.zeros((9, 9))
    data[2, 2] = 10.
    data[6, 6] = 3.
    data[2, 6] = 2.
    data[6, 2] = 1.
    data[4, 4] = 1.
    data[0, 0] = 1.
    data[8, 4] = 1.
    data[0, 8] = np.nan
    rows, cols = find_peaks(data, iqr_ratio=1)
    assert_array_equal(rows, [2])
    assert_array_equal(cols, [2])


def test_reduce_point_density_nonfinite_with_priority():
    """Non-finite points are never kept and do not suppress neighbours."""
    points = np.array([[np.nan, 0.], [0., 0.], [np.inf, 1.], [10., 10.]])
    mask = reduce_point_density(points, 1., priority=np.array([9., 1., 8., 1.]))
    assert_array_equal(mask, [False, True, False, True])


def test_remove_nans_joint():
    """A position missing in any variable is removed from all of them."""
    a, b, c = _remove_nans(np.array([np.nan, 1., 2., 3.]), np.array([0., np.nan, 2., 3.]),
                           np.array([0., 1., np.nan, 3.]))
    for arr in (a, b, c):
        assert_array_equal(arr, [3.])


def test_angle_to_direction_missing():
    """Missing angles are reported as undefined and others are unaffected."""
    result = angle_to_direction(np.array([np.nan, 90., np.nan]) * units.degree)
    assert_array_equal(result, ['UND', 'E', 'UND'])


def test_parse_angle_missing():
    """A missing direction string gives NaN and others are unaffected."""
    result = parse_angle([None, 'S'])
    assert_array_almost_equal(result, np.array([np.nan, 180.]) * units.degree, 6)
