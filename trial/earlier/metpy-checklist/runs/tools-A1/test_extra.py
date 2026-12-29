"""Additional tests for `metpy.calc.tools`."""
import numpy as np
import pytest
import xarray as xr

from metpy.calc import (angle_to_direction, azimuth_range_to_lat_lon, find_bounding_indices,
                        find_intersections, find_peaks, first_derivative, geospatial_gradient,
                        get_layer, get_layer_heights, gradient, lat_lon_grid_deltas,
                        parse_angle, peak_persistence, resample_nn_1d, second_derivative,
                        vector_derivative)
from metpy.calc.tools import (_get_bound_pressure_height, _next_non_masked_element,
                              _remove_nans, nominal_lat_lon_grid_deltas)
from metpy.testing import assert_array_almost_equal, assert_array_equal
from metpy.units import units


def test_resample_nn_duplicates_and_order():
    """Repeated nearest indices appear once, in the order of the centers."""
    a = np.array([0., 10., 20., 30.])
    assert resample_nn_1d(a, [29., 1., 2., 31.]) == [3, 0]


@pytest.mark.parametrize('direction,expected_x', [('all', [200., 600.]),
                                                  ('increasing', [200.]),
                                                  ('decreasing', [600.])])
def test_find_intersections_log_x(direction, expected_x):
    """With log_x the crossing is interpolated in log space and returned in linear x."""
    x = np.array([100., 400., 900.])
    a = np.array([-1., 1., -1.])
    b = np.zeros(3)
    # Midpoints in log space are geometric means
    xs, ys = find_intersections(x, a, b, direction=direction, log_x=True)
    assert_array_almost_equal(xs, expected_x, 8)
    assert_array_almost_equal(ys, np.zeros(len(expected_x)), 8)


def test_next_non_masked_element():
    """Skip masked values, returning None when nothing unmasked remains."""
    a = np.ma.array([1., 2., 3., 4.], mask=[False, True, False, True])
    assert _next_non_masked_element(a, 1) == (2, 3.)
    assert _next_non_masked_element(a, 3) == (None, None)


def test_get_bound_without_heights_no_interpolation():
    """A height bound without height data snaps to the nearest pressure level."""
    pressure = np.array([700., 1000., 850.]) * units.hPa
    bound_p, bound_h = _get_bound_pressure_height(pressure, 1400 * units.m,
                                                  interpolate=False)
    assert bound_p == 850 * units.hPa
    # Standard atmosphere height of 850 hPa
    assert_array_almost_equal(bound_h, 1457.3 * units.m, 0)


def test_get_layer_argument_errors():
    """Reject mismatched data lengths and depths with unusable units."""
    pressure = np.array([1000., 900., 800.]) * units.hPa
    with pytest.raises(ValueError, match='same length'):
        get_layer(pressure, np.arange(2) * units.degC)
    with pytest.raises(ValueError, match='Depth must be specified'):
        get_layer(pressure, depth=5 * units.kelvin)
    with pytest.raises(ValueError, match='same length'):
        get_layer_heights(np.arange(3) * units.m, 1 * units.m, np.arange(2) * units.degC)


def test_get_layer_heights_unsorted_input():
    """Unsorted profiles are sorted before the layer is cut and interpolated."""
    height = np.array([0., 300., 100., 200.]) * units.m
    data = np.array([0., 30., 10., 20.]) * units.degC
    h, d = get_layer_heights(height, 150 * units.m, data, bottom=50 * units.m)
    assert_array_almost_equal(h, np.array([50., 100., 200.]) * units.m)
    assert_array_almost_equal(d, np.array([5., 10., 20.]) * units.degC)


def test_find_bounding_indices_from_above():
    """Search direction chooses which crossing is reported; missing values are flagged."""
    arr = np.array([[0.], [10.], [0.], [10.]])
    above, below, good = find_bounding_indices(arr, [5., 50.], axis=0, from_below=False)
    assert_array_equal(above[0], np.array([[3], [0]]))
    assert_array_equal(below[0], np.array([[2], [-1]]))
    assert_array_equal(good, np.array([[True], [False]]))


def test_lat_lon_grid_deltas_swapped_dims():
    """Transposed input with swapped x_dim/y_dim gives transposed deltas."""
    lon, lat = np.meshgrid([-100., -98., -95.], [30., 33., 37., 42.])
    dx, dy = lat_lon_grid_deltas(lon, lat)
    dx_t, dy_t = lat_lon_grid_deltas(lon.T, lat.T, x_dim=0, y_dim=1)
    assert_array_almost_equal(dx_t, dx.T)
    assert_array_almost_equal(dy_t, dy.T)
    assert np.all(dx.m > 0)
    assert np.all(dy.m > 0)


def test_nominal_grid_deltas_descending():
    """Descending coordinates produce negative nominal spacing."""
    lon = np.array([10., 9., 8.]) * units.degrees
    lat = np.array([1., 0., -1.]) * units.degrees
    dx, dy = nominal_lat_lon_grid_deltas(lon, lat)
    assert_array_almost_equal(dx, np.full(2, -111319.49) * units.m, 1)
    assert np.all(dy.m < 0)


def test_azimuth_range_unitless_warns():
    """Bare numbers are taken as degrees and meters, with a warning for each."""
    with pytest.warns(UserWarning) as record:
        lon, lat = azimuth_range_to_lat_lon(np.array([0., 90.]), np.array([0., 111195.]),
                                            0., 0.)
    assert len(record) == 2
    assert_array_almost_equal(lon, [[0., 0.], [0., 1.]], 3)
    assert_array_almost_equal(lat, [[0., 1.], [0., 0.]], 3)


@pytest.mark.parametrize('func', [first_derivative, second_derivative])
def test_derivative_argument_errors(func):
    """Positions must be given exactly once for plain arrays."""
    f = np.arange(4.)
    with pytest.raises(ValueError, match='Must specify either'):
        func(f)
    with pytest.raises(ValueError, match='Cannot specify both'):
        func(f, x=f, delta=1.)


def test_derivative_xarray_generic_coordinate():
    """A coordinate that is not time/lat/lon is used directly, keeping dims."""
    x = xr.DataArray([0., 1., 3., 6.], dims='s', attrs={'units': 'm'})
    f = xr.DataArray([0., 1., 9., 36.], dims='s', coords={'s': x}, attrs={'units': 'K'})
    result = first_derivative(f)
    assert result.dims == ('s',)
    assert_array_almost_equal(result.metpy.unit_array,
                              np.array([0., 2., 6., 12.]) * units('K/m'))


def test_gradient_argument_errors():
    """Check the validation of coordinates and deltas."""
    f = np.arange(12.).reshape(3, 4)
    with pytest.raises(ValueError, match='Cannot specify both'):
        gradient(f, coordinates=(1, 1), deltas=(1, 1))
    with pytest.raises(ValueError, match='must match'):
        gradient(f, deltas=(1.,))
    with pytest.raises(ValueError, match='cannot be less'):
        gradient(f, axes=(0, 1), coordinates=(np.arange(3),))
    with pytest.raises(ValueError, match='Must specify either'):
        gradient(f)


def test_derivative_return_only_string():
    """A string for return_only gives a bare quantity rather than a tuple."""
    f = np.array([[0., 2., 4.], [3., 5., 7.], [6., 8., 10.]]) * units('m/s')
    du_dy = vector_derivative(f, 2 * f, dx=1 * units.m, dy=1 * units.m, return_only='du/dy')
    df_dx = geospatial_gradient(f, dx=1 * units.m, dy=1 * units.m, return_only='df/dx')
    assert_array_almost_equal(du_dy, np.full((3, 3), 3.) / units.s)
    assert_array_almost_equal(df_dx, np.full((3, 3), 2.) / units.s)


def test_grid_arguments_errors():
    """Missing spacing, or lat/lon without a CRS, raise informative errors."""
    f = np.ones((3, 3)) * units.K
    with pytest.raises(ValueError, match='Must provide dx/dy'):
        geospatial_gradient(f)
    lat_lon = np.arange(3.) * units.degrees
    with pytest.raises(ValueError, match='CRS is missing or invalid'):
        geospatial_gradient(f, dx=1 * units.m, dy=1 * units.m,
                            latitude=lat_lon, longitude=lat_lon)


def test_parse_angle_non_string_scalar():
    """A scalar that is not text parses to NaN degrees."""
    result = parse_angle(5)
    assert np.isnan(result.m)
    assert result.units == units.degree


def test_angle_to_direction_negative_radians_and_bad_level():
    """Negative angles are undefined, radians are converted, and level is validated."""
    assert angle_to_direction(-10) == 'UND'
    assert angle_to_direction(np.pi * units.radian, full=True) == 'South'
    with pytest.raises(ValueError, match='Level of complexity'):
        angle_to_direction(0, level=4)


def test_remove_nans_joint_mask():
    """A NaN in any input drops that position from all inputs."""
    a, b = _remove_nans(np.array([1., np.nan, 3., 4.]), np.array([5., 6., np.nan, 8.]))
    assert_array_equal(a, np.array([1., 4.]))
    assert_array_equal(b, np.array([5., 8.]))


def test_peak_persistence_values_with_nan():
    """Persistence is the drop to the merging level, ignoring NaN points."""
    arr = np.array([[5., 1., 3., np.nan]])
    assert peak_persistence(arr) == [((0, 0), np.inf), ((0, 2), 2.)]


def test_find_peaks_iqr_ratio():
    """A very large iqr_ratio leaves only the infinitely persistent global maximum."""
    arr = np.zeros((1, 17))
    arr[0, 1::2] = [1., 2., 9., 1.5, 1.2, 1.4, 1.6, 1.8]
    rows, cols = find_peaks(arr, iqr_ratio=1000)
    assert rows == [0]
    assert cols == [5]
