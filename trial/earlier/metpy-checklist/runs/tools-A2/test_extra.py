"""Additional tests for `metpy.calc.tools`."""
import numpy as np
import pytest
import xarray as xr

from metpy.calc import (angle_to_direction, find_bounding_indices, find_intersections,
                        find_peaks, first_derivative, geospatial_gradient, get_layer,
                        get_layer_heights, gradient, laplacian, lat_lon_grid_deltas,
                        nearest_intersection_idx, parse_angle, peak_persistence,
                        reduce_point_density, resample_nn_1d, second_derivative,
                        vector_derivative)
from metpy.testing import assert_almost_equal, assert_array_almost_equal, assert_array_equal
from metpy.units import units


def test_resample_and_intersection_index_multiple():
    """Test duplicate centers are dropped and every crossing is indexed."""
    assert resample_nn_1d(np.array([0., 10., 20.]), [1, 2, 19]) == [0, 2]
    assert_array_equal(nearest_intersection_idx(np.array([0, 2, 0, 2]), np.ones(4)),
                       [0, 1, 2])


def test_find_intersections_log_x():
    """Test that intersections are interpolated linearly in log(x)."""
    x = np.array([1000., 10.]) * units.hPa
    a = np.array([0., 2.]) * units.degC
    b = np.array([1., 1.]) * units.degC
    xi, yi = find_intersections(x, a, b, log_x=True)
    assert_array_almost_equal(xi, [100.] * units.hPa, 6)
    assert_array_almost_equal(yi, [1.] * units.degC, 6)


def test_reduce_point_density_radius_units_2d():
    """Test that radius units are converted for two-dimensional points."""
    points = np.array([[0., 0.], [0., 900.], [0., 2500.]])
    assert_array_equal(reduce_point_density(points, 1 * units.km), [True, False, True])


def test_get_layer_height_bottom_and_depth():
    """Test a layer defined by heights uses the matching pressure levels."""
    pressure = np.array([1000., 900., 800., 700.]) * units.hPa
    height = np.array([0., 1000., 2000., 3000.]) * units.m
    temperature = np.array([20., 14., 8., 2.]) * units.degC
    p, t = get_layer(pressure, temperature, height=height, bottom=1000 * units.m,
                     depth=1000 * units.m)
    assert_array_almost_equal(p, [900., 800.] * units.hPa, 6)
    assert_array_almost_equal(t, [14., 8.] * units.degC, 6)


@pytest.mark.parametrize('kwargs, match', [
    ({'depth': 10 * units.K}, 'Depth must be specified'),
    ({'bottom': 500 * units.hPa}, 'outside pressure range')])
def test_get_layer_errors(kwargs, match):
    """Test invalid layer requests raise."""
    pressure = np.array([1000., 900., 800.]) * units.hPa
    with pytest.raises(ValueError, match=match):
        get_layer(pressure, **kwargs)


def test_get_layer_heights_unsorted_and_mismatch():
    """Test unsorted input is sorted and mismatched lengths raise."""
    height = np.array([200., 0., 100.]) * units.m
    data = np.array([3., 1., 2.]) * units.K
    z, d = get_layer_heights(height, 150 * units.m, data, bottom=0 * units.m)
    assert_array_almost_equal(z, [0., 100., 150.] * units.m, 6)
    assert_array_almost_equal(d, [1., 2., 2.5] * units.K, 6)
    with pytest.raises(ValueError, match='same length'):
        get_layer_heights(height, 150 * units.m, data[:2])


def test_find_bounding_indices_direction_and_missing():
    """Test search direction and the flag for values that are never crossed."""
    arr = np.array([[1], [3], [1]])
    above, below, good = find_bounding_indices(arr, [2, 5], axis=0)
    assert_array_equal(good, [[True], [False]])
    assert above[0][0, 0] == 1
    assert below[0][0, 0] == 0
    above, below, _ = find_bounding_indices(arr, [2], axis=0, from_below=False)
    assert above[0][0, 0] == 2
    assert below[0][0, 0] == 1


def test_lat_lon_grid_deltas_custom_dims():
    """Test that x_dim and y_dim handle transposed input."""
    lon, lat = np.meshgrid([0., 1., 3.], [40., 42.])
    dx, dy = lat_lon_grid_deltas(lon, lat)
    dx_t, dy_t = lat_lon_grid_deltas(lon.T, lat.T, x_dim=0, y_dim=1)
    assert_array_almost_equal(dx_t, dx.T, 6)
    assert_array_almost_equal(dy_t, dy.T, 6)
    with pytest.raises(ValueError, match='same number of dimensions'):
        lat_lon_grid_deltas(lon[0], lat)


def test_derivatives_uneven_spacing_quadratic():
    """Test both derivatives are exact for a quadratic on an uneven grid."""
    x = np.array([0., 1., 4., 9., 11.]) * units.m
    f = x**2
    assert_array_almost_equal(first_derivative(f, x=x), 2 * x, 8)
    assert_array_almost_equal(second_derivative(f, x=x), np.full(5, 2.) * units(''), 8)


@pytest.mark.parametrize('func', [first_derivative, second_derivative])
def test_derivative_argument_errors(func):
    """Test that exactly one of x and delta is required."""
    f = np.arange(4.)
    with pytest.raises(ValueError, match='Cannot specify both'):
        func(f, x=f, delta=1)
    with pytest.raises(ValueError, match='Must specify either'):
        func(f, delta=None, x=None)


@pytest.mark.parametrize('kwargs, match', [
    ({'deltas': (1, 1), 'coordinates': (1, 1)}, 'Cannot specify both'),
    ({'deltas': (1,)}, 'must match the number'),
    ({'deltas': (1,), 'axes': (0, 1)}, 'cannot be less than'),
    ({}, 'Must specify either')])
def test_gradient_argument_errors(kwargs, match):
    """Test invalid combinations of gradient arguments."""
    with pytest.raises(ValueError, match=match):
        gradient(np.ones((3, 3)), **kwargs)


def test_laplacian_selected_axis():
    """Test that the laplacian honors the axes argument."""
    y, x = np.mgrid[0:4, 0:5].astype(float)
    f = x**2 + 3 * y**2
    assert_array_almost_equal(laplacian(f, deltas=(1, 1)), np.full(f.shape, 8.), 8)
    assert_array_almost_equal(laplacian(f, axes=(1,), deltas=(1,)), np.full(f.shape, 2.), 8)


def test_vector_derivative_linear_field_values():
    """Test each component and its position for a linear Cartesian wind field."""
    y, x = np.mgrid[0:3, 0:4] * units.m
    u = (2 * x + 3 * y) / units.s
    v = (5 * x + 7 * y) / units.s
    result = vector_derivative(u, v, dx=1 * units.m, dy=1 * units.m)
    for component, expected in zip(result, (2, 3, 5, 7), strict=True):
        assert_array_almost_equal(component, np.full((3, 4), expected) / units.s, 8)


def test_geospatial_gradient_map_factors():
    """Test that map factors scale the matching gradient component."""
    y, x = np.mgrid[0:3, 0:4] * units.m
    f = (2 * x + 3 * y) / units.m * units.K
    one = np.ones((3, 4)) * units.dimensionless
    dfdx, dfdy = geospatial_gradient(f, dx=1 * units.m, dy=1 * units.m,
                                     parallel_scale=2 * one, meridional_scale=5 * one)
    assert_array_almost_equal(dfdx, np.full((3, 4), 4.) * units('K/m'), 8)
    assert_array_almost_equal(dfdy, np.full((3, 4), 15.) * units('K/m'), 8)


def test_grid_arguments_missing_and_bad_crs():
    """Test errors from missing grid spacing or a missing CRS for DataArray-free input."""
    f = np.ones((3, 3)) * units.K
    with pytest.raises(ValueError, match='Must provide dx/dy'):
        geospatial_gradient(f)
    lon = np.array([0., 1., 2.]) * units.degrees
    with pytest.raises(ValueError, match='CRS is missing or invalid'):
        geospatial_gradient(f, dx=1 * units.m, dy=1 * units.m, longitude=lon, latitude=lon)


def test_first_derivative_xarray_generic_coordinate():
    """Test a plain dimension coordinate is used for spacing and returns a DataArray."""
    da = xr.DataArray([0., 2., 8.], dims='s', coords={'s': ('s', [0., 1., 4.])},
                      attrs={'units': 'K'})
    result = first_derivative(da, axis='s')
    assert isinstance(result, xr.DataArray)
    assert_array_almost_equal(result.data, [2., 2., 2.] * units.K, 8)
    with pytest.raises(ValueError, match='Must specify either'):
        first_derivative(da.data)


def test_direction_conversion_edges():
    """Test negative angles, invalid level and unrecognized text."""
    assert angle_to_direction(-10 * units.degree) == 'UND'
    assert_array_equal(angle_to_direction([-10, 180] * units.degree, full=True),
                       ['Undefined', 'South'])
    with pytest.raises(ValueError, match='Level of complexity'):
        angle_to_direction(0 * units.degree, level=4)
    assert np.isnan(parse_angle('nowhere'))
    assert_almost_equal(parse_angle('north_north-east'), 22.5 * units.degree)


def test_peaks_with_nan_and_threshold():
    """Test persistence values ignore NaN and the IQR ratio filters peaks."""
    arr = np.array([[20., 1., 11., 1., 3., 1., 4., 1., 5., 1., 6., np.nan]])
    assert peak_persistence(arr) == [((0, 0), np.inf), ((0, 2), 10.), ((0, 10), 5.),
                                     ((0, 8), 4.), ((0, 6), 3.), ((0, 4), 2.)]
    assert list(find_peaks(arr)) == [[0], [0]]
    assert list(find_peaks(arr, iqr_ratio=0)) == [[0, 0], [0, 2]]
