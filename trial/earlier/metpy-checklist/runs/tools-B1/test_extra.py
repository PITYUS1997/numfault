"""Additional science checks for `metpy.calc.tools`."""
import numpy as np
from pyproj import CRS
import pytest

from metpy.calc import (angle_to_direction, azimuth_range_to_lat_lon, find_bounding_indices,
                        find_intersections, first_derivative, geospatial_gradient, get_layer,
                        get_layer_heights, gradient, lat_lon_grid_deltas, parse_angle,
                        peak_persistence, reduce_point_density, resample_nn_1d,
                        second_derivative, vector_derivative)
from metpy.calc.tools import nominal_lat_lon_grid_deltas
from metpy.testing import assert_array_almost_equal, assert_array_equal
from metpy.units import units


def _map_factor_fields():
    """Linear winds and map factors on a small grid, so finite differences are exact."""
    x = np.array([0., 100., 250., 450.]) * 1000
    y = np.array([0., 150., 300.]) * 1000
    xx, yy = np.meshgrid(x, y)
    u = units.Quantity(10 + 2e-5 * xx + 3e-5 * yy, 'm/s')
    v = units.Quantity(-7 + 5e-5 * xx - 4e-5 * yy, 'm/s')
    p = 1.2 + 4e-7 * yy + 1e-7 * xx  # parallel scale
    m = 0.9 + 6e-7 * xx + 2e-7 * yy  # meridional scale
    kwargs = {'dx': np.diff(x) * units.m, 'dy': np.diff(y) * units.m,
              'parallel_scale': p, 'meridional_scale': m}
    return u, v, p, m, kwargs


def test_vector_derivative_map_factor_terms():
    """Check all four tensor components including the metric terms."""
    u, v, p, m, kwargs = _map_factor_fields()
    dudx, dudy, dvdx, dvdy = vector_derivative(u, v, **kwargs)

    # Orthogonal curvilinear coordinates with scale factors h_x = 1/p, h_y = 1/m:
    # du/dx = p u_x - v (m/p) dp/dy,  dv/dx = p v_x + u (m/p) dp/dy
    # du/dy = m u_y + v (p/m) dm/dx,  dv/dy = m v_y - u (p/m) dm/dx
    px = m / p * 4e-7 / units.m
    py = p / m * 6e-7 / units.m
    s = units('1/s')
    assert_array_almost_equal(dudx, p * 2e-5 * s - v * px, 12)
    assert_array_almost_equal(dvdx, p * 5e-5 * s + u * px, 12)
    assert_array_almost_equal(dudy, m * 3e-5 * s + v * py, 12)
    assert_array_almost_equal(dvdy, m * -4e-5 * s - u * py, 12)


def test_vector_derivative_single_component_matches_full():
    """Asking for one component must still apply its correction (order is also kept)."""
    u, v, _, _, kwargs = _map_factor_fields()
    full = dict(zip(('du/dx', 'du/dy', 'dv/dx', 'dv/dy'),
                    vector_derivative(u, v, **kwargs), strict=True))
    for name, value in full.items():
        assert_array_almost_equal(vector_derivative(u, v, return_only=name, **kwargs),
                                  value, 12)
    dvdy, dudx = vector_derivative(u, v, return_only=('dv/dy', 'du/dx'), **kwargs)
    assert_array_almost_equal(dvdy, full['dv/dy'], 12)
    assert_array_almost_equal(dudx, full['du/dx'], 12)


def test_geospatial_gradient_uses_matching_scale():
    """The x gradient takes the parallel scale and y the meridional scale."""
    u, _, p, m, kwargs = _map_factor_fields()
    dfdx, dfdy = geospatial_gradient(u, **kwargs)
    assert_array_almost_equal(dfdx, p * 2e-5 * units('1/s'), 12)
    assert_array_almost_equal(dfdy, m * 3e-5 * units('1/s'), 12)


def test_geospatial_gradient_bad_crs():
    """Latitude and longitude without a CRS cannot be made projection-correct."""
    f = np.arange(9.).reshape(3, 3) * units.K
    d = np.array([1000., 1000.]) * units.m
    with pytest.raises(ValueError, match='CRS'):
        geospatial_gradient(f, dx=d, dy=d, latitude=np.arange(3.) * units.degrees,
                            longitude=np.arange(3.) * units.degrees)


def test_grid_deltas_swapped_dims_and_sphere_arc():
    """With (X, Y) ordering, dx runs along axis 0 and keeps its sign; dy along axis 1."""
    lon = np.array([30., 28., 25.])
    lat = np.array([0., 3., 7.])
    lon2d, lat2d = np.meshgrid(lon, lat, indexing='ij')
    dx, dy = lat_lon_grid_deltas(lon2d, lat2d, x_dim=0, y_dim=1)

    # Arc length on the PyProj sphere (R = 6370997 m): meridians and equator
    radius = 6370997.
    assert_array_almost_equal(dy, np.tile(radius * np.radians([3., 4.]), (3, 1)) * units.m, 3)
    assert_array_almost_equal(dx[:, 0], radius * np.radians([-2., -3.]) * units.m, 3)


def test_nominal_grid_deltas_signs_and_wgs84_default():
    """Descending coordinates give negative deltas; the default ellipsoid is WGS84."""
    lon = np.array([10., 7., 3.]) * units.degrees
    lat = np.array([2., 1., 0.]) * units.degrees
    dx, dy = nominal_lat_lon_grid_deltas(lon, lat)

    # dx is the equatorial arc, a = 6378137 m (WGS84)
    assert_array_almost_equal(dx, 6378137. * np.radians([-3., -4.]) * units.m, 3)
    # Published WGS84 length of one degree of latitude near the equator: 110.574 km
    assert_array_almost_equal(dy, [-110.574, -110.574] * units.km, 2)


def test_azimuth_range_cardinal_directions():
    """Azimuth is clockwise from north; kilometre ranges are converted."""
    radius = 6370997.  # PyProj sphere
    arc = np.degrees(500e3 / radius)
    lon, lat = azimuth_range_to_lat_lon(np.array([0., 90., 180., 270.]) * units.degrees,
                                        np.array([500.]) * units.km, 20., 0.)
    assert_array_almost_equal(lon[:, 0], [20., 20. + arc, 20., 20. - arc], 6)
    assert_array_almost_equal(lat[:, 0], [arc, 0., -arc, 0.], 6)


def test_derivatives_quantity_scalar_delta_along_axis():
    """A scalar delta with units applies along the chosen axis of a parabola."""
    x = np.arange(5) * 3.
    f = np.stack([x**2, 2 * x**2]) * units.K
    first = first_derivative(f, delta=3 * units.m, axis=1)
    second = second_derivative(f, delta=3 * units.m, axis=-1)
    # Analytic: d(a x^2)/dx = 2 a x, second derivative 2 a
    assert_array_almost_equal(first, np.stack([2 * x, 4 * x]) * units('K/m'), 8)
    assert_array_almost_equal(second, np.array([[2.] * 5, [4.] * 5]) * units('K/m^2'), 8)


@pytest.mark.parametrize('kwargs', [
    {'deltas': (1, 1), 'coordinates': (np.arange(3), np.arange(4))},
    {'deltas': (1,)},
    {'deltas': (1,), 'axes': (0, 1)},
    {}
])
def test_gradient_argument_errors(kwargs):
    """Ambiguous or incomplete position information is rejected."""
    with pytest.raises(ValueError):
        gradient(np.arange(12).reshape(3, 4), **kwargs)


def test_find_intersections_log_pressure():
    """With log_x the crossing is linear in ln(p), and its direction is reported."""
    p = np.array([1000., 700., 400.]) * units.hPa
    a = np.array([10., 4., -2.]) * units.degC
    b = np.array([7., 5., 3.]) * units.degC
    x, y = find_intersections(p, a, b, direction='decreasing', log_x=True)

    # a - b goes from 3 to -1, so the crossing is 3/4 of the way in ln(p)
    assert_array_almost_equal(x, [1000. * 0.7**0.75] * units.hPa, 6)
    assert_array_almost_equal(y, [5.5] * units.degC, 6)
    assert len(find_intersections(p, a, b, direction='increasing', log_x=True)[0]) == 0


def test_get_layer_default_depth():
    """The default layer is 100 hPa above the highest pressure, interpolated in ln(p)."""
    p = np.array([850., 1000., 950., 800.]) * units.hPa  # unsorted on purpose
    t = 30 * np.log(p.m) * units.K  # linear in ln(p), so interpolation is exact
    p_layer, t_layer = get_layer(p, t)
    assert_array_almost_equal(p_layer, [1000., 950., 900.] * units.hPa, 6)
    assert_array_almost_equal(t_layer, 30 * np.log([1000., 950., 900.]) * units.K, 6)


def test_get_layer_heights_unsorted_and_ragged():
    """Heights and data are sorted together; unequal lengths raise."""
    z = np.array([3000., 0., 2000., 1000.]) * units.m
    data = np.array([9., 0., 4., 1.]) * units('m/s')
    z_layer, d_layer = get_layer_heights(z, 1000 * units.m, data, bottom=500 * units.m)
    assert_array_almost_equal(z_layer, [500., 1000., 1500.] * units.m, 6)
    assert_array_almost_equal(d_layer, [0.5, 1., 2.5] * units('m/s'), 6)
    with pytest.raises(ValueError):
        get_layer_heights(z, 1000 * units.m, data[:-1])


def test_bounding_indices_first_axis():
    """Search along axis 0; columns that never cross the value are flagged."""
    data = np.array([[1000, 1000], [850, 900], [700, 800]])
    above, below, good = find_bounding_indices(data, [875], axis=0)
    assert_array_equal(good, [[True, True]])
    assert_array_equal(above[0], [[1, 2]])
    assert_array_equal(below[0], [[0, 1]])
    assert_array_equal(find_bounding_indices(data, [600], axis=0)[2], [[False, False]])


@pytest.mark.parametrize('radius, expected', [
    (0.999 * units.km, [True, True]),
    (1. * units.km, [True, False]),
    (1.001 * units.km, [True, False])
])
def test_reduce_point_density_radius_boundary(radius, expected):
    """Points closer than or at the radius are removed; units are converted to metres."""
    points = np.array([[0., 0.], [600., 800.]]) * units.m  # 3-4-5 triangle: 1 km apart
    assert_array_equal(reduce_point_density(points, radius), expected)


def test_resample_nn_no_duplicates():
    """Centers sharing a nearest neighbor yield that index once, in center order."""
    a = np.array([0., 10., 20., 30.])
    assert resample_nn_1d(a, [29., 9., 12., -5.]) == [3, 1, 0]


def test_angle_to_direction_sector_boundaries():
    """Each of the 16 sectors is 22.5 degrees wide, centred on its direction."""
    angles = np.array([11.2, 11.3, 348.7, 348.8, 731., -10.]) * units.degree
    assert_array_equal(angle_to_direction(angles), ['N', 'NNE', 'NNW', 'N', 'N', 'UND'])
    assert angle_to_direction(np.pi * units.radian) == 'S'
    # 8-point compass boundary is at 22.5 degrees
    assert angle_to_direction(22.4, level=2) == 'N'
    assert angle_to_direction(22.6, level=2) == 'NE'


def test_parse_angle_hyphen_and_unknown():
    """Hyphenated words parse; unknown text is missing, not zero (north)."""
    assert parse_angle('south-west') == 225 * units.degree
    assert np.isnan(parse_angle('up').m)


def test_peak_persistence_values_skip_nan():
    """Persistence is the drop from a peak to the saddle joining a higher one; NaN ignored."""
    arr = np.array([[9., 2., 6., np.nan, 1.]])
    # 6 merges with 9 at the saddle of 2; the lone 1 behind the NaN never merges
    assert peak_persistence(arr) == [((0, 0), np.inf), ((0, 2), 4.)]
