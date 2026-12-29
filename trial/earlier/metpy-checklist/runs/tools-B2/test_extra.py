"""Additional science checks for `metpy.calc.tools`."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pyproj import CRS

from metpy.calc import (angle_to_direction, azimuth_range_to_lat_lon, find_intersections,
                        find_peaks, first_derivative, geospatial_gradient, get_layer,
                        lat_lon_grid_deltas, peak_persistence,
                        reduce_point_density, second_derivative, vector_derivative)
from metpy.units import units

# Radius of the default spherical ellipsoid (PROJ "sphere")
R = 6370997.0


def test_vector_derivative_solid_body_rotation():
    """Solid body rotation u = U cos(lat) has vorticity 2 U sin(lat) / a (textbook)."""
    lon = np.arange(-100., -89., 1.) * units.degree
    lat = np.arange(30., 50.1, 0.5) * units.degree
    u = 40 * np.cos(lat.m_as('radian'))[:, None] * np.ones(lon.size) * units('m/s')
    v = np.zeros(u.shape) * units('m/s')

    dudx, dudy, dvdx, dvdy = vector_derivative(
        u, v, longitude=lon, latitude=lat, crs=CRS(f'+proj=latlon +R={R}'))

    expected = 2 * 40 * np.sin(lat.m_as('radian')) / R
    assert_allclose((dvdx - dudy).m_as('1/s')[1:-1, 3], expected[1:-1], rtol=1e-3)
    assert_allclose((dudx + dvdy).m_as('1/s'), 0, atol=1e-12)


def test_vector_derivative_uniform_southerly_converges():
    """Uniform v on a sphere has divergence -v tan(lat) / a (meridian convergence)."""
    lon = np.arange(-100., -89., 1.) * units.degree
    lat = np.arange(30., 50.1, 0.5) * units.degree
    v = np.full((lat.size, lon.size), 15.) * units('m/s')
    u = np.zeros(v.shape) * units('m/s')

    dudx, dvdy = vector_derivative(u, v, longitude=lon, latitude=lat,
                                   crs=CRS(f'+proj=latlon +R={R}'),
                                   return_only=('du/dx', 'dv/dy'))

    expected = -15 * np.tan(lat.m_as('radian')) / R
    assert_allclose((dudx + dvdy).m_as('1/s')[1:-1, 3], expected[1:-1], rtol=1e-3)


def test_vector_derivative_scale_factor_varying_in_x():
    """Curvilinear covariant derivative with scale factors h_x = 1/p, h_y = 1/m."""
    x = np.arange(4) * 1000.
    m = np.tile(1.2 + 1e-4 * x, (3, 1)) * units.dimensionless
    p = np.full((3, 4), 0.8) * units.dimensionless
    u = np.full((3, 4), 7.) * units('m/s')
    v = np.full((3, 4), -3.) * units('m/s')

    dudx, dudy, dvdx, dvdy = vector_derivative(
        u, v, dx=1000 * units.m, dy=1000 * units.m, parallel_scale=p, meridional_scale=m)

    # du/dy = v (p/m) dm/dx and dv/dy = -u (p/m) dm/dx; there is no p variation
    factor = 0.8 / m.m * 1e-4
    assert_allclose(dudy.m_as('1/s'), -3 * factor)
    assert_allclose(dvdy.m_as('1/s'), -7 * factor)
    assert_allclose(dudx.m_as('1/s'), 0, atol=1e-12)
    assert_allclose(dvdx.m_as('1/s'), 0, atol=1e-12)


def test_geospatial_gradient_scales_each_direction():
    """Map gradient is the grid gradient times the scale factor of its own direction."""
    x = np.arange(4) * 2000.
    y = np.arange(3) * 5000.
    f = (3e-3 * x + 4e-3 * y[:, None]) * units.K

    dfdy, dfdx = geospatial_gradient(
        f, dx=2 * units.km, dy=5 * units.km,
        parallel_scale=np.full(f.shape, 1.5) * units.dimensionless,
        meridional_scale=np.full(f.shape, 0.5) * units.dimensionless,
        return_only=('df/dy', 'df/dx'))

    assert_allclose(dfdx.m_as('K/m'), 4.5e-3)
    assert_allclose(dfdy.m_as('K/m'), 2e-3)


def test_lat_lon_grid_deltas_dateline_and_transposed():
    """Arc length R * angle, eastward across the dateline, with (X, Y) ordered input."""
    lon = np.array([[178., 178.], [-179., -179.], [-176., -176.]]) * units.degree
    lat = np.array([[0., -2.], [0., -2.], [0., -2.]]) * units.degree

    dx, dy = lat_lon_grid_deltas(lon, lat, x_dim=0, y_dim=1)

    assert_allclose(dx.m_as('m')[:, 0], R * np.radians(3), rtol=1e-8)
    assert_allclose(dy.m_as('m'), -R * np.radians(2), rtol=1e-8)


def test_azimuth_range_meridional_with_units():
    """Along a meridian on a sphere, latitude changes by range / R."""
    az = np.array([0, np.pi]) * units.radian
    rng = np.array([R * np.radians(3) / 1000]) * units.km

    lon, lat = azimuth_range_to_lat_lon(az, rng, -97., 35.)

    assert_allclose(lat[:, 0], [38., 32.], rtol=1e-8)
    assert_allclose(lon[:, 0], -97.)


def test_second_derivative_scalar_delta_with_units():
    """The second derivative of 3 x^2 is 6 everywhere, including both edges."""
    x = np.arange(5) * 4.
    f = np.tile(3 * x**2, (2, 1)) * units.K

    result = second_derivative(f, axis=1, delta=4 * units.m)

    assert_allclose(result.m_as('K/m^2'), 6)


def test_first_derivative_nan_stays_local():
    """NaN appears only where the three-point stencil uses the missing value."""
    x = np.array([0., 1., 3., 4., 7., 9., 12.])
    f = 5 * x
    f[3] = np.nan

    result = first_derivative(f, x=x)

    assert_array_equal(np.isnan(result), [False, False, True, True, True, False, False])
    assert_allclose(result[[0, 1, 5, 6]].m, 5)


def test_find_intersections_log_pressure():
    """Lines that are linear in ln(p) cross exactly where the algebra says."""
    p = np.array([1000., 800., 500., 300.]) * units.hPa
    a = 10 * np.log(p.m / 650) + 4
    b = np.full(p.size, 4.)

    x, y = find_intersections(p, a, b, direction='decreasing', log_x=True)

    assert_allclose(x.m_as('hPa'), [650.])
    assert_allclose(y.m, [4.])


def test_reduce_point_density_radius_is_inclusive():
    """Points at exactly the radius are dropped, just beyond it kept; units are converted."""
    points = np.array([0., 2., 4.001]) * units.km

    assert_array_equal(reduce_point_density(points, 2000 * units.m), [True, False, True])
    assert_array_equal(reduce_point_density(points, 1999 * units.m), [True, True, True])


def test_get_layer_unsorted_pressure_bounds():
    """A variable linear in ln(p) is recovered exactly at both interpolated bounds."""
    p = np.array([700., 1000., 600., 900., 800.]) * units.hPa
    data = np.log(p.m) * units.K

    p_layer, d_layer = get_layer(p, data, bottom=950 * units.hPa, depth=200 * units.hPa)

    assert_allclose(p_layer.m_as('hPa'), [950, 900, 800, 750])
    assert_allclose(d_layer.m_as('K'), np.log([950, 900, 800, 750]))


def test_angle_to_direction_sector_boundaries():
    """Each of the 16 compass sectors is 22.5 degrees wide; negative angles are undefined."""
    angles = np.array([11.2, 11.3, 33.7, 33.8, 348.7, 348.8, -5.]) * units.degree

    assert_array_equal(angle_to_direction(angles),
                       ['N', 'NNE', 'NNE', 'NE', 'NNW', 'N', 'UND'])


def test_peak_persistence_saddle():
    """Persistence of the lower peak is its height above the saddle; NaN is ignored."""
    arr = np.array([[1., 9., 3., 7., 2.],
                    [np.nan, 0., 0., 0., 0.]])

    result = peak_persistence(arr)

    assert result == [((0, 1), np.inf), ((0, 3), 4.)]


def test_peak_persistence_minima_mirrors_maxima():
    """Minima of -f are the maxima of f, with the same persistence."""
    arr = np.array([[1., 9., 3., 7., 2.],
                    [0., 0., 0., 0., 0.]])

    assert peak_persistence(-arr, maxima=False) == peak_persistence(arr)


def test_find_peaks_significance_threshold():
    """Only peaks above Q3 + ratio * IQR of the persistences are returned."""
    # Alternate peaks and zero saddles: persistences are inf, 30, 1, 1, 1, 1, 1, 1
    row = np.array([100., 0, 30, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    arr = row[None, :]

    # Q1 = 1, Q3 = percentile 75 = 1 + 0.25 * 29 = 8.25, IQR = 7.25
    y, x = find_peaks(arr, iqr_ratio=2)  # threshold 22.75
    assert (y, x) == ([0, 0], [0, 2])

    y, x = find_peaks(arr, iqr_ratio=4)  # threshold 37.25
    assert (y, x) == ([0], [0])
