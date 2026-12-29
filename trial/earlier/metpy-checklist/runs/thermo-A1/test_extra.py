"""Additional tests for metpy.calc.thermo."""
import numpy as np
import pytest

from metpy.calc import (ccl, cape_cin, dewpoint, dewpoint_from_specific_humidity, el,
                        equivalent_potential_temperature, InvalidSoundingError,
                        isentropic_interpolation, lcl, lfc, mixed_layer, mixed_parcel,
                        mixing_ratio, moist_lapse, most_unstable_cape_cin,
                        most_unstable_parcel, parcel_profile,
                        parcel_profile_with_lcl, parcel_profile_with_lcl_as_dataset,
                        potential_temperature, psychrometric_vapor_pressure_wet,
                        saturation_mixing_ratio, saturation_vapor_pressure,
                        surface_based_cape_cin, sweat_index, vapor_pressure)
from metpy.testing import assert_almost_equal, assert_array_almost_equal
from metpy.units import units


@pytest.fixture
def sounding():
    """Return a conditionally unstable sounding."""
    p = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150] * units.hPa
    t = [30, 23, 18, 8, -12, -24, -40, -50, -58, -60] * units.degC
    td = [22, 19, 15, 0, -22, -36, -52, -62, -70, -75] * units.degC
    return p, t, td


def test_saturation_vapor_pressure_phases():
    """Auto phase selects solid at/below the triple point and liquid above it."""
    t = [-20, 20] * units.degC
    auto = saturation_vapor_pressure(t, phase='auto')
    assert_almost_equal(auto[0], saturation_vapor_pressure(t[0], phase='solid'), 6)
    assert_almost_equal(auto[1], saturation_vapor_pressure(t[1], phase='liquid'), 6)
    assert (saturation_vapor_pressure(t[0], phase='solid')
            < saturation_vapor_pressure(t[0], phase='liquid'))


def test_saturation_vapor_pressure_bad_phase():
    """An unknown phase is rejected."""
    with pytest.raises(ValueError, match='not a valid option'):
        saturation_vapor_pressure(10 * units.degC, phase='gas')


def test_vapor_pressure_mixing_ratio_round_trip():
    """The vapor_pressure function inverts mixing_ratio."""
    p = [1000, 700, 300] * units.hPa
    e = [20, 5, 0.1] * units.hPa
    assert_array_almost_equal(vapor_pressure(p, mixing_ratio(e, p)), e, 6)


def test_dewpoint_from_specific_humidity_signatures():
    """Old and new call signatures agree; the old one warns."""
    p = 900 * units.hPa
    q = 0.01 * units('kg/kg')
    new = dewpoint_from_specific_humidity(p, q)
    with pytest.warns(PendingDeprecationWarning):
        old = dewpoint_from_specific_humidity(p, 20 * units.degC, q)
    assert_almost_equal(old, new, 8)
    w = q / (1 - q)
    assert_almost_equal(new, dewpoint(vapor_pressure(p, w)), 3)


def test_lcl_unused_arguments_warn():
    """The obsolete iteration arguments warn and have no effect."""
    args = (950 * units.hPa, 25 * units.degC, 18 * units.degC)
    with pytest.warns(PendingDeprecationWarning):
        result = lcl(*args, max_iters=1)
    assert_almost_equal(result[0], lcl(*args)[0], 8)


def test_parcel_profile_increasing_pressure_raises():
    """A sounding with increasing pressure is invalid."""
    with pytest.raises(InvalidSoundingError):
        parcel_profile([900, 950, 800] * units.hPa, 20 * units.degC, 10 * units.degC)


def test_moist_lapse_round_trip():
    """Going up then down a pseudoadiabat returns the starting temperature."""
    up = moist_lapse(500 * units.hPa, 20 * units.degC, reference_pressure=1000 * units.hPa)
    down = moist_lapse(1000 * units.hPa, up, reference_pressure=500 * units.hPa)
    assert_almost_equal(down, 20 * units.degC, 3)


def test_ccl_lies_on_environment_and_mixing_ratio_line(sounding):
    """At the CCL the surface mixing ratio saturates the environment temperature."""
    p, t, td = sounding
    ccl_p, ccl_t, t_conv = ccl(p, t, td)
    r_sfc = saturation_mixing_ratio(p[0], td[0])
    assert_almost_equal(saturation_mixing_ratio(ccl_p, ccl_t), r_sfc, 4)
    assert_almost_equal(potential_temperature(p[0], t_conv),
                        potential_temperature(ccl_p, ccl_t), 4)


def test_ccl_invalid_which(sounding):
    """An unknown selection option is rejected by ccl."""
    with pytest.raises(ValueError, match='Invalid option'):
        ccl(*sounding, which='middle')


@pytest.mark.parametrize('func', [lfc, el])
def test_lfc_el_invalid_which(sounding, func):
    """An unknown selection option is rejected by lfc and el."""
    p, t, td = sounding
    # Cap the boundary layer so that the LFC lies above the LCL
    t = [30, 23, 22, 8, -12, -24, -40, -50, -58, -60] * units.degC
    with pytest.raises(ValueError, match='Invalid option'):
        func(p, t, td, which='middle')


def test_surface_based_cape_cin_matches_manual_path(sounding):
    """Surface-based CAPE equals the explicit profile calculation."""
    p, t, td = sounding
    p_new, t_new, td_new, prof = parcel_profile_with_lcl(p, t, td)
    cape, cin = surface_based_cape_cin(p, t, td)
    expected_cape, expected_cin = cape_cin(p_new, t_new, td_new, prof)
    assert cape > 0 * units('J/kg')
    assert cin <= 0 * units('J/kg')
    assert_almost_equal(cape, expected_cape, 6)
    assert_almost_equal(cin, expected_cin, 6)


def test_cape_cin_no_lfc_is_zero():
    """A stable profile has neither CAPE nor CIN."""
    p = [1000, 850, 700, 500, 300] * units.hPa
    t = [10, 12, 8, -5, -25] * units.degC
    td = [-5, -10, -20, -35, -55] * units.degC
    cape, cin = surface_based_cape_cin(p, t, td)
    assert_almost_equal(cape, 0 * units('J/kg'), 8)
    assert_almost_equal(cin, 0 * units('J/kg'), 8)


def test_most_unstable_parcel_elevated():
    """An elevated warm moist layer is chosen and used for MUCAPE."""
    p = [1000, 925, 850, 700, 500, 300, 200] * units.hPa
    t = [10, 16, 20, 7, -14, -42, -58] * units.degC
    td = [0, 10, 18, -3, -25, -55, -70] * units.degC
    mu_p, mu_t, mu_td, index = most_unstable_parcel(p, t, td)
    theta_e = equivalent_potential_temperature(p[:4], t[:4], td[:4])
    assert index == np.argmax(theta_e.m) == 2
    assert_almost_equal(mu_p, p[2], 6)
    assert_almost_equal(mu_t, t[2], 6)
    assert_almost_equal(mu_td, td[2], 6)
    result = most_unstable_cape_cin(p, t, td)
    expected = surface_based_cape_cin(p[2:], t[2:], td[2:])
    assert_almost_equal(result[0], expected[0], 6)
    assert_almost_equal(result[1], expected[1], 6)


def test_mixed_layer_linear_variable():
    """The pressure-weighted mean of a linear variable is its midpoint value."""
    p = [1000, 975, 950, 900, 850] * units.hPa
    values = units.Quantity(p.m / 10, 'kelvin')
    mean, = mixed_layer(p, values, depth=100 * units.hPa)
    assert_almost_equal(mean, 95 * units.kelvin, 6)


def test_mixed_parcel_well_mixed_start_pressure(sounding):
    """A custom start pressure keeps the mixed potential temperature."""
    p = [1000, 950, 900, 850] * units.hPa
    theta = units.Quantity(np.full(4, 300.), 'kelvin')
    t = theta * (p / (1000 * units.hPa)).m_as('')**(2 / 7)
    td = t - 5 * units.delta_degC
    start_p, start_t, _ = mixed_parcel(p, t, td, parcel_start_pressure=950 * units.hPa)
    assert_almost_equal(start_p, 950 * units.hPa, 6)
    assert_almost_equal(potential_temperature(start_p, start_t), 300 * units.kelvin, 2)


def test_parcel_profile_with_lcl_dataset(sounding):
    """The dataset variant holds the same values as the tuple variant."""
    p, t, td = sounding
    p_new, t_new, td_new, prof = parcel_profile_with_lcl(p, t, td)
    ds = parcel_profile_with_lcl_as_dataset(p, t, td)
    assert_array_almost_equal(ds.isobaric.values, p_new.m, 6)
    assert_array_almost_equal(ds.ambient_temperature.data, t_new, 6)
    assert_array_almost_equal(ds.ambient_dew_point.data, td_new, 6)
    assert_array_almost_equal(ds.parcel_temperature.data, prof, 6)


def test_psychrometric_custom_coefficient():
    """A supplied psychrometer coefficient is used."""
    p = 1000 * units.hPa
    wet = 15 * units.degC
    result = psychrometric_vapor_pressure_wet(
        p, 20 * units.degC, wet, psychrometer_coefficient=1e-3 / units.kelvin)
    assert_almost_equal(result, saturation_vapor_pressure(wet) - 5 * units.hPa, 5)


def test_isentropic_interpolation_out_of_bounds():
    """Requesting a theta level above the data raises."""
    p = [1000, 850, 700] * units.hPa
    t = [20, 10, 0] * units.degC
    with pytest.raises(ValueError, match='out of data bounds'):
        isentropic_interpolation([500] * units.kelvin, p, t)


@pytest.mark.parametrize('dd850, dd500, f850, shear', [
    (180, 270, 20, 150),  # sin(90 deg) term applies
    (120, 270, 20, 0),    # 850 hPa direction out of range
    (180, 320, 20, 0),    # 500 hPa direction out of range
    (240, 220, 20, 0),    # backing wind
    (180, 270, 10, 0),    # weak 850 hPa wind
])
def test_sweat_index_shear_conditions(dd850, dd500, f850, shear):
    """The shear term applies only when every condition holds."""
    p = [850, 500] * units.hPa
    t = [10, -20] * units.degC
    td = [-5, -30] * units.degC
    speed = [f850, 40] * units.knots
    direction = [dd850, dd500] * units.deg
    # Td850 < 0 and total totals < 49, so only wind terms contribute
    result = sweat_index(p, t, td, speed, direction)
    assert_almost_equal(np.squeeze(result), 2 * f850 + 40 + shear, 6)
