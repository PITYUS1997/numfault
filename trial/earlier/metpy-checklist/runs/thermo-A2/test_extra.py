"""Additional behavior tests for `metpy.calc.thermo`."""
import numpy as np
import pytest

from metpy.calc import (brunt_vaisala_frequency, brunt_vaisala_period, cape_cin, ccl,
                        downdraft_cape, isentropic_interpolation, mixed_layer, mixed_parcel,
                        moist_lapse, most_unstable_cape_cin, most_unstable_parcel,
                        parcel_profile, parcel_profile_with_lcl, psychrometric_vapor_pressure_wet,
                        saturation_mixing_ratio, saturation_vapor_pressure,
                        specific_humidity_from_dewpoint, surface_based_cape_cin, sweat_index,
                        thickness_hydrostatic, virtual_temperature, wet_bulb_temperature)
from metpy.calc.exceptions import InvalidSoundingError
from metpy.constants import Rd, g
from metpy.testing import assert_almost_equal, assert_array_almost_equal
from metpy.units import units


@pytest.fixture
def sounding():
    """Return a conditionally unstable sounding."""
    p = [1000, 925, 850, 700, 500, 400, 300, 200] * units.hPa
    t = [30., 22, 16, 6, -14, -26, -42, -55] * units.degC
    td = [22., 19, 14, -2, -25, -38, -52, -70] * units.degC
    return p, t, td


def test_moist_lapse_is_reversible_and_accepts_unordered_reference():
    """Integrating away from and back to a reference recovers the temperature."""
    p = [1000, 850, 700, 500] * units.hPa
    up = moist_lapse(p, 20 * units.degC, reference_pressure=850 * units.hPa)
    assert_almost_equal(up[1], 20 * units.degC, 5)
    assert up[0] > up[1] > up[2] > up[3]
    back = moist_lapse(p[::-1], up[-1], reference_pressure=500 * units.hPa)
    assert_array_almost_equal(back, up[::-1], 3)


def test_parcel_profile_rejects_increasing_pressure():
    """A sounding whose pressure increases is invalid."""
    with pytest.raises(InvalidSoundingError, match='Pressure increases'):
        parcel_profile([1000, 850, 900] * units.hPa, 20 * units.degC, 10 * units.degC)


def test_parcel_profile_warns_on_duplicate_pressure():
    """Duplicate levels above the LCL warn and get identical temperatures."""
    p = [1000, 700, 500, 500] * units.hPa
    with pytest.warns(UserWarning, match='Duplicate pressure'):
        prof = parcel_profile(p, 20 * units.degC, 15 * units.degC)
    assert_almost_equal(prof[2], prof[3], 8)


def test_parcel_profile_with_lcl_inserts_one_level(sounding):
    """The LCL is inserted in order and all outputs stay aligned."""
    p, t, td = sounding
    new_p, new_t, new_td, prof = parcel_profile_with_lcl(p, t, td)
    assert len(new_p) == len(new_t) == len(new_td) == len(prof) == len(p) + 1
    assert np.all(np.diff(new_p.m) < 0)
    assert_array_almost_equal(prof[[0, -1]], parcel_profile(p, t[0], td[0])[[0, -1]], 4)


def test_surface_based_cape_cin_ignores_nans(sounding):
    """NaN levels are dropped before computing CAPE and CIN."""
    p, t, td = sounding
    expected = surface_based_cape_cin(p, t, td)
    with_nan = surface_based_cape_cin(
        np.insert(p.m, 3, 775) * p.units,
        units.Quantity(np.insert(t.m, 3, np.nan), 'degC'),
        units.Quantity(np.insert(td.m, 3, 5), 'degC'))
    assert expected[0] > 0 * units('J/kg')
    assert_array_almost_equal(with_nan[0], expected[0], 4)
    assert_array_almost_equal(with_nan[1], expected[1], 4)


def test_cape_cin_is_zero_for_stable_parcel(sounding):
    """A parcel always colder than the environment has no CAPE or CIN."""
    p, t, td = sounding
    profile = t.to('kelvin') - 20 * units.delta_degC
    cape, cin = cape_cin(p, t, td, profile)
    assert cape == 0 * units('J/kg')
    assert cin == 0 * units('J/kg')


def test_most_unstable_elevated_parcel():
    """The most unstable parcel can be aloft, and CAPE is computed from there."""
    p = [1000, 925, 850, 700, 500, 300, 200] * units.hPa
    t = [15, 22, 18, 8, -12, -42, -55] * units.degC
    td = [5, 20, 14, -5, -25, -55, -70] * units.degC
    mu_p, mu_t, mu_td, index = most_unstable_parcel(p, t, td)
    assert index == 1
    assert_array_almost_equal(
        [mu_p.m_as('hPa'), mu_t.m_as('degC'), mu_td.m_as('degC')], [925, 22, 20])
    cape, cin = most_unstable_cape_cin(p, t, td)
    expected = surface_based_cape_cin(p[1:], t[1:], td[1:])
    assert_almost_equal(cape, expected[0], 5)
    assert_almost_equal(cin, expected[1], 5)


def test_mixed_parcel_uniform_layer_at_other_start_pressure():
    """A well mixed layer keeps theta when moved to a chosen starting pressure."""
    p = [1000, 950, 900, 800] * units.hPa
    t = 300 * units.kelvin * (p / (1000 * units.hPa))**(2 / 7)
    td = [10, 9, 8, 0] * units.degC
    start_p, start_t, _ = mixed_parcel(p, t, td, parcel_start_pressure=900 * units.hPa)
    assert start_p == 900 * units.hPa
    assert_almost_equal(start_t, t[2], 2)


def test_mixed_layer_linear_in_pressure():
    """The mean of a variable linear in pressure is its midpoint value."""
    p = [1000, 975, 940, 900, 800] * units.hPa
    values = p.m * units.kelvin
    mean, = mixed_layer(p, values, depth=100 * units.hPa)
    assert_almost_equal(mean, 950 * units.kelvin, 6)


def test_thickness_layer_selection_with_mixing_ratio():
    """An isothermal moist layer follows the hypsometric equation."""
    p = [1000, 900, 800, 700, 600] * units.hPa
    t = np.full(5, 280) * units.kelvin
    w = np.full(5, 0.01) * units.dimensionless
    result = thickness_hydrostatic(p, t, w, bottom=900 * units.hPa, depth=200 * units.hPa)
    expected = Rd * virtual_temperature(t[0], w[0]) / g * np.log(900 / 700)
    assert_almost_equal(result, expected.to('m'), 3)


def test_downdraft_cape_length_mismatch_and_trace(sounding):
    """The downdraft trace runs from the surface to a saturated parcel aloft."""
    p, t, td = sounding
    with pytest.raises(ValueError):
        downdraft_cape(p, t[:-1], td)
    dcape, down_p, trace = downdraft_cape(p, t, td)
    assert dcape > 0 * units('J/kg')
    assert_array_almost_equal(down_p, p[:len(down_p)])
    assert np.all(np.diff(trace.m) > 0) or np.all(np.diff(trace.m) < 0)
    assert len(trace) == len(down_p)


def test_isentropic_interpolation_order_independent_and_errors():
    """Input level order does not matter and too high a theta level raises."""
    p = [1000, 850, 700, 500] * units.hPa
    t = np.array([290., 283, 275, 260]).reshape(-1, 1, 1) * units.kelvin
    levels = [305, 295] * units.kelvin
    result = isentropic_interpolation(levels, p, t, temperature_out=True)
    flipped = isentropic_interpolation(levels, p[::-1], t[::-1], temperature_out=True)
    assert_array_almost_equal(result[0], flipped[0], 5)
    assert_array_almost_equal(result[1], flipped[1], 5)
    assert result[0][0, 0, 0] > result[0][1, 0, 0]
    theta = result[1].m.ravel() * (1000 / result[0].m.ravel())**(2 / 7)
    assert_array_almost_equal(theta, [295, 305], 2)
    with pytest.raises(ValueError, match='out of data bounds'):
        isentropic_interpolation([500] * units.kelvin, p, t)


def test_wet_bulb_lies_between_dewpoint_and_temperature():
    """Wet bulb temperature is bounded by dewpoint and temperature."""
    p = [1000, 850, 700] * units.hPa
    t = [30, 15, 0] * units.degC
    td = [10, 5, -15] * units.degC
    wb = wet_bulb_temperature(p, t, td)
    assert np.all(wb > td)
    assert np.all(wb < t)


def test_ccl_which_options_agree():
    """The top and bottom CCL match the ends of the full list."""
    p = [1000, 925, 850, 700, 600, 500] * units.hPa
    t = [30, 22, 16, 4, -5, -15] * units.degC
    td = [15, 13, 8, -6, -15, -30] * units.degC
    every = ccl(p, t, td, which='all')
    top = ccl(p, t, td, which='top')
    bottom = ccl(p, t, td, which='bottom')
    for all_values, top_value, bottom_value in zip(every, top, bottom):
        assert_almost_equal(all_values[-1], top_value, 6)
        assert_almost_equal(all_values[0], bottom_value, 6)


@pytest.mark.parametrize('func', [
    lambda: saturation_vapor_pressure(280 * units.kelvin, phase='gas'),
    lambda: saturation_mixing_ratio(900 * units.hPa, 280 * units.kelvin, phase='gas'),
    lambda: specific_humidity_from_dewpoint(900 * units.hPa, 280 * units.kelvin,
                                            phase='gas')
])
def test_invalid_phase_raises(func):
    """An unknown phase is rejected."""
    with pytest.raises(ValueError, match='phase'):
        func()


def test_auto_phase_switches_at_triple_point():
    """The auto phase uses ice below freezing and liquid above."""
    t = [263.15, 283.15] * units.kelvin
    auto = saturation_vapor_pressure(t, phase='auto')
    assert_almost_equal(auto[0], saturation_vapor_pressure(t[0], phase='solid'), 6)
    assert_almost_equal(auto[1], saturation_vapor_pressure(t[1], phase='liquid'), 6)


def test_psychrometric_coefficient():
    """The psychrometer coefficient scales the wet bulb depression correction."""
    p, dry, wet = 1000 * units.hPa, 25 * units.degC, 15 * units.degC
    coeff = 1e-3 / units.kelvin
    result = psychrometric_vapor_pressure_wet(p, dry, wet, psychrometer_coefficient=coeff)
    expected = saturation_vapor_pressure(wet) - 10 * units.hPa
    assert_almost_equal(result, expected, 5)


def test_brunt_vaisala_unstable_layers():
    """Unstable layers have NaN frequency and period."""
    z = [0, 1000, 2000] * units.m
    theta = [310, 305, 300] * units.kelvin
    assert np.all(np.isnan(brunt_vaisala_frequency(z, theta)))
    assert np.all(np.isnan(brunt_vaisala_period(z, theta)))


def test_sweat_index_shear_term_requires_wind_speed():
    """The shear term is dropped when a wind is weaker than 15 knots."""
    p = [850, 500] * units.hPa
    t = [10, -10] * units.degC
    td = [-5, -30] * units.degC
    direction = [180, 270] * units.degree
    strong = sweat_index(p, t, td, [20, 40] * units.knots, direction)
    weak = sweat_index(p, t, td, [14, 40] * units.knots, direction)
    assert_almost_equal(strong, 2 * 20 + 40 + 125 * 1.2, 5)
    assert_almost_equal(weak, 2 * 14 + 40, 5)
