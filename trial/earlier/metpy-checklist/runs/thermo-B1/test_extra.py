"""Science checks for metpy.calc.thermo with independently derived expected values."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from metpy.calc import (brunt_vaisala_frequency, brunt_vaisala_frequency_squared,
                        brunt_vaisala_period, ccl, galvez_davison_index,
                        gradient_richardson_number, isentropic_interpolation, k_index,
                        mixed_layer, mixed_parcel, mixing_ratio_from_relative_humidity,
                        most_unstable_parcel, psychrometric_vapor_pressure_wet,
                        relative_humidity_from_mixing_ratio, saturation_mixing_ratio,
                        saturation_vapor_pressure, surface_based_cape_cin, sweat_index,
                        thickness_hydrostatic, wet_bulb_potential_temperature)
from metpy.units import units

# Textbook constants
RD = 287.05  # J/(kg K)
G = 9.80665  # m/s^2
EPS = 0.622
KAPPA = 2 / 7


def _sweat(td850=12., t500=-15., speed=(30., 45.), direction=(180., 260.)):
    return sweat_index([850, 500] * units.hPa, [20., t500] * units.degC,
                       [td850, -30.] * units.degC, speed * units.knots,
                       direction * units.degrees)


def _sweat_expected(td850, t500, f850, f500, shear):
    # Miller (1972): 12 Td850 + 20 (TT - 49) + 2 f850 + f500 + 125 (sin(dd) + 0.2)
    tt = 20 + td850 - 2 * t500
    return 12 * max(td850, 0) + 20 * max(tt - 49, 0) + 2 * f850 + f500 + shear


@pytest.mark.parametrize('td850,t500', [(12., -15.), (-4., -20.), (8., -5.)])
def test_sweat_terms_and_negative_clipping(td850, t500):
    """Negative Td850 and TT below 49 contribute zero, not negative values."""
    shear = 125 * (np.sin(np.deg2rad(80)) + 0.2)
    assert_allclose(np.ravel(_sweat(td850, t500).m),
                    _sweat_expected(td850, t500, 30, 45, shear))


@pytest.mark.parametrize('speed,direction,applies', [
    ((15, 45), (180, 260), True), ((14, 45), (180, 260), False),
    ((30, 15), (180, 260), True), ((30, 14), (180, 260), False),
    ((30, 45), (130, 260), True), ((30, 45), (129, 260), False),
    ((30, 45), (250, 300), True), ((30, 45), (251, 300), False),
    ((30, 45), (180, 210), True), ((30, 45), (180, 209), False),
    ((30, 45), (180, 310), True), ((30, 45), (180, 311), False),
    ((30, 45), (240, 220), False)])
def test_sweat_shear_term_conditions(speed, direction, applies):
    """The shear term applies only inside every published limit (limits inclusive)."""
    shear = 125 * (np.sin(np.deg2rad(direction[1] - direction[0])) + 0.2) if applies else 0
    assert_allclose(np.ravel(_sweat(speed=speed, direction=direction).m),
                    _sweat_expected(12, -15, *speed, shear))


@pytest.mark.parametrize('t500,r500,r950', [(-6., 0.002, 0.014), (-14., 0.004, 0.014),
                                            (-14., 0.001, 0.002)])
def test_gdi_by_hand(t500, r500, r950):
    """Each GDI term, computed from Galvez and Davison (2016)."""
    p = np.array([950., 850., 700., 500.])
    t = np.array([298., 291., 281., t500 + 273.15])
    r = np.array([r950, 0.010, 0.006, r500])
    th = t * (1000 / p)**KAPPA
    k = 2.69e6 / (1004.7 * t[1])
    a = th[0] * np.exp(k * r[0])
    b = (th[1] + th[2]) / 2 * np.exp(k * (r[1] + r[2]) / 2) - 10
    c = th[3] * np.exp(k * r[3]) - 10
    cbi = 6.5e-2 * (a - 303) * (c - 303) if a > 303 else 0
    mwi = -7 * max(t[3] - 263.15, 0)
    ii = 1.5 * min((t[0] - t[2]) + (b - a), 0)
    expected = cbi + mwi + ii + 18 - 9000 / (920 - 500)

    result = galvez_davison_index(p * units.hPa, t * units.K, r * units('kg/kg'),
                                  920 * units.hPa)
    assert_allclose(np.ravel(result.m), expected, rtol=2e-3, atol=0.05)


def test_saturation_vapor_pressure_auto_phase_switch():
    """Ice below the freezing point, liquid above; the two meet at 0 degC."""
    t = [-20, 0, 20] * units.degC
    auto = saturation_vapor_pressure(t, phase='auto').m_as('Pa')
    # Smithsonian Meteorological Tables: ice -20 degC 103.3 Pa; water 20 degC 2337 Pa
    assert_allclose(auto, [103.3, 611.2, 2337], rtol=3e-3)
    liquid = saturation_vapor_pressure(-20 * units.degC).m_as('Pa')
    assert_allclose(liquid, 125.4, rtol=5e-3)


def test_saturation_mixing_ratio_undefined_at_boiling():
    """Only points where es exceeds total pressure are missing."""
    with pytest.warns(UserWarning, match='undefined'):
        result = saturation_mixing_ratio([1000, 50] * units.hPa, [20, 40] * units.degC)
    # es(20 degC) = 23.37 hPa
    assert_allclose(result[0].m_as(''), EPS * 23.37 / (1000 - 23.37), rtol=3e-3)
    assert np.isnan(result[1])


def test_relative_humidity_mixing_ratio_over_ice():
    """WMO definition RH = e/es, with es over ice."""
    p, t = 700 * units.hPa, -20 * units.degC
    e = 0.6 * 1.033  # hPa, from ice es = 103.3 Pa
    w = mixing_ratio_from_relative_humidity(p, t, 60 * units.percent, phase='solid')
    assert_allclose(w.m_as(''), EPS * e / (700 - e), rtol=4e-3)
    rh = relative_humidity_from_mixing_ratio(p, t, w, phase='solid')
    assert_allclose(rh.m_as(''), 0.6, rtol=1e-6)


def test_psychrometric_formula_and_coefficient():
    """e = es(Tw) - A p (T - Tw), WMO psychrometer equation."""
    args = (900 * units.hPa, 25 * units.degC, 15 * units.degC)
    es_tw = 17.04  # hPa, Smithsonian table at 15 degC
    assert_allclose(psychrometric_vapor_pressure_wet(*args).m_as('hPa'),
                    es_tw - 6.21e-4 * 900 * 10, rtol=3e-3)
    result = psychrometric_vapor_pressure_wet(
        *args, psychrometer_coefficient=8e-4 / units.K)
    assert_allclose(result.m_as('hPa'), es_tw - 8e-4 * 900 * 10, rtol=3e-3)


def test_wet_bulb_potential_temperature_saturated_reference():
    """A saturated parcel at 1000 hPa has theta_w equal to its temperature."""
    t = [-10, 10, 28] * units.degC
    result = wet_bulb_potential_temperature([1000] * 3 * units.hPa, t, t)
    assert_allclose(result.m_as('degC'), [-10, 10, 28], atol=0.2)


def test_brunt_vaisala_unstable_and_neutral():
    """N^2 = g/theta dtheta/dz; no real frequency if unstable, no period if neutral."""
    z = [0, 500, 1000] * units.m
    unstable = [302, 300, 298] * units.K
    n2 = brunt_vaisala_frequency_squared(z, unstable)
    assert_allclose(n2.m, G / np.array([302, 300, 298]) * -0.004, rtol=1e-5)
    assert np.all(np.isnan(brunt_vaisala_frequency(z, unstable).m))
    assert np.all(np.isnan(brunt_vaisala_period(z, unstable).m))
    neutral = [300, 300, 300] * units.K
    z = [0, 512, 1024] * units.m  # spacing exact in binary, so no round-off
    assert_array_equal(brunt_vaisala_frequency(z, neutral).m, 0)
    assert np.all(np.isnan(brunt_vaisala_period(z, neutral).m))


def test_richardson_uses_both_wind_components():
    """Ri = (g/theta) dtheta/dz / ((du/dz)^2 + (dv/dz)^2)."""
    z = [0, 500, 1000] * units.m
    theta = [298, 300, 302] * units.K
    u = [2, 5, 8] * units('m/s')
    v = [9, 5, 1] * units('m/s')
    result = gradient_richardson_number(z, theta, u, v)
    expected = G / theta.m * 0.004 / (0.006**2 + 0.008**2)
    assert_allclose(result.m_as(''), expected, rtol=1e-5)


def test_isentropic_isothermal_atmosphere():
    """With constant T, Poisson's equation gives p = p0 (T/theta)^(1/kappa)."""
    p = [1000, 850, 700, 500, 300] * units.hPa
    t = np.full((5, 2), 260.) * units.K  # two identical columns
    levels = np.array([300., 280.])
    result = isentropic_interpolation(levels * units.K, p, t, temperature_out=True)
    # Output is sorted by increasing theta
    assert_allclose(result[0].m[:, 0], 1000 * (260 / levels[::-1])**3.5, rtol=1e-3)
    assert_allclose(result[1].m, 260, rtol=1e-4)
    with pytest.raises(ValueError, match='out of data bounds'):
        isentropic_interpolation([450] * units.K, p, t)
    # A surface below the ground (p > max pressure) is missing
    below = isentropic_interpolation([255, 300] * units.K, p, t)[0].m
    assert np.all(np.isnan(below[0]))
    assert np.all(np.isfinite(below[1]))


def test_mixed_layer_default_depth_and_mixed_parcel():
    """A 100 hPa mean of a field linear in p is its mid-layer value."""
    p = [1000, 950, 900, 850, 700] * units.hPa
    field = np.array([20., 17., 14., 11., 2.]) * units.g
    assert_allclose(mixed_layer(p, field)[0].m, 17)
    # Constant theta and mixing ratio: mixing changes nothing
    t = 300 * (p.m / 1000)**KAPPA * units.K
    w = 0.008
    e = p.m * w / (EPS + w)
    ln = np.log(e / 6.112)
    td = 243.5 * ln / (17.67 - ln) * units.degC  # Bolton (1980) inverse
    start_p, start_t, start_td = mixed_parcel(p, t, td, parcel_start_pressure=900 * units.hPa)
    assert start_p == 900 * units.hPa
    assert_allclose(start_t.m_as('K'), 300 * 0.9**KAPPA, rtol=1e-4)
    assert_allclose(start_td.m_as('degC'), td[2].m, atol=0.15)


def test_most_unstable_parcel_default_depth():
    """Levels more than 300 hPa above the surface are not candidates."""
    p = [1000, 850, 700, 600] * units.hPa
    t = [20, 18, 0, 10] * units.degC
    td = [10, 17, -10, 10] * units.degC
    _, temp, _, index = most_unstable_parcel(p, t, td)
    assert index == 1
    assert temp == 18 * units.degC
    deep = most_unstable_parcel(p, t, td, depth=450 * units.hPa)
    assert deep[3] == 3


def test_thickness_moist_subset():
    """Hypsometric equation with Tv = T (1 + w/eps) / (1 + w), over a sub-layer."""
    p = [1000, 900, 800, 700] * units.hPa
    t = np.full(4, 280.) * units.K
    w = np.full(4, 0.012) * units('kg/kg')
    tv = 280 * (1 + 0.012 / EPS) / 1.012
    result = thickness_hydrostatic(p, t, mixing_ratio=w, bottom=900 * units.hPa,
                                   depth=200 * units.hPa)
    assert_allclose(result.m_as('m'), RD / G * tv * np.log(900 / 700), rtol=1e-4)


def test_k_index_formula_in_celsius():
    """K = (T850 - T500) + Td850 - (T700 - Td700), George (1960)."""
    result = k_index([850, 700, 500] * units.hPa, [291, 280, 258] * units.K,
                     [286, 271, 240] * units.K)
    assert_allclose(result.m_as('degC'), (291 - 258) + (286 - 273.15) - (280 - 271))


def test_ccl_invalid_which_and_ordering():
    """'bottom' and 'top' are the first and last of all crossings; other values fail."""
    p = [1000, 900, 800, 700, 600, 500] * units.hPa
    t = [30, 8, 14, 0, -5, -12] * units.degC
    td = [12, 5, 2, -5, -15, -25] * units.degC
    all_p = ccl(p, t, td, which='all')[0]
    assert len(all_p) > 1
    assert ccl(p, t, td, which='bottom')[0] == all_p[0]
    assert ccl(p, t, td, which='top')[0] == all_p[-1]
    assert all_p[0] > all_p[-1]
    with pytest.raises(ValueError, match='Invalid option'):
        ccl(p, t, td, which='middle')


def test_surface_cape_cin_skips_missing_level():
    """A NaN level is dropped, not treated as zero; CIN is never positive."""
    p = np.array([1000, 925, 850, 700, 500, 300, 200.]) * units.hPa
    t = np.array([30, 23, 18, 5, -17, -48, -40.]) * units.degC
    td = np.array([22, 19, 15, -2, -25, -55, -70.]) * units.degC
    keep = [0, 1, 2, 4, 5, 6]
    expected = surface_based_cape_cin(p[keep], t[keep], td[keep])
    gappy = t.m.copy()
    gappy[3] = np.nan
    cape, cin = surface_based_cape_cin(p, gappy * units.degC, td)
    assert_allclose(cape.m, expected[0].m)
    assert_allclose(cin.m, expected[1].m)
    assert cape.m > 0
    assert cin.m <= 0
