"""Checks that the lower/upper limits and thresholds in thermo.py are applied."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from metpy.calc import (brunt_vaisala_frequency, brunt_vaisala_period, cape_cin, el,
                        galvez_davison_index, isentropic_interpolation, parcel_profile,
                        saturation_mixing_ratio, saturation_vapor_pressure, sweat_index,
                        wet_bulb_potential_temperature)
import metpy.constants as mpconsts
from metpy.units import units


def _sweat(t850, td850, t500, speed=(20, 40), direction=(180, 240)):
    """SWEAT from a sounding with data exactly on 850 and 500 hPa."""
    return sweat_index([850, 500] * units.hPa, [t850, t500] * units.degC,
                       [td850, t500 - 10] * units.degC, speed * units.knot,
                       direction * units.degree).m


def _sweat_expected(t850, td850, t500, speed=(20, 40), shear=0):
    """Miller (1972) formula, as given in the sweat_index documentation."""
    tt = (t850 - t500) + (td850 - t500)
    return 12 * max(td850, 0) + 20 * max(tt - 49, 0) + 2 * speed[0] + speed[1] + shear


@pytest.mark.parametrize('td850', [-20, -1, 1])
def test_sweat_dewpoint_term_floor(td850):
    """The dewpoint term is zero for negative 850-hPa dewpoint."""
    shear = 125 * (np.sin(np.deg2rad(60)) + 0.2)
    assert_allclose(_sweat(15, td850, -30), _sweat_expected(15, td850, -30, shear=shear))


@pytest.mark.parametrize('t500', [-5, -14, -16])
def test_sweat_total_totals_term_floor(t500):
    """The total totals term is zero for TT below 49 (TT = 30, 48, 52 here)."""
    shear = 125 * (np.sin(np.deg2rad(60)) + 0.2)
    assert_allclose(_sweat(10, 10, t500), _sweat_expected(10, 10, t500, shear=shear))


@pytest.mark.parametrize('speed, direction', [
    ((20, 40), (120, 240)),  # dd850 below 130
    ((20, 40), (260, 300)),  # dd850 above 250
    ((20, 40), (180, 200)),  # dd500 below 210
    ((20, 40), (180, 320)),  # dd500 above 310
    ((20, 40), (240, 220)),  # no veering
    ((10, 40), (180, 240)),  # weak 850-hPa wind
    ((20, 10), (180, 240)),  # weak 500-hPa wind
])
def test_sweat_shear_term_conditions(speed, direction):
    """Failing any documented condition removes the shear term."""
    assert_allclose(_sweat(15, 10, -20, speed, direction),
                    _sweat_expected(15, 10, -20, speed))


@pytest.mark.parametrize('temperature, mixing', [
    # 950, 850, 700, 500 hPa (degC, kg/kg)
    ([30, 24, 12, -5], [0.018, 0.014, 0.009, 0.003]),   # moist, warm 500 hPa
    ([10, 2, -8, -20], [0.004, 0.003, 0.002, 0.0005]),  # dry, cold 500 hPa
    ([0, 8, 10, -12], [0.003, 0.003, 0.002, 0.001]),    # strong inversion
    ([35, 22, 2, -18], [0.016, 0.010, 0.004, 0.001]),   # steep lapse rate
])
def test_gdi_thresholds(temperature, mixing):
    """GDI from the Galvez and Davison (2016) equations, including each term's cutoff."""
    p = np.array([950., 850., 700., 500.])
    t950, t850, t700, t500 = np.array(temperature) + 273.15
    r950, r850, r700, r500 = mixing
    th950, th850, th700, th500 = ((np.array(temperature) + 273.15)
                                  * (1000 / p)**mpconsts.kappa.m)
    k = 2.69e6 / (mpconsts.Cp_d.m_as('J/kg/K') * t850)
    a = th950 * np.exp(k * r950)
    b = (th850 + th700) / 2 * np.exp(k * (r850 + r700) / 2) - 10
    c = th500 * np.exp(k * r500) - 10
    cbi = 6.5e-2 * (a - 303) * (c - 303) if a > 303 else 0
    mwi = -7 * (t500 - 263.15) if t500 > 263.15 else 0
    ii = 1.5 * min((t950 - t700) + (b - a), 0)
    expected = cbi + mwi + ii + 18 - 9000 / (1000 - 500)

    result = galvez_davison_index(p * units.hPa, temperature * units.degC,
                                  mixing * units('kg/kg'), 1000 * units.hPa)

    assert_allclose(result.m, expected, rtol=1e-6)


def test_brunt_vaisala_unstable_and_neutral():
    """N is undefined for unstable air and the period is undefined unless N^2 > 0."""
    z = [0, 1, 2] * units.km

    unstable = [310, 305, 300] * units.K
    assert np.all(np.isnan(brunt_vaisala_frequency(z, unstable).m))
    assert np.all(np.isnan(brunt_vaisala_period(z, unstable).m))

    neutral = [300, 300, 300] * units.K
    assert_allclose(brunt_vaisala_frequency(z, neutral).m, 0)
    assert np.all(np.isnan(brunt_vaisala_period(z, neutral).m))


def test_cin_is_never_positive():
    """CIN is non-positive by definition, even with a warm parcel below the top LFC."""
    p = [1000, 900, 800, 700, 600, 500, 400, 300] * units.hPa
    parcel = [25, 18, 11, 3, -5, -15, -28, -44] * units.degC
    env = parcel - [0, 8, 8, -1, -1, 5, 5, -5] * units.delta_degC
    dewpoint = env - 1 * units.delta_degC

    cape, cin = cape_cin(p, env, dewpoint, parcel, which_lfc='top', which_el='top')

    assert cape.m > 0
    assert cin.m == 0


def test_el_ignores_crossing_below_lcl():
    """An equilibrium level cannot be below the LCL."""
    p = [1000, 950, 900, 850, 700, 500, 300] * units.hPa
    surface_t, surface_td = 30 * units.degC, 5 * units.degC
    parcel = parcel_profile(p, surface_t, surface_td)
    # Parcel warmer than the environment only near the ground (LCL is near 650 hPa)
    env = parcel.to('K') + [0, -2, -1, 2, 6, 12, 20] * units.delta_degC
    dewpoint = env - [25, 25, 25, 25, 25, 25, 25] * units.delta_degC

    pressure, temperature = el(p, env, dewpoint, parcel_temperature_profile=parcel)

    assert np.isnan(pressure.m)
    assert np.isnan(temperature.m)


def test_isentropic_below_ground_is_nan():
    """A surface below the data (higher pressure than any level) is not extrapolated."""
    p = [1000, 850, 700, 500] * units.hPa
    t = units.Quantity(np.array([290., 283., 275., 260.]).reshape(4, 1, 1), 'K')

    result = isentropic_interpolation([270, 300] * units.K, p, t)[0]

    assert np.isnan(result[0, 0, 0].m)
    assert 500 < result[1, 0, 0].m < 1000


def test_saturation_mixing_ratio_undefined_above_boiling():
    """No saturation mixing ratio exists once e_s reaches the total pressure."""
    t = [40, 60] * units.degC
    p = 100 * units.hPa
    with pytest.warns(UserWarning, match='undefined'):
        result = saturation_mixing_ratio(p, t)
    e_s = saturation_vapor_pressure(t[0])
    assert_allclose(result[0].m, (mpconsts.epsilon * e_s / (p - e_s)).m_as(''))
    assert_array_equal(np.isnan(result.m), [False, True])


def test_wet_bulb_potential_temperature_cold_limit():
    """Davies-Jones (2008): theta_w equals theta_e when theta_e <= 173.15 K."""
    result = wet_bulb_potential_temperature(1000 * units.hPa, 150 * units.K, 140 * units.K)

    # Vapor is negligible here, so theta_e is the dry potential temperature
    assert_allclose(result.m_as('K'), 150, rtol=1e-5)
