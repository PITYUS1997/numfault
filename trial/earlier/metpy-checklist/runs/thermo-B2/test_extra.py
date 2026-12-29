"""Science checks for metpy.calc.thermo: limits, special cases and missing values."""
import warnings

import numpy as np
import pytest

from metpy.calc import (brunt_vaisala_frequency, brunt_vaisala_period, cape_cin,
                        dewpoint_from_relative_humidity, galvez_davison_index,
                        gradient_richardson_number, k_index, mixed_layer, mixed_parcel,
                        moist_static_energy, saturation_mixing_ratio, sweat_index,
                        thickness_hydrostatic, thickness_hydrostatic_from_relative_humidity,
                        virtual_temperature_from_dewpoint, wet_bulb_potential_temperature)
from metpy.units import units

# Published constants used for the hand calculations
RD = 287.047  # J/(kg K)
G = 9.80665  # m/s^2
CPD = 1004.67  # J/(kg K)
LV = 2.50084e6  # J/kg
EPS = 0.622
KAPPA = 2 / 7


def _sweat(td850=20., t850=25., t500=-10., f850=20., f500=40., dd850=180., dd500=270.):
    return sweat_index([850, 500] * units.hPa, [t850, t500] * units.degC,
                       [td850, t500 - 10] * units.degC, [f850, f500] * units.knots,
                       [dd850, dd500] * units.degrees).m[0]


@pytest.mark.parametrize('kwargs, shear_applies', [
    ({'dd850': 130}, True), ({'dd850': 129}, False),
    ({'dd850': 250}, True), ({'dd850': 251}, False),
    ({'dd500': 210}, True), ({'dd500': 209}, False),
    ({'dd500': 310}, True), ({'dd500': 311}, False),
    ({'dd850': 230, 'dd500': 230}, False), ({'dd850': 240, 'dd500': 220}, False),
    ({'f850': 15}, True), ({'f850': 14}, False),
    ({'f500': 15}, True), ({'f500': 14}, False)])
def test_sweat_shear_term_conditions(kwargs, shear_applies):
    """Check the shear term limits of Miller (1972)."""
    args = {'f850': 20., 'f500': 40., 'dd850': 180., 'dd500': 270., **kwargs}
    # TT = (25 + 10) + (20 + 10) = 65
    expected = 12 * 20 + 20 * (65 - 49) + 2 * args['f850'] + args['f500']
    if shear_applies:
        expected += 125 * (np.sin(np.deg2rad(args['dd500'] - args['dd850'])) + 0.2)
    assert _sweat(**kwargs) == pytest.approx(expected)


def test_sweat_negative_terms_set_to_zero():
    """Miller (1972): negative Td850 and (TT - 49) terms are set to zero."""
    # TT = (5 + 10) + (-5 + 10) = 20; only wind terms remain (no shear: dd850 = 0)
    assert _sweat(td850=-5, t850=5, dd850=0) == pytest.approx(2 * 20 + 40)


def _gdi(t, r, surface=1000.):
    p = [950, 850, 700, 500] * units.hPa
    return galvez_davison_index(p, t * units.kelvin, r * units.dimensionless,
                                surface * units.hPa).m


def _gdi_by_hand(t, r, surface=1000.):
    """Galvez and Davison (2016), equations for CBI, MWI, II and TC."""
    p = np.array([950, 850, 700, 500.])
    th = t * (1000 / p)**KAPPA
    l0, t850 = 2.69e6, t[1]
    a = th[0] * np.exp(l0 * r[0] / (CPD * t850))
    b = (th[1] + th[2]) / 2 * np.exp(l0 * (r[1] + r[2]) / 2 / (CPD * t850)) - 10
    c = th[3] * np.exp(l0 * r[3] / (CPD * t850)) - 10
    cbi = 6.5e-2 * (a - 303) * (c - 303) if a > 303 else 0
    mwi = -7 * max(t[3] - 263.15, 0)
    ii = 1.5 * min((t[0] - t[2]) + (b - a), 0)
    return cbi + mwi + ii + 18 - 9000 / (surface - 500)


@pytest.mark.parametrize('t, r, surface', [
    # moist tropical column, warm 500 hPa (MWI active)
    ([298., 291., 282., 268.], [0.016, 0.012, 0.007, 0.002], 1000.),
    # cold, dry column: no column buoyancy, no mid-level warming
    ([280., 275., 266., 250.], [0.003, 0.002, 0.001, 0.0002], 850.),
    # strong low-level inversion
    ([290., 297., 283., 262.], [0.014, 0.004, 0.002, 0.001], 920.)])
def test_gdi_terms(t, r, surface):
    """Check each GDI term against the published equations."""
    t, r = np.array(t), np.array(r)
    assert _gdi(t, r, surface) == pytest.approx(_gdi_by_hand(t, r, surface), abs=0.05)


def test_k_index_missing_value_stays_missing():
    """A NaN dewpoint at 700 hPa must give a missing K index, only in that column."""
    p = np.array([[850, 850], [700, 700], [500, 500]]) * units.hPa
    t = np.array([[20., 20.], [8., 8.], [-12., -12.]]) * units.degC
    td = np.array([[15., 15.], [np.nan, 2.], [-20., -20.]]) * units.degC
    result = k_index(p, t, td).m
    assert np.isnan(result[0])
    # George (1960): (T850 - T500) + Td850 - (T700 - Td700)
    assert result[1] == pytest.approx(32 + 15 - 6)


def test_brunt_vaisala_stable_neutral_unstable():
    """N is real for stable, zero/undefined period for neutral, missing for unstable."""
    z = [0, 1000, 2000] * units.m
    theta = np.array([[300., 300., 300.],
                      [305., 300., 295.],
                      [310., 300., 290.]]) * units.kelvin
    n = brunt_vaisala_frequency(z, theta).m
    period = brunt_vaisala_period(z, theta).m
    expected = np.sqrt(G / 305 * 0.005)
    assert n[1, 0] == pytest.approx(expected, rel=1e-5)
    assert period[1, 0] == pytest.approx(2 * np.pi / expected, rel=1e-5)
    assert n[1, 1] == 0
    assert np.isnan(period[1, 1])
    assert np.isnan(n[1, 2])
    assert np.isnan(period[1, 2])


def test_richardson_uses_both_wind_components():
    """Ri = (g/theta) dtheta/dz / |dV/dz|^2, negative when unstable."""
    z = [0, 100, 200] * units.m
    theta = [302, 300, 298] * units.kelvin
    u = [0, 1, 2] * units('m/s')
    v = [0, -3, -6] * units('m/s')
    result = gradient_richardson_number(z, theta, u, v).m
    assert result[1] == pytest.approx(G / 300 * -0.02 / (0.01**2 + 0.03**2), rel=1e-5)


def test_wet_bulb_potential_temperature_saturated_and_cold_limit():
    """theta_w of saturated air at 1000 hPa is T; very cold air is returned as theta_e."""
    t = 20 * units.degC
    warm = wet_bulb_potential_temperature(1000 * units.hPa, t, t)
    assert warm.m_as('kelvin') == pytest.approx(293.15, abs=0.3)
    cold = wet_bulb_potential_temperature(1000 * units.hPa, 170 * units.kelvin,
                                          160 * units.kelvin)
    # Davies-Jones (2008): theta_w = theta_e for theta_e <= 173.15 K
    assert cold.m_as('kelvin') == pytest.approx(170, abs=0.01)


def test_saturation_mixing_ratio_boiling_and_missing():
    """Undefined above the boiling point; NaN input stays NaN."""
    p = [1013.25, 1013.25, 1013.25] * units.hPa
    t = [95, 105, np.nan] * units.degC
    with pytest.warns(UserWarning, match='undefined'):
        result = saturation_mixing_ratio(p, t).m
    assert np.isfinite(result[0]) and result[0] > 0
    assert np.isnan(result[1:]).all()


def test_rh_warning_threshold():
    """Only relative humidity above 120% warns."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dewpoint_from_relative_humidity(20 * units.degC, 1.2)
    with pytest.warns(UserWarning, match='>120%'):
        dewpoint_from_relative_humidity(20 * units.degC, 1.21)


def test_virtual_temperature_from_dewpoint_over_ice():
    """Frost point uses the ice saturation pressure (Smithsonian tables: 103.2 Pa at -20 C)."""
    result = virtual_temperature_from_dewpoint(500 * units.hPa, -20 * units.degC,
                                               -20 * units.degC, phase='solid')
    r = EPS * 103.2 / (50000 - 103.2)
    expected = 253.15 * (r + EPS) / (EPS * (1 + r))
    assert result.m_as('kelvin') == pytest.approx(expected, abs=0.005)


def test_mixed_parcel_from_well_mixed_layer():
    """Theta and mixing ratio are conserved for a parcel started above the surface."""
    p = np.arange(1000, 690, -25.) * units.hPa
    theta = 305.
    t = theta * (p.m / 1000)**KAPPA * units.kelvin
    # Constant mixing ratio: vapour pressure proportional to pressure
    e = p.m * 0.008 / (EPS + 0.008)
    # Inverse of Bolton (1980), eq. 10
    log_e = np.log(e / 6.112)
    td = 243.5 * log_e / (17.67 - log_e) * units.degC
    start, temp, dewp = mixed_parcel(p, t, td, parcel_start_pressure=900 * units.hPa,
                                     depth=200 * units.hPa)
    assert start == 900 * units.hPa
    assert temp.m_as('kelvin') == pytest.approx(theta * 0.9**KAPPA, abs=0.02)
    log_e = np.log(900 * 0.008 / (EPS + 0.008) / 6.112)
    assert dewp.m_as('degC') == pytest.approx(243.5 * log_e / (17.67 - log_e), abs=0.15)


def test_mixed_layer_with_bottom():
    """The mean of a field linear in pressure is its value at the middle of the layer."""
    p = [1000, 950, 900, 850, 800, 750] * units.hPa
    field = p.m / 10 * units.kelvin
    result, = mixed_layer(p, field, bottom=950 * units.hPa, depth=150 * units.hPa)
    assert result.m == pytest.approx(87.5)


def test_thickness_layer_with_moisture_ratio():
    """Hypsometric equation with virtual temperature over a chosen layer."""
    p = [1000, 900, 800, 700] * units.hPa
    t = np.full(4, 280.) * units.kelvin
    r = np.full(4, 0.01) * units.dimensionless
    result = thickness_hydrostatic(p, t, mixing_ratio=r, molecular_weight_ratio=0.5,
                                   bottom=900 * units.hPa, depth=200 * units.hPa)
    tv = 280 * (0.01 + 0.5) / (0.5 * 1.01)
    assert result.m_as('m') == pytest.approx(RD * tv / G * np.log(900 / 700), rel=1e-4)


def test_thickness_from_rh_layer():
    """bottom and depth select the layer; dry air gives the dry hypsometric thickness."""
    p = [1000, 900, 800, 700] * units.hPa
    t = np.full(4, 270.) * units.kelvin
    result = thickness_hydrostatic_from_relative_humidity(
        p, t, np.zeros(4) * units.dimensionless,
        bottom=900 * units.hPa, depth=100 * units.hPa)
    assert result.m_as('m') == pytest.approx(RD * 270 / G * np.log(9 / 8), rel=1e-4)


def test_moist_static_energy_percent_units():
    """h = cp T + g z + Lv q, with q converted from g/kg."""
    result = moist_static_energy(1500 * units.m, 285 * units.kelvin, 9 * units('g/kg'))
    expected = (CPD * 285 + G * 1500 + LV * 0.009) / 1000
    assert result.m_as('kJ/kg') == pytest.approx(expected, rel=1e-4)


def test_cape_cin_missing_level_is_dropped():
    """A missing level gives the same result as a sounding without it, never zero energy."""
    p = np.array([1000, 900, 800, 700, 600, 500, 400, 300, 200.])
    t = np.array([30, 21, 13, 5, -4, -13, -25, -40, -55.])
    td = np.array([22, 18, 10, 0, -10, -20, -32, -48, -65.])
    prof = np.array([30, 21.5, 17, 12, 5, -4, -16, -33, -56.])
    keep = np.arange(9) != 4
    expected = cape_cin(p[keep] * units.hPa, t[keep] * units.degC, td[keep] * units.degC,
                        prof[keep] * units.degC)
    t_nan = t.copy()
    t_nan[4] = np.nan
    cape, cin = cape_cin(p * units.hPa, t_nan * units.degC, td * units.degC,
                         prof * units.degC)
    assert cape.m > 500
    assert cape.m == pytest.approx(expected[0].m)
    assert cin.m == pytest.approx(expected[1].m)
    assert cin.m <= 0
