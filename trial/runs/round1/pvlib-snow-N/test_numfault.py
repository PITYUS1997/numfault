"""Boundary and limit checks for pvlib.snow.

Sources: the pvlib.snow docstrings; Marion et al. (2013) for the NREL model;
Townsend & Powers (2011), Eq. 3, for the Townsend model.
"""
import numpy as np
import pandas as pd
import pytest

from pvlib import snow
from pvlib.tools import cosd, sind, tand


def hourly(values, freq='1h'):
    index = pd.date_range('2019-01-01 10:00', periods=len(values), freq=freq)
    return pd.Series(values, index=index, dtype=float)


def townsend_eq3(se_cm, tilt=20., rh=80., temp=0., poa=350000.,
                 slant=2.54, edge=1.0, repose=40.):
    # Townsend & Powers (2011), Eq. 3, worked in inches, K and kWh/m2.
    # The 0.1 in^2 floor is from the model's author (comment in pvlib.snow).
    se = se_cm / 2.54
    d = max((edge * 39.37)**2 - se**2, 0.1)
    gamma = slant * 39.37 * se * cosd(tilt) / d * 2 * tand(repose)
    return (5.7e4 * se * cosd(tilt)**2 * (1 - 0.51 * np.exp(-gamma))
            * rh / 100 / (temp + 273.15)**2 / (poa / 1000)**0.67)


def townsend(total, events, tilt=20., rh=80., temp=0., poa=350000.,
             slant=2.54, edge=1.0, **kwargs):
    n = len(total)
    return snow.loss_townsend(
        np.array(total, dtype=float), np.array(events, dtype=float), tilt,
        np.full(n, rh), np.full(n, temp), np.full(n, poa), slant, edge,
        **kwargs)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_townsend_loss_capped_at_one():
    # physical limit: no more than all of the capacity can be lost
    for poa in [0., 100.]:
        actual = townsend([50.] * 3, [2] * 3, poa=poa)
        np.testing.assert_array_equal(actual, 1.)


def test_townsend_loss_not_negative():
    # physical limit: a loss cannot be negative, here for a module tilted
    # past vertical, where the ground interference term changes sign
    actual = townsend([50.] * 3, [2] * 3, tilt=120., edge=0.6)
    np.testing.assert_array_equal(actual, 0.)


@pytest.mark.parametrize('edge', [0., 0.25, 1.0])
def test_townsend_lower_edge_floor(edge):
    # one event per month, so effective snow equals the 30 cm total
    actual = townsend([30.] * 3, [1] * 3, edge=edge, slant=0.05)
    np.testing.assert_allclose(actual, townsend_eq3(30., edge=edge,
                                                    slant=0.05))


def test_townsend_angle_of_repose_and_factors():
    # string_factor and front_side_fraction are documented as multipliers
    actual = townsend([10.] * 3, [1] * 3, angle_of_repose=30,
                      string_factor=0.75, front_side_fraction=0.8)
    expected = townsend_eq3(10., repose=30.) * 0.75 * 0.8
    np.testing.assert_allclose(actual, expected)


def test_townsend_previous_month_weighting():
    # Townsend: weights 1/3 previous, 2/3 current; January follows December
    actual = townsend([0.] * 11 + [30.], [0] * 11 + [1])
    expected = np.zeros(12)
    expected[0] = townsend_eq3(10.)
    expected[11] = townsend_eq3(20.)
    np.testing.assert_allclose(actual, expected)


def test_townsend_effective_snow_fractional_events():
    # physical limit: effective snow cannot exceed the snow received, so
    # N is floored at 1; no events means no effective snow
    actual = snow._townsend_effective_snow(
        np.array([10., 10., 10., 10.]), np.array([0., 0.5, 1., 4.]))
    np.testing.assert_allclose(actual, [0., 10., 10., 6.25])


def test_fully_covered_snow_depth_at_threshold():
    # docstring: not covered only when depth is less than threshold_depth
    snowfall = hourly([5, 5, 5])
    actual = snow.fully_covered_nrel(snowfall, hourly([0.9, 1.0, 1.1]))
    assert actual.tolist() == [False, True, True]


@pytest.mark.parametrize('freq,hours', [('15min', 0.25), ('2h', 2.)])
def test_fully_covered_first_value_is_a_rate(freq, hours):
    # docstring: threshold_snowfall is an hourly rate [cm/hr]
    for rate, expected in [(0.8, False), (1.25, True)]:
        actual = snow.fully_covered_nrel(hourly([rate * hours] * 3, freq))
        assert actual.tolist() == [expected] * 3


def test_fully_covered_irregular_index():
    # first interval length is unknown; later rates use the actual gap
    index = pd.DatetimeIndex(['2019-01-01 10:00', '2019-01-01 12:00',
                              '2019-01-01 12:30'])
    actual = snow.fully_covered_nrel(pd.Series([50., 1.5, 0.75], index=index))
    assert actual.tolist() == [False, False, True]


def test_coverage_can_slide_boundary():
    # Marion et al.: slides only if T_air > G_poa / m, with m = -80
    temp = hourly([-5, -5, -5.1, -4.9])
    actual = snow.coverage_nrel(hourly([5, 0, 0, 0]), hourly([400] * 4),
                                temp, 30.)
    step = 0.197 * sind(30.)
    np.testing.assert_allclose(actual, [1, 1, 1, 1 - step])


def test_coverage_custom_coefficients():
    # docstring definitions of the two coefficients
    actual = snow.coverage_nrel(
        hourly([5, 0, 0]), hourly([400] * 3), hourly([-5] * 3), 90.,
        can_slide_coefficient=-40., slide_amount_coefficient=0.3)
    np.testing.assert_allclose(actual, [1, 0.7, 0.4])


def test_coverage_not_negative():
    # physical limit: covered fraction stays within 0 and 1
    actual = snow.coverage_nrel(hourly([5] + [0] * 7), hourly([400] * 8),
                                hourly([5] * 8), 90.,
                                slide_amount_coefficient=0.4)
    np.testing.assert_allclose(actual, [1, 0.6, 0.2, 0, 0, 0, 0, 0])


def test_coverage_snow_depth_threshold():
    # docstring: coverage is 0 only when depth is less than threshold_depth
    actual = snow.coverage_nrel(
        hourly([5, 0, 0]), hourly([0] * 3), hourly([-10] * 3), 30.,
        snow_depth=hourly([2.0, 1.0, 0.9]))
    np.testing.assert_allclose(actual, [1, 1, 0])


def test_coverage_initial_and_first_step():
    # initial_coverage holds at the start, unless new snow covers the row
    for first, expected in [(0, 0.4), (5, 1.0)]:
        actual = snow.coverage_nrel(
            hourly([first, 0, 0]), hourly([0] * 3), hourly([-10] * 3), 30.,
            initial_coverage=0.4)
        np.testing.assert_allclose(actual, [expected] * 3)


def test_dc_loss_partial_string():
    # Gilman et al. Eq. 11.8: a partly covered string is lost entirely
    actual = snow.dc_loss_nrel(np.array([0., 0.01, 1 / 3, 0.34, 1.]), 3)
    np.testing.assert_allclose(actual, [0, 1 / 3, 1 / 3, 2 / 3, 1])
