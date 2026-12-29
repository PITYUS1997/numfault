import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from pvlib import snow


def _series(values, freq='1h'):
    index = pd.date_range('2019-01-01 10:00', periods=len(values), freq=freq)
    return pd.Series(values, index=index)


def _coverage(snowfall, poa=0., temp=5., tilt=90, freq='1h', **kwargs):
    # at tilt=90 and the default coefficient, 0.197 slides off per hour
    snowfall = _series(snowfall, freq)
    poa = pd.Series(poa, index=snowfall.index, dtype=float)
    temp = pd.Series(temp, index=snowfall.index, dtype=float)
    return snow.coverage_nrel(snowfall, poa, temp, tilt, **kwargs)


def _townsend(**kwargs):
    # identical months, so the weighted effective snow equals each month's
    args = dict(
        snow_total=np.full(3, 25.4), snow_events=np.ones(3),
        surface_tilt=30, relative_humidity=np.full(3, 50.),
        temp_air=np.zeros(3), poa_global=np.full(3, 200000.),
        slant_height=2., lower_edge_height=1.)
    args.update(kwargs)
    return snow.loss_townsend(**args)


@pytest.mark.parametrize('freq,first,expected', [
    ('2h', 3., True),      # 1.5 cm/h
    ('2h', 1.5, False),    # 0.75 cm/h
    ('15min', .3, True),   # 1.2 cm/h
    ('15min', .2, False),  # 0.8 cm/h
])
def test_fully_covered_first_value_uses_frequency(freq, first, expected):
    covered = snow.fully_covered_nrel(_series([first, 0., 0.], freq))
    assert_series_equal(covered, _series([expected, False, False], freq))


def test_fully_covered_irregular_index_uses_each_interval():
    index = pd.DatetimeIndex(['2019-01-01 10:00', '2019-01-01 12:00',
                              '2019-01-01 12:30', '2019-01-01 15:30'])
    # first value has no interval; then 0.75, 1.2 and 0.9 cm/h
    snowfall = pd.Series([50., 1.5, .6, 2.7], index=index)
    covered = snow.fully_covered_nrel(snowfall)
    assert_series_equal(covered,
                        pd.Series([False, False, True, False], index=index))


def test_fully_covered_threshold_boundaries():
    snowfall = _series([2., 2.5, 2.5, 2.5])
    depth = _series([10., 3., 2.9, 3.1])
    covered = snow.fully_covered_nrel(
        snowfall, depth, threshold_snowfall=2., threshold_depth=3.)
    # snowfall must exceed its threshold; depth may equal its threshold
    assert_series_equal(covered, _series([False, True, False, True]))


def test_coverage_slide_needs_warm_enough_module():
    # limit is poa / -80 = -10 C, sliding only strictly above it
    result = _coverage([2., 0., 0., 0.], poa=800.,
                       temp=[-10., -10.1, -10., -9.9])
    assert_series_equal(result, _series([1., 1., 1., 1. - .197]))


def test_coverage_custom_slide_coefficients():
    # limit is 800 / -40 = -20 C; slide is 0.4 * sin(30) = 0.2 per hour
    result = _coverage([2., 0., 0.], poa=800., temp=-15., tilt=30,
                       can_slide_coefficient=-40.,
                       slide_amount_coefficient=.4)
    assert_series_equal(result, _series([1., .8, .6]))


def test_coverage_flat_surface_does_not_slide():
    result = _coverage([2., 0., 0.], tilt=0)
    assert_series_equal(result, _series([1., 1., 1.]))


def test_coverage_clipped_at_zero():
    result = _coverage([2., 0., 0., 0.], slide_amount_coefficient=.6)
    assert_series_equal(result, _series([1., .4, 0., 0.]))


def test_coverage_new_snow_restarts_sliding():
    result = _coverage([2., 0., 0., 2., 0.])
    assert_series_equal(
        result, _series([1., .803, .606, 1., .803]))


def test_coverage_first_snowfall_overrides_initial_coverage():
    result = _coverage([2., 0., 0.], initial_coverage=.3)
    assert_series_equal(result, _series([1., .803, .606]))


def test_coverage_thresholds_are_forwarded():
    depth = _series([5., 5., 5.])
    result = _coverage([3., 1.5, 0.], snow_depth=depth,
                       threshold_snowfall=2., threshold_depth=4.)
    # the 1.5 cm hour is not a new snowfall
    assert_series_equal(result, _series([1., .803, .606]))


def test_coverage_shallow_ground_snow_clears_row():
    depth = _series([5., 5., .5, 5.])
    result = _coverage([2., 0., 0., 0.], snow_depth=depth)
    # once cleared, the row stays clear without new snow
    assert_series_equal(result, _series([1., .803, 0., 0.]))


def test_dc_loss_nrel_rounds_up_to_whole_strings():
    coverage = np.array([0., .01, 1 / 3, .34, .99])
    result = snow.dc_loss_nrel(coverage, 3)
    np.testing.assert_allclose(result, [0., 1 / 3, 1 / 3, 2 / 3, 1.])


def test_townsend_effective_snow_fractional_events():
    # fewer than one event counts as one: 0.5 * S * (1 + 1) = S
    result = snow._townsend_effective_snow(
        np.array([10., 10., 10.]), np.array([.5, 4., 0.]))
    np.testing.assert_allclose(result, [10., 6.25, 0.])


def test_loss_townsend_previous_month_weighting():
    snow_total = np.array([0., 0., 25.4])
    result = _townsend(snow_total=snow_total,
                       snow_events=np.array([0., 0., 1.]),
                       lower_edge_height=0.)
    # zero clearance makes the ground term 1, so loss is linear in the
    # weighted snow: 1/3 of last month (wrapping around) + 2/3 of this month
    full = 5.7e4 * 10 * np.cos(np.radians(30))**2 * .5 / 273.15**2 / 200**.67
    np.testing.assert_allclose(result, [full / 3, 0., full * 2 / 3])


@pytest.mark.parametrize('angle', [25, 40, 55])
def test_loss_townsend_ground_interference(angle):
    # Townsend (2011) Eq. 3, evaluated by hand in inches, K and kWh/m^2
    cos_tilt = np.cos(np.radians(30))
    gamma = (2 * 39.37 * 10 * cos_tilt / (39.37**2 - 10**2)
             * 2 * np.tan(np.radians(angle)))
    expected = (5.7e4 * 10 * cos_tilt**2 * (1 - .51 * np.exp(-gamma)) * .5
                / 273.15**2 / 200**.67)
    result = _townsend(angle_of_repose=angle)
    np.testing.assert_allclose(result, np.full(3, expected))


def test_loss_townsend_string_factor_scales_loss():
    np.testing.assert_allclose(_townsend(string_factor=.75),
                               .75 * _townsend())


def test_loss_townsend_clipped_to_one():
    result = _townsend(poa_global=np.full(3, 1000.))
    np.testing.assert_allclose(result, np.ones(3))


def test_loss_townsend_front_side_fraction_applied_before_clip():
    # unclipped loss at 1 kWh/m^2 is above 2, so half of it still clips to 1
    result = _townsend(poa_global=np.full(3, 1000.), lower_edge_height=0.,
                       front_side_fraction=.5)
    np.testing.assert_allclose(result, np.ones(3))
