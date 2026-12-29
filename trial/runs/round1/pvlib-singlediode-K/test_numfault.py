"""
Additional tests for pvlib.singlediode.

Expected values come from the single diode equation itself (residuals and
closed-form limits) or from numerical derivatives, not from the solvers
under test.
"""
import sys

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pvlib import pvsystem
from pvlib.singlediode import (bishop88, bishop88_i_from_v, bishop88_mpp,
                               bishop88_v_from_i, batzelis, estimate_voc)

from .conftest import chandrupatla

ARGS = {'photocurrent': 6.0, 'saturation_current': 1e-9,
        'resistance_series': 0.3, 'resistance_shunt': 300.0, 'nNsVth': 1.5}
# recombination and reverse breakdown both switched on
EXTRA = {'d2mutau': 1.2, 'NsVbi': 60.0, 'breakdown_factor': 2e-3,
         'breakdown_voltage': -15.0, 'breakdown_exp': 3.0}

METHODS = ['newton', 'brentq', chandrupatla]


def _current(vd, photocurrent, saturation_current, resistance_shunt, nNsVth,
             d2mutau=0., NsVbi=np.inf, breakdown_factor=0.,
             breakdown_voltage=-5.5, breakdown_exp=3.28, **kwargs):
    """Single diode equation as written in the bishop88 docstring."""
    ohmic = vd / resistance_shunt
    return (photocurrent
            - saturation_current * (np.exp(vd / nNsVth) - 1)
            - ohmic
            - photocurrent * d2mutau / (NsVbi - vd)
            - breakdown_factor * ohmic
            * (1 - vd / breakdown_voltage)**(-breakdown_exp))


def test_estimate_voc_is_ideal_device_voc():
    iph = [1.0, 8.0, 0.0]  # list input is accepted
    out = estimate_voc(iph, 1e-9, 1.5)
    assert_allclose(out, 1.5 * np.log(np.array(iph) / 1e-9 + 1), rtol=1e-12)
    assert out[2] == 0.


def test_bishop88_all_loss_terms():
    vd = np.array([-10., -2., 0., 15., 30.])
    i, v, p = bishop88(vd, **ARGS, **EXTRA)
    expected_i = _current(vd, **ARGS, **EXTRA)
    expected_v = vd - expected_i * ARGS['resistance_series']
    assert_allclose(i, expected_i, rtol=1e-12)
    assert_allclose(v, expected_v, rtol=1e-12)
    assert_allclose(p, expected_i * expected_v, rtol=1e-12)


def test_bishop88_gradients_match_finite_differences():
    # breakdown is off here, only the recombination term is added
    extra = {'d2mutau': 1.2, 'NsVbi': 60.0}
    vd = np.array([-4., -1., 5., 20., 31.])
    h = 1e-5
    out = bishop88(vd, **ARGS, **extra, gradients=True)
    lo = bishop88(vd - h, **ARGS, **extra, gradients=True)
    hi = bishop88(vd + h, **ARGS, **extra, gradients=True)

    def diff(k):
        return (hi[k] - lo[k]) / (2 * h)

    di_dvd, dv_dvd, di_dv, dp_dv, d2p = out[3:]
    assert_allclose(di_dvd, diff(0), rtol=1e-6)
    assert_allclose(dv_dvd, diff(1), rtol=1e-6)
    assert_allclose(di_dv, diff(0) / diff(1), rtol=1e-6)
    assert_allclose(dp_dv, diff(2) / diff(1), rtol=1e-6)
    # last output is the derivative of dP/dV with respect to diode voltage
    assert_allclose(d2p, diff(6), rtol=1e-6)


@pytest.mark.parametrize('method', METHODS)
def test_i_from_v_and_v_from_i_broadcast_2d(method):
    iph = np.array([[2.0] * 3, [6.0] * 3])
    args = {**ARGS, 'photocurrent': iph}
    voltage = np.array([0., 10., 30.])
    i = bishop88_i_from_v(voltage, **args, method=method)
    assert i.shape == (2, 3)
    assert_allclose(i, _current(voltage + i * 0.3, **args), atol=1e-6)

    current = np.array([0., 0.5, 1.5])
    v = bishop88_v_from_i(current, **args, method=method)
    assert v.shape == (2, 3)
    assert_allclose(_current(v + current * 0.3, **args),
                    np.broadcast_to(current, (2, 3)), atol=1e-6)


@pytest.mark.parametrize('method', METHODS)
def test_bishop88_mpp_is_a_maximum(method):
    args = {**ARGS, 'photocurrent': np.array([0.5, 3.0, 9.0])}
    i_mp, v_mp, p_mp = bishop88_mpp(**args, method=method)
    assert_allclose(p_mp, i_mp * v_mp, rtol=1e-12)
    vd = v_mp + i_mp * args['resistance_series']
    assert_allclose(i_mp, _current(vd, **args), rtol=1e-9)
    for step in (-0.05, 0.05):
        assert np.all(bishop88(vd + step, **args)[2] < p_mp)


def test_newton_solutions_with_breakdown_in_reverse_bias():
    brk = {'breakdown_factor': 0.1, 'breakdown_voltage': -5.5,
           'breakdown_exp': 3.28}
    voltage = np.array([-4., -2., 0.])
    i = bishop88_i_from_v(voltage, **ARGS, **brk)
    assert_allclose(i, _current(voltage + i * 0.3, **ARGS, **brk), atol=1e-8)
    # current close to the photocurrent gives a negative terminal voltage
    v = bishop88_v_from_i(5.999, **ARGS, **brk)
    assert v < 0
    assert_allclose(_current(v + 5.999 * 0.3, **ARGS, **brk), 5.999,
                    atol=1e-8)


@pytest.mark.parametrize('func, extra', [
    (bishop88_i_from_v, {'voltage': 10.}),
    (bishop88_v_from_i, {'current': 1.}),
    (bishop88_mpp, {}),
])
def test_bishop88_method_name_handling(func, extra):
    upper = func(**extra, **ARGS, method='BrentQ')
    assert_allclose(upper, func(**extra, **ARGS, method='brentq'), rtol=0)
    with pytest.raises(NotImplementedError, match="'bisect'"):
        func(**extra, **ARGS, method='bisect')


@pytest.mark.parametrize('func, extra', [
    (bishop88_i_from_v, {'voltage': 10.}),
    (bishop88_v_from_i, {'current': 1.}),
    (bishop88_mpp, {}),
])
def test_chandrupatla_without_elementwise_raises(func, extra, monkeypatch):
    # a None entry in sys.modules makes the import fail as on old scipy
    monkeypatch.setitem(sys.modules, 'scipy.optimize.elementwise', None)
    with pytest.raises((ImportError, TypeError),
                       match='requires scipy v1.15|halted'):
        func(**extra, **ARGS, method='chandrupatla')


def test_lambertw_zero_series_resistance():
    args = {**ARGS, 'resistance_series': 0.}
    voltage = np.array([0., 10., 30.])
    i = pvsystem.i_from_v(voltage, **args, method='lambertw')
    assert_allclose(i, _current(voltage, **args), rtol=1e-12)


def test_lambertw_mixed_zero_and_nonzero_elements():
    # explicit and Lambert W branches used in the same call
    rs = np.array([0., 0.3, 0., 0.3])
    rsh = np.array([300., 300., np.inf, np.inf])
    args = {**ARGS, 'resistance_series': rs, 'resistance_shunt': rsh}
    i = pvsystem.i_from_v(20., **args, method='lambertw')
    assert_allclose(i, _current(20. + i * rs, **args), rtol=1e-10)
    v = pvsystem.v_from_i(2., **args, method='lambertw')
    assert_allclose(_current(v + 2. * rs, **args), 2., rtol=1e-10)


def test_lambertw_v_from_i_overflowing_argument():
    # exp(IL / (Gsh * a)) overflows a float for this large shunt resistance
    args = {**ARGS, 'resistance_shunt': 1e5}
    current = np.array([0., 3.])
    v = pvsystem.v_from_i(current, **args, method='lambertw')
    assert np.all(np.isfinite(v))
    assert_allclose(_current(v + current * 0.3, **args), current, atol=1e-8)


def test_lambertw_scalar_input_gives_float():
    i = pvsystem.i_from_v(10., **ARGS, method='lambertw')
    v = pvsystem.v_from_i(1., **ARGS, method='lambertw')
    assert type(i) is float
    assert type(v) is float


@pytest.mark.parametrize('iph', [6.0, np.array([2.0, 6.0])])
def test_lambertw_key_points_definitions(iph):
    args = {**ARGS, 'photocurrent': iph}
    out = pvsystem.singlediode(**args, method='lambertw')

    def current(v):
        return pvsystem.i_from_v(v, **args, method='lambertw')

    assert_allclose(out['i_sc'], current(0.))
    assert_allclose(current(out['v_oc']), 0., atol=1e-10)
    assert_allclose(out['i_x'], current(0.5 * out['v_oc']))
    assert_allclose(out['i_xx'], current(0.5 * (out['v_oc'] + out['v_mp'])))
    assert_allclose(out['p_mp'], out['v_mp'] * out['i_mp'])


def test_golden_section_fallback_for_old_scipy(monkeypatch):
    args = {**ARGS, 'photocurrent': np.array([2.0, 6.0])}
    expected = bishop88_mpp(**args, method='brentq')
    monkeypatch.setitem(sys.modules, 'scipy.optimize.elementwise', None)
    out = pvsystem.singlediode(**args, method='lambertw')
    assert_allclose(out['i_mp'], expected[0], rtol=1e-6)
    assert_allclose(out['v_mp'], expected[1], rtol=1e-6)
    assert_allclose(out['p_mp'], expected[2], rtol=1e-10)


def test_batzelis_short_circuit_and_voc_formulas():
    out = batzelis(**ARGS)
    assert_allclose(out['i_sc'], 6.0 / (1 + 0.3 / 300.0), rtol=1e-12)
    assert_allclose(out['v_oc'], 1.5 * np.log(6.0 / 1e-9), rtol=1e-12)
    assert_allclose(out['p_mp'], out['i_mp'] * out['v_mp'], rtol=1e-12)


def test_batzelis_series_with_night_keeps_index():
    index = pd.date_range('2020-06-01', periods=3, freq='12h', tz='UTC')
    args = {**ARGS, 'photocurrent': pd.Series([0., 6., 0.], index=index)}
    out = batzelis(**args)
    pd.testing.assert_index_equal(out.index, index)
    assert (out.iloc[[0, 2]] == 0).all().all()
    day = batzelis(**ARGS)
    for key, value in day.items():
        assert_allclose(out[key].iloc[1], value)
