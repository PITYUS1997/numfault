"""
Additional tests for pvlib.singlediode.

Expected values are computed here from the single diode equation (Bishop 1988,
Jain and Kapoor 2004, Batzelis 2017), not copied from the functions under test.
"""
import sys

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import brentq, minimize_scalar
from scipy.special import lambertw

from pvlib import singlediode as sd

from .conftest import chandrupatla, chandrupatla_available

METHODS = ['newton', 'brentq', chandrupatla]

# (IL [A], I0 [A], Rs [ohm], Rsh [ohm], nNsVth [V])
PARAMS = (6.0, 1e-9, 0.3, 300.0, 1.5)

# thin-film recombination and reverse bias breakdown terms switched on
EXTRA = dict(d2mutau=1.3, NsVbi=97.2, breakdown_factor=2e-3,
             breakdown_voltage=-60.0, breakdown_exp=3.0)


def _current(vd, il, i0, rs, rsh, a, d2mutau=0, NsVbi=np.inf,
             breakdown_factor=0., breakdown_voltage=-5.5, breakdown_exp=3.28):
    """Bishop's equation for the current at diode voltage vd."""
    i = il - i0 * (np.exp(vd / a) - 1) - vd / rsh
    if d2mutau:
        i -= il * d2mutau / (NsVbi - vd)
    if breakdown_factor:
        i -= (breakdown_factor * vd / rsh
              * (1 - vd / breakdown_voltage) ** -breakdown_exp)
    return i


def _solve(residual, lo=-50., hi=60.):
    return brentq(residual, lo, hi, xtol=1e-13)


def _reference(params, **extra):
    """i_sc, v_oc, v_mp, p_mp solved directly with scipy."""
    rs = params[2]

    def i_of(vd):
        return _current(vd, *params, **extra)

    vd_oc = _solve(i_of, 0.)
    vd_sc = _solve(lambda vd: vd - rs * i_of(vd), 0.)
    res = minimize_scalar(lambda vd: -(vd - rs * i_of(vd)) * i_of(vd),
                          bounds=(vd_sc, vd_oc), method='bounded',
                          options={'xatol': 1e-10})
    v_mp = res.x - rs * i_of(res.x)
    return i_of(vd_sc), vd_oc, v_mp, -res.fun


def test_estimate_voc_values():
    iph = [0.0, 1.0, 8.0]
    out = sd.estimate_voc(iph, 1e-9, 1.5)
    assert_allclose(out, [0.0, 1.5 * np.log(1e9 + 1), 1.5 * np.log(8e9 + 1)])


def test_bishop88_all_terms():
    vd = np.array([-20.0, 0.0, 15.0, 30.0])
    i, v, p = sd.bishop88(vd, *PARAMS, **EXTRA)
    expected_i = _current(vd, *PARAMS, **EXTRA)
    assert_allclose(i, expected_i, rtol=1e-12)
    assert_allclose(v, vd - expected_i * PARAMS[2], rtol=1e-12)
    assert_allclose(p, expected_i * (vd - expected_i * PARAMS[2]), rtol=1e-12)


def test_bishop88_gradients_match_finite_differences():
    vd = np.array([-4.0, 5.0, 25.0, 32.0])
    h = 1e-5

    # recombination on, reverse bias breakdown off
    def evaluate(x):
        return sd.bishop88(x, *PARAMS, d2mutau=EXTRA['d2mutau'],
                           NsVbi=EXTRA['NsVbi'], gradients=True)

    out, up, down = evaluate(vd), evaluate(vd + h), evaluate(vd - h)
    di = (up[0] - down[0]) / (2 * h)
    dv = (up[1] - down[1]) / (2 * h)
    dp = (up[2] - down[2]) / (2 * h)
    assert_allclose(out[3], di, rtol=1e-6)        # dI/dVd
    assert_allclose(out[4], dv, rtol=1e-6)        # dV/dVd
    assert_allclose(out[5], di / dv, rtol=1e-6)   # dI/dV
    assert_allclose(out[6], dp / dv, rtol=1e-6)   # dP/dV
    d2p = (up[6] - down[6]) / (2 * h)
    assert_allclose(out[7], d2p, rtol=1e-5)       # d2P/dV/dVd


@pytest.mark.parametrize('method', METHODS)
def test_solvers_with_recombination_and_breakdown_args(method):
    extra = dict(EXTRA, breakdown_factor=0.)
    i_sc, v_oc, v_mp, p_mp = _reference(PARAMS, **extra)
    assert_allclose(sd.bishop88_i_from_v(0., *PARAMS, **extra, method=method),
                    i_sc, rtol=1e-7)
    assert_allclose(sd.bishop88_v_from_i(0., *PARAMS, **extra, method=method),
                    v_oc, rtol=1e-7)
    mpp = sd.bishop88_mpp(*PARAMS, **extra, method=method)
    assert_allclose(mpp[1], v_mp, rtol=1e-6)
    assert_allclose(mpp[2], p_mp, rtol=1e-8)
    assert_allclose(mpp[0] * mpp[1], mpp[2], rtol=1e-12)


@pytest.mark.parametrize('method', METHODS)
def test_solvers_broadcast_2d_inputs(method):
    il = np.array([[1.0], [6.0]])
    rsh = np.array([[200.0], [300.0]])
    voltage = np.array([[0.0], [20.0]])
    i = sd.bishop88_i_from_v(voltage, il, 1e-9, 0.3, rsh, 1.5, method=method)
    assert i.shape == (2, 1)
    for k in range(2):
        v = voltage[k, 0]
        expected = _solve(lambda x: x - _current(
            v + 0.3 * x, il[k, 0], 1e-9, 0.3, rsh[k, 0], 1.5) , -1., 10.)
        assert_allclose(i[k, 0], expected, rtol=1e-7)
    v_back = sd.bishop88_v_from_i(i, il, 1e-9, 0.3, rsh, 1.5, method=method)
    assert_allclose(v_back, voltage, atol=1e-6)


@pytest.mark.parametrize('func', [sd.bishop88_i_from_v,
                                  sd.bishop88_v_from_i])
def test_method_name_case_insensitive_and_unknown(func):
    assert func(1.0, *PARAMS, method='BrentQ') == func(1.0, *PARAMS,
                                                       method='brentq')
    with pytest.raises(NotImplementedError, match="'bisect' isn't"):
        func(1.0, *PARAMS, method='Bisect')


def test_mpp_method_name_case_insensitive_and_unknown():
    assert_allclose(sd.bishop88_mpp(*PARAMS, method='NEWTON'),
                    sd.bishop88_mpp(*PARAMS, method='newton'))
    with pytest.raises(NotImplementedError, match="'bisect' isn't"):
        sd.bishop88_mpp(*PARAMS, method='bisect')


def test_chandrupatla_without_scipy_elementwise(monkeypatch):
    # a None entry in sys.modules makes the import raise ModuleNotFoundError
    monkeypatch.setitem(sys.modules, 'scipy.optimize.elementwise', None)
    msg = 'requires scipy v1.15'
    with pytest.raises(ImportError, match=msg):
        sd.bishop88_i_from_v(1.0, *PARAMS, method='chandrupatla')
    with pytest.raises(ImportError, match=msg):
        sd.bishop88_v_from_i(1.0, *PARAMS, method='chandrupatla')
    with pytest.raises(ImportError, match=msg):
        sd.bishop88_mpp(*PARAMS, method='chandrupatla')


@pytest.mark.skipif(not chandrupatla_available, reason="needs scipy 1.15")
def test_chandrupatla_full_output_arrays():
    il = np.array([2.0, 6.0])
    kwargs = dict(method='chandrupatla', method_kwargs={'full_output': True})
    rest = PARAMS[1:]
    v, (vd, result) = sd.bishop88_v_from_i(0., il, *rest, **kwargs)
    assert_allclose(vd, result.x)
    assert result.success.all()
    assert_allclose(v, vd)  # no voltage drop over Rs at zero current
    mpp, (vd_mp, result_mp) = sd.bishop88_mpp(il, *rest, **kwargs)
    assert result_mp.success.all()
    assert_allclose(mpp[1], vd_mp - mpp[0] * rest[1])
    # the caller's dict is left unchanged
    assert kwargs['method_kwargs'] == {'full_output': True}


def test_prepare_newton_inputs():
    user = {'maxiter': 7}
    x0, args, kwargs = sd._prepare_newton_inputs(2.0, (1.0, 3.0), user)
    assert x0 == 2.0 and args == (1.0, 3.0)
    assert kwargs == {'tol': 1e-6, 'maxiter': 7}
    assert user == {'maxiter': 7}
    x0, args, _ = sd._prepare_newton_inputs(2.0, ([1.0, 2.0, 3.0], 4.0), {})
    assert_allclose(x0, [2.0, 2.0, 2.0])
    assert all(isinstance(a, np.ndarray) for a in args)


def test_lambertw_v_from_i_mixed_shunt_and_overflow():
    il, i0, rs, _, a = PARAMS
    current = np.array([1.0, 1.0, 1.0])
    # infinite, ordinary and large (LambertW argument overflows) Rsh
    rsh = np.array([np.inf, 300.0, 1e5])
    out = sd._lambertw_v_from_i(current, il, i0, rs, rsh, a)
    expected = [_solve(lambda vd: _current(vd, il, i0, rs, r, a) - 1.0, 0.)
                - 1.0 * rs for r in rsh]
    assert_allclose(out, expected, rtol=1e-9)
    scalar = sd._lambertw_v_from_i(1.0, il, i0, rs, np.inf, a)
    assert isinstance(scalar, float)
    assert_allclose(scalar, a * np.log1p((il - 1.0) / i0) - rs, rtol=1e-12)


def test_lambertw_i_from_v_mixed_series_resistance():
    il, i0, _, rsh, a = PARAMS
    rs = np.array([0.0, 0.3, 2.0])
    out = sd._lambertw_i_from_v(30.0, il, i0, rs, rsh, a)
    expected = [_solve(lambda i: _current(30.0 + i * r, il, i0, r, rsh, a) - i,
                       -20., 10.) for r in rs]
    assert_allclose(out, expected, rtol=1e-9)


@pytest.mark.parametrize('as_array', [False, True])
def test_lambertw_points_and_ivcurve(as_array):
    il = np.array([2.0, 6.0]) if as_array else 6.0
    rest = PARAMS[1:]
    out = sd._lambertw(il, *rest, ivcurve_pnts=5)
    i_sc, v_oc, i_mp, v_mp, p_mp, i_x, i_xx, curve_i, curve_v = out
    for k, value in enumerate(np.atleast_1d(il)):
        ref_isc, ref_voc, ref_vmp, ref_pmp = _reference((value, *rest))

        def pick(x):
            return np.atleast_1d(x)[k]

        assert_allclose(pick(i_sc), ref_isc, rtol=1e-9)
        assert_allclose(pick(v_oc), ref_voc, rtol=1e-9)
        assert_allclose(pick(v_mp), ref_vmp, rtol=1e-6)
        assert_allclose(pick(p_mp), ref_pmp, rtol=1e-9)
        assert_allclose(pick(i_mp) * pick(v_mp), ref_pmp, rtol=1e-9)
        for current, voltage in [(pick(i_x), 0.5 * ref_voc),
                                 (pick(i_xx), 0.5 * (ref_voc + pick(v_mp)))]:
            vd = voltage + current * rest[1]
            assert_allclose(_current(vd, value, *rest), current, rtol=1e-8)
    expected_v = np.asarray(v_oc)[..., np.newaxis] * [0, .25, .5, .75, 1]
    assert_allclose(curve_v, expected_v)
    assert_allclose(curve_i[..., 0], i_sc)
    assert_allclose(curve_i[..., -1], 0., atol=1e-9)


def test_lambertw_golden_section_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, 'scipy.optimize.elementwise', None)
    il = np.array([2.0, 6.0])
    out = sd._lambertw(il, *PARAMS[1:])
    for k in range(2):
        _, _, v_mp, p_mp = _reference((il[k], *PARAMS[1:]))
        assert_allclose(out[3][k], v_mp, rtol=1e-6)
        assert_allclose(out[4][k], p_mp, rtol=1e-9)


def test_batzelis_values():
    il, i0, rs, rsh, a = PARAMS
    # Batzelis 2017, Eqs. 3-8
    w = lambertw(np.e * il / i0).real
    imp = il * (1 - 1 / w) - a * (w - 1) / rsh
    vmp = a * (w - 1) - rs * imp
    out = sd.batzelis(*PARAMS)
    assert_allclose(out['i_sc'], il / (1 + rs / rsh))
    assert_allclose(out['v_oc'], a * np.log(il / i0))
    assert_allclose(out['i_mp'], imp)
    assert_allclose(out['v_mp'], vmp)
    assert_allclose(out['p_mp'], imp * vmp)


def test_batzelis_series_index_and_night():
    index = pd.Index(['night', 'day'])
    rsh = pd.Series([np.inf, 300.0], index=index)
    out = sd.batzelis(np.array([0.0, 6.0]), 1e-9, 0.3, rsh, 1.5)
    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(index)
    assert list(out.columns) == ['p_mp', 'i_mp', 'v_mp', 'i_sc', 'v_oc']
    assert (out.loc['night'] == 0).all()
    assert_allclose(out.loc['day', 'i_sc'], 6.0 / (1 + 0.3 / 300.0))
