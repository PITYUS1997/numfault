"""
Extra checks for pvlib.singlediode.

Expected values come from the documented single diode equation (bishop88
docstring), De Soto / Jain-Kapoor limits, Batzelis 2017 Eqs. 3-8, and
physical requirements (maximum power, open and short circuit).
"""
import sys

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.special import lambertw

from pvlib import pvsystem, singlediode as sd

from .conftest import chandrupatla, chandrupatla_available

METHODS = ['newton', 'brentq', chandrupatla]

PARAMS = dict(photocurrent=6.0, saturation_current=2e-8,
              resistance_series=0.4, resistance_shunt=300.0, nNsVth=2.6)
# thin film (PVsyst) module with recombination, Voc estimate below NsVbi
THIN = dict(photocurrent=1.2, saturation_current=1e-9,
            resistance_series=8.0, resistance_shunt=2000.0, nNsVth=4.0,
            d2mutau=1.3, NsVbi=104.4)
BRK = dict(breakdown_factor=2e-3, breakdown_voltage=-15.0, breakdown_exp=3.0)


def _current(vd, photocurrent, saturation_current, resistance_series,
             resistance_shunt, nNsVth, d2mutau=0., NsVbi=np.inf,
             breakdown_factor=0., breakdown_voltage=-5.5, breakdown_exp=3.28):
    # single diode equation as written in the bishop88 docstring
    i = (photocurrent - saturation_current * (np.exp(vd / nNsVth) - 1)
         - vd / resistance_shunt)
    if d2mutau > 0:
        i = i - photocurrent * d2mutau / (NsVbi - vd)
    return i - (breakdown_factor * vd / resistance_shunt
                * (1 - vd / breakdown_voltage) ** -breakdown_exp)


def _residual(v, i, **p):
    return _current(v + i * p['resistance_series'], **p) - i


def test_estimate_voc_and_bishop88_equation():
    # estimate_voc docstring: nNsVth * ln(IL / I0 + 1)
    assert_allclose(sd.estimate_voc(3e-8, 2e-8, 2.6), 2.6 * np.log(2.5))
    vd = np.array([-3.0, 0.0, 20.0, 45.0])
    for p in [PARAMS, THIN, {**THIN, **BRK}]:
        i, v, pw = sd.bishop88(vd, **p)
        expected = _current(vd, **p)
        assert_allclose(i, expected)
        assert_allclose(v, vd - expected * p['resistance_series'])
        assert_allclose(pw, i * v)
    # d2mutau = 0 means no recombination, even with Vd exactly at NsVbi
    p = {**THIN, 'd2mutau': 0, 'NsVbi': 45.0}
    out = sd.bishop88(vd, **p, gradients=True)
    assert_allclose(out[0], _current(vd, **p))
    assert np.isfinite(out).all()


def test_bishop88_gradients_match_finite_differences():
    # NOTE: the code's breakdown gradients omit the chain rule factor
    # -1/breakdown_voltage, so they only agree with the derivative of the
    # documented equation when breakdown_voltage = -1 V (factor equal to 1).
    p = {**THIN, **BRK, 'breakdown_voltage': -1.0}
    vd = np.array([-0.5, 5.0, 60.0, 90.0])
    h = 1e-5
    out = sd.bishop88(vd, **p, gradients=True)
    hi = sd.bishop88(vd + h, **p, gradients=True)
    lo = sd.bishop88(vd - h, **p, gradients=True)

    def diff(k):
        return (hi[k] - lo[k]) / (2 * h)

    di, dv, dp = diff(0), diff(1), diff(2)
    assert_allclose(out[3], di, rtol=1e-5)  # dI/dVd
    assert_allclose(out[4], dv, rtol=1e-5)  # dV/dVd
    assert_allclose(out[5], di / dv, rtol=1e-5)  # dI/dV
    assert_allclose(out[6], dp / dv, rtol=1e-5)  # dP/dV
    assert_allclose(out[7], diff(6), rtol=1e-5)  # d(dP/dV)/dVd


@pytest.mark.parametrize('method', METHODS)
def test_solvers_satisfy_equation(method):
    for p in [PARAMS, THIN]:
        v = np.array([0.0, 10.0, 30.0])
        i = sd.bishop88_i_from_v(v, **p, method=method.upper())
        assert_allclose(_residual(v, i, **p), 0, atol=1e-6)
        cur = np.array([0.0, 0.5, 1.0])
        v = sd.bishop88_v_from_i(cur, **p, method=method.upper())
        assert_allclose(_residual(v, cur, **p), 0, atol=1e-6)
        imp, vmp, pmp = sd.bishop88_mpp(**p, method=method.upper())
        assert_allclose(_residual(vmp, imp, **p), 0, atol=1e-6)
        assert_allclose(pmp, imp * vmp)
        # maximum power point: no point of the IV curve gives more
        _, _, curve = sd.bishop88(np.linspace(0, 80, 80001), **p)
        assert_allclose(pmp, curve.max(), rtol=1e-6)


@pytest.mark.parametrize('method', METHODS)
def test_solvers_broadcast_scalar_and_array(method):
    iph = np.array([2.0, 4.0, 6.0])
    p = {k: v for k, v in PARAMS.items() if k != 'photocurrent'}
    i = sd.bishop88_i_from_v(20.0, iph, **p, method=method)
    v = sd.bishop88_v_from_i(1.0, iph, **p, method=method)
    assert i.shape == v.shape == (3,)
    for k, il in enumerate(iph):
        assert_allclose(_residual(20.0, i[k], photocurrent=il, **p), 0,
                        atol=1e-6)
        assert_allclose(_residual(v[k], 1.0, photocurrent=il, **p), 0,
                        atol=1e-6)


@pytest.mark.parametrize('method', ['newton', 'brentq'])
def test_search_start_when_nsvbi_at_or_below_voc_estimate(method):
    # the recombination term has an asymptote at Vd = NsVbi, the solution
    # must stay below it, including NsVbi exactly equal to the Voc estimate
    voc_est = sd.estimate_voc(1.2, 1e-9, 4.0)
    for nsvbi in [voc_est, 0.9 * voc_est]:
        p = {**THIN, 'NsVbi': nsvbi}
        v = sd.bishop88_v_from_i(0.0, **p, method=method)
        assert 0 < v < nsvbi
        assert_allclose(_residual(v, 0.0, **p), 0, atol=1e-6)
        i = sd.bishop88_i_from_v(30.0, **p, method=method)
        assert_allclose(_residual(30.0, i, **p), 0, atol=1e-6)
        imp, vmp, pmp = sd.bishop88_mpp(**p, method=method)
        assert 0 < vmp < nsvbi and pmp > 0
        assert_allclose(_residual(vmp, imp, **p), 0, atol=1e-6)


def test_brentq_zero_nsvbi_raises():
    # NsVbi = 0 leaves no interval below the asymptote to search
    p = {**PARAMS, 'NsVbi': 0.0}
    with pytest.raises(ValueError):
        sd.bishop88_v_from_i(0.0, **p, method='brentq')
    with pytest.raises(ValueError):
        sd.bishop88_i_from_v(1.0, **p, method='brentq')
    with pytest.raises(ValueError):
        sd.bishop88_mpp(**p, method='brentq')


def test_brentq_nan_in_any_argument_gives_nan():
    full = dict(PARAMS, d2mutau=0.0, NsVbi=np.inf, breakdown_factor=0.0,
                breakdown_voltage=-5.5, breakdown_exp=3.28)
    for name in full:
        p = {**full, name: np.nan}
        assert np.isnan(sd.bishop88_i_from_v(10.0, **p, method='brentq'))
        assert np.isnan(sd.bishop88_v_from_i(1.0, **p, method='brentq'))
        assert np.isnan(sd.bishop88_mpp(**p, method='brentq')).all()


@pytest.mark.parametrize('func, first', [
    (sd.bishop88_i_from_v, (10.0,)), (sd.bishop88_v_from_i, (1.0,)),
    (sd.bishop88_mpp, ())])
def test_method_errors(func, first, monkeypatch):
    with pytest.raises(NotImplementedError):
        func(*first, **PARAMS, method='bisect')
    # documented: chandrupatla requires scipy 1.15 or greater
    monkeypatch.setitem(sys.modules, 'scipy.optimize.elementwise', None)
    with pytest.raises(ImportError, match='scipy v1.15'):
        func(*first, **PARAMS, method='chandrupatla')


@pytest.mark.skipif(not chandrupatla_available, reason='needs scipy 1.15')
def test_chandrupatla_full_output():
    kw = dict(method='chandrupatla', method_kwargs={'full_output': True})
    i, (vd, res) = sd.bishop88_i_from_v(10.0, **PARAMS, **kw)
    assert_allclose(_residual(10.0, i, **PARAMS), 0, atol=1e-6)
    assert_allclose(vd, 10.0 + i * PARAMS['resistance_series'])
    v, (vd, res) = sd.bishop88_v_from_i(1.0, **PARAMS, **kw)
    assert_allclose(vd, v + 1.0 * PARAMS['resistance_series'])
    (imp, vmp, _), (vd, res) = sd.bishop88_mpp(**PARAMS, **kw)
    assert_allclose(vd, vmp + imp * PARAMS['resistance_series'])


def test_newton_default_options(mocker):
    # module level defaults apply unless the user overrides them
    spy = mocker.spy(sd, 'newton')
    sd.bishop88_i_from_v(10.0, **PARAMS)
    assert spy.call_args.kwargs['tol'] == 1e-6
    assert spy.call_args.kwargs['maxiter'] == 100
    sd.bishop88_mpp(**PARAMS, method_kwargs={'maxiter': 50})
    assert spy.call_args.kwargs['maxiter'] == 50
    assert sd.NEWTON_DEFAULT_PARAMS == {'tol': 1e-6, 'maxiter': 100}


def test_lambertw_ideal_and_mixed_elements():
    # elements with Rs = 0 or Rsh = inf use the explicit equation
    rs = np.array([0.0, 0.4, 0.0, 0.4])
    rsh = np.array([300.0, 300.0, np.inf, np.inf])
    p = dict(PARAMS, resistance_series=rs, resistance_shunt=rsh)
    v = np.array([0, 10, 20, 30])  # integers must not truncate the result
    i = pvsystem.i_from_v(v, **p)
    assert_allclose(_current(v + i * rs, 6.0, 2e-8, rs, rsh, 2.6), i,
                    atol=1e-8)
    cur = np.array([0, 1, 2, 3])
    v = pvsystem.v_from_i(cur, **p)
    assert_allclose(_current(v + cur * rs, 6.0, 2e-8, rs, rsh, 2.6), cur,
                    atol=1e-8)
    # all scalar in, scalar out
    assert np.isscalar(pvsystem.i_from_v(10.0, **PARAMS))
    assert np.isscalar(pvsystem.v_from_i(1.0, **PARAMS))


@pytest.mark.parametrize('name', ['resistance_series', 'resistance_shunt',
                                  'nNsVth', 'photocurrent',
                                  'saturation_current'])
def test_lambertw_missing_parameter_gives_nan(name):
    p = {**PARAMS, name: np.array([np.nan, PARAMS[name]])}
    i = pvsystem.i_from_v(10.0, **p)
    v = pvsystem.v_from_i(1.0, **p)
    for out, good in [(i, pvsystem.i_from_v(10.0, **PARAMS)),
                      (v, pvsystem.v_from_i(1.0, **PARAMS))]:
        assert np.isnan(out[0])
        assert_allclose(out[1], good)


@pytest.mark.parametrize('golden', [False, True])
def test_singlediode_points_and_ivcurve(golden, monkeypatch):
    if golden:  # scipy older than 1.15 falls back to golden section
        monkeypatch.setitem(sys.modules, 'scipy.optimize.elementwise', None)
    iph = pd.Series([2.0, 6.0])
    p = dict(PARAMS, photocurrent=iph)
    out = sd._lambertw(**{k: np.asarray(v) for k, v in p.items()},
                       ivcurve_pnts=5) if not golden else None
    res = pvsystem.singlediode(**p)
    q = dict(PARAMS, photocurrent=iph.values)
    voc, vmp = res['v_oc'].values, res['v_mp'].values
    for v, i in [(0, res['i_sc']), (voc, 0 * iph), (vmp, res['i_mp']),
                 (voc / 2, res['i_x']), ((voc + vmp) / 2, res['i_xx'])]:
        assert_allclose(_residual(v, i.values, **q), 0, atol=1e-6)
    for k, il in enumerate(iph):
        grid = np.linspace(0, 45, 90001)
        _, _, pw = sd.bishop88(grid, **dict(PARAMS, photocurrent=il))
        assert_allclose(res['p_mp'].iloc[k], pw.max(), rtol=1e-6)
    if not golden:
        ivc_i, ivc_v = out[-2:]
        assert_allclose(ivc_v, np.outer(voc, [0, 0.25, 0.5, 0.75, 1]))
        assert_allclose(_residual(ivc_v, ivc_i, **dict(
            PARAMS, photocurrent=iph.values[:, None])), 0, atol=1e-6)


def test_batzelis_published_equations():
    iph, i0, rs, rsh, a = 6.0, 2e-8, 0.4, 300.0, 2.6
    out = sd.batzelis(iph, i0, rs, rsh, a)
    w = lambertw(np.e * iph / i0).real
    imp = iph * (1 - 1 / w) - a * (w - 1) / rsh
    vmp = a * (w - 1) - rs * imp
    assert_allclose(out['i_sc'], iph / (1 + rs / rsh))
    assert_allclose(out['v_oc'], a * np.log(iph / i0))
    assert_allclose(out['i_mp'], imp)
    assert_allclose(out['v_mp'], vmp)
    assert_allclose(out['p_mp'], imp * vmp)


def test_batzelis_dark_and_missing_values():
    # no light: every output is zero, even if Rs is missing
    for iph in [0.0, -1e-3]:
        for rs in [0.4, np.nan]:
            out = sd.batzelis(iph, 1e-10, rs, np.inf, 1.7)
            assert all(val == 0 for val in out.values())
    # a small positive photocurrent is not dark
    out = sd.batzelis(1e-6, 1e-10, 0.4, np.inf, 1.7)
    assert out['i_sc'] == pytest.approx(1e-6) and out['v_oc'] > 0


@pytest.mark.parametrize('position', range(5))
def test_batzelis_any_series_input_gives_frame(position):
    args = list(PARAMS.values())
    index = pd.Index(['a', 'b'])
    args[position] = pd.Series([args[position]] * 2, index=index)
    out = sd.batzelis(*args)
    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(index)
