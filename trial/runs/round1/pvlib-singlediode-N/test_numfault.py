"""
Extra checks for pvlib/singlediode.py.

Expected values come from the single diode equation (Jain and Kapoor 2004),
Bishop (1988), Batzelis (2017) eqs. 3-8, and the documented behaviour.
"""
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.special import lambertw

from pvlib import pvsystem
from pvlib.singlediode import (bishop88, bishop88_i_from_v, bishop88_mpp,
                               bishop88_v_from_i, batzelis, estimate_voc)

from .conftest import chandrupatla_available

IL, I0, RS, RSH, A = 5.86405, 1.86e-8, 0.37, 335.73, 2.957
P = (IL, I0, RS, RSH, A)
METHODS = ['newton', 'brentq']
if chandrupatla_available:
    METHODS.append('chandrupatla')


def current_at(vd, il=IL, i0=I0, rsh=RSH, a=A, d2mutau=0, nsvbi=np.inf,
               k=0., vbr=-5.5, m=3.28):
    """Bishop (1988) single diode equation with Merten recombination term."""
    rec = il * d2mutau / (nsvbi - vd) if d2mutau else 0
    brk = k * vd / rsh * (1 - vd / vbr) ** (-m)
    return il - i0 * np.expm1(vd / a) - vd / rsh - rec - brk


def test_estimate_voc_and_bishop88_terms():
    vd = np.array([-3., 0., 10., 30.])
    kw = dict(d2mutau=1.2, NsVbi=54., breakdown_factor=2e-3,
              breakdown_voltage=-8., breakdown_exp=3.)
    i, v, p = bishop88(vd, *P, **kw)
    exp_i = current_at(vd, d2mutau=1.2, nsvbi=54., k=2e-3, vbr=-8., m=3.)
    assert_allclose(i, exp_i, rtol=1e-12)
    assert_allclose(v, vd - exp_i * RS, rtol=1e-12)
    assert_allclose(p, i * v)
    # ideal open circuit voltage, documented equation
    assert_allclose(estimate_voc(IL, I0, A), A * np.log(IL / I0 + 1))


def test_bishop88_gradients_match_finite_differences():
    vd = np.array([-3., 1., 20., 30.])
    kw = dict(d2mutau=1.2, NsVbi=40., breakdown_factor=0.,
              breakdown_voltage=-8., breakdown_exp=3.)
    h = 1e-5
    lo = bishop88(vd - h, *P, **kw, gradients=True)
    mid = bishop88(vd, *P, **kw, gradients=True)
    hi = bishop88(vd + h, *P, **kw, gradients=True)
    di = (hi[0] - lo[0]) / (2 * h)
    dv = (hi[1] - lo[1]) / (2 * h)
    assert_allclose(mid[3], di, rtol=1e-6)
    assert_allclose(mid[4], dv, rtol=1e-6)
    assert_allclose(mid[5], di / dv, rtol=1e-6)
    assert_allclose(mid[6], (hi[2] - lo[2]) / (hi[1] - lo[1]), rtol=1e-6)
    assert_allclose(mid[7], (hi[6] - lo[6]) / (2 * h), rtol=1e-5)


@pytest.mark.parametrize('method', METHODS)
def test_bishop88_solvers_satisfy_diode_equation(method):
    v = np.array([0., 15., 30.])
    i = bishop88_i_from_v(v, *P, method=method.upper())
    assert_allclose(i, current_at(v + i * RS), atol=1e-6)
    cur = np.array([0., 2., 5.])
    volt = bishop88_v_from_i(cur, *P, method=method.upper())
    assert_allclose(cur, current_at(volt + cur * RS), atol=1e-6)
    imp, vmp, pmp = bishop88_mpp(*P, method=method.upper())
    assert_allclose(pmp, imp * vmp)
    # power at neighbouring diode voltages cannot exceed the maximum
    vd = vmp + imp * RS + np.array([-0.01, 0.01])
    assert np.all((vd - current_at(vd) * RS) * current_at(vd) < pmp)


@pytest.mark.parametrize('method', METHODS)
def test_full_output(method):
    kw = dict(method=method, method_kwargs={'full_output': True})
    i, out = bishop88_i_from_v(10., *P, **kw)
    assert_allclose(i, bishop88_i_from_v(10., *P), atol=1e-6)
    assert len(out) == 2
    v, out = bishop88_v_from_i(2., *P, **kw)
    assert_allclose(v, bishop88_v_from_i(2., *P), atol=1e-6)
    assert len(out) == 2
    if method != 'chandrupatla':
        res, out = bishop88_mpp(*P, **kw)
        assert_allclose(res, bishop88_mpp(*P), rtol=1e-6)
        assert len(out) == 2


@pytest.mark.parametrize('nsvbi_factor', [0.8, 1.0, 1.2])
@pytest.mark.parametrize('method', ['newton', 'brentq'])
def test_builtin_voltage_each_side_of_voc(method, nsvbi_factor):
    # recombination term diverges at NsVbi, so physical solutions lie below it
    nsvbi = nsvbi_factor * estimate_voc(IL, I0, A)
    kw = dict(d2mutau=1.4, NsVbi=nsvbi, method=method)
    v = bishop88_v_from_i(0., *P, **kw)
    assert v < nsvbi
    assert_allclose(current_at(v, d2mutau=1.4, nsvbi=nsvbi), 0, atol=1e-5)
    i = bishop88_i_from_v(10., *P, **kw)
    assert_allclose(i, current_at(10. + i * RS, d2mutau=1.4, nsvbi=nsvbi),
                    atol=1e-6)
    imp, vmp, _ = bishop88_mpp(*P, **kw)
    assert 0 < vmp + imp * RS < nsvbi
    assert_allclose(imp, current_at(vmp + imp * RS, d2mutau=1.4, nsvbi=nsvbi),
                    atol=1e-6)


@pytest.mark.parametrize('func, args', [
    (bishop88_v_from_i, (0.,)), (bishop88_i_from_v, (0.,)),
    (bishop88_mpp, ())])
def test_zero_builtin_voltage_gives_empty_bracket(func, args):
    # NsVbi=0 limits the search to [0, 0]: brentq has no sign change there
    # except where the residual vanishes, so it must raise
    x = (30.,) if func is bishop88_i_from_v else args
    with pytest.raises(ValueError):
        func(*x, *P, NsVbi=0., method='brentq')


@pytest.mark.parametrize('position', range(6))
def test_brentq_nan_in_nan_out(position):
    for func, x in [(bishop88_v_from_i, [1.]), (bishop88_i_from_v, [10.]),
                    (bishop88_mpp, [])]:
        args = x + list(P)
        if position >= len(args):
            continue
        args[position] = np.nan
        res = func(*args, method='brentq')
        assert np.all(np.isnan(res))
        _, (root, info) = func(*args, method='brentq',
                               method_kwargs={'full_output': True})
        assert np.isnan(root)
        assert not info.item().converged


def test_newton_user_options_take_priority():
    with pytest.raises(RuntimeError):
        bishop88_v_from_i(2., *P, method_kwargs={'maxiter': 1, 'tol': 1e-12})
    for func, args in [(bishop88_v_from_i, (1.,)),
                       (bishop88_i_from_v, (1.,)), (bishop88_mpp, ())]:
        with pytest.raises(NotImplementedError):
            func(*args, *P, method='bisect')


@pytest.mark.parametrize('position', range(6))
def test_lambertw_nan_is_missing(position):
    for func in [pvsystem.i_from_v, pvsystem.v_from_i]:
        args = [1.] + list(P)
        args[position] = np.nan
        assert np.isnan(func(*args))
        arr = [np.array([x, x]) for x in [1.] + list(P)]
        arr[position] = np.array([np.nan, arr[position][0]])
        out = func(*arr)
        assert np.isnan(out[0])
        assert np.isfinite(out[1])


@pytest.mark.parametrize('rs', [0., RS])
@pytest.mark.parametrize('rsh', [RSH, np.inf])
def test_lambertw_satisfies_diode_equation(rs, rsh):
    v = np.array([0, 10, 30])
    i = pvsystem.i_from_v(v, IL, I0, rs, rsh, A)
    assert_allclose(i, current_at(v + i * rs, rsh=rsh), atol=1e-8)
    cur = np.array([0, 2, 5])
    volt = pvsystem.v_from_i(cur, IL, I0, rs, rsh, A)
    assert_allclose(cur, current_at(volt + cur * rs, rsh=rsh), atol=1e-8)
    assert isinstance(pvsystem.i_from_v(10., IL, I0, rs, rsh, A), float)
    assert isinstance(pvsystem.v_from_i(1., IL, I0, rs, rsh, A), float)


def test_lambertw_v_from_i_overflow_branch():
    # small nNsVth and large Rsh make the Lambert W argument overflow
    v = pvsystem.v_from_i(0., 7., 6e-7, 0.1, 5000., 0.1)
    assert_allclose(current_at(v, il=7., i0=6e-7, rsh=5000., a=0.1), 0,
                    atol=1e-7)


def test_singlediode_points_and_curve():
    out = pvsystem.singlediode(*P)
    voc, vmp = out['v_oc'], out['v_mp']
    assert_allclose(current_at(voc), 0, atol=1e-8)
    for v, i in [(0, out['i_sc']), (vmp, out['i_mp']),
                 (0.5 * voc, out['i_x']), (0.5 * (voc + vmp), out['i_xx'])]:
        assert_allclose(i, current_at(v + i * RS), atol=1e-8)
    assert_allclose(out['p_mp'], vmp * out['i_mp'])
    assert_allclose([out['i_mp'], vmp, out['p_mp']], bishop88_mpp(*P),
                    rtol=1e-6)
    dark = pvsystem.singlediode(0., I0, RS, RSH, A)
    assert dark['v_oc'] == 0
    assert_allclose(dark['p_mp'], 0, atol=1e-10)


def test_batzelis_published_equations():
    for rsh in [RSH, np.inf]:
        out = batzelis(IL, I0, RS, rsh, A)
        w = lambertw(np.e * IL / I0).real
        imp = IL * (1 - 1 / w) - A * (w - 1) / rsh
        vmp = A * (w - 1) - RS * imp
        assert_allclose(out['i_sc'], IL / (1 + RS / rsh))
        assert_allclose(out['v_oc'], A * np.log(IL / I0))
        assert_allclose(out['i_mp'], imp)
        assert_allclose(out['v_mp'], vmp)
        assert_allclose(out['p_mp'], imp * vmp)


@pytest.mark.parametrize('rs', [RS, np.nan])
def test_batzelis_dark_is_zero(rs):
    # no light gives no output, whatever the other parameters
    out = batzelis(0., 1e-10, rs, np.inf, 1.7)
    for key in ['p_mp', 'i_mp', 'v_mp', 'i_sc', 'v_oc']:
        assert out[key] == 0


def test_batzelis_lit_with_missing_series_resistance():
    out = batzelis(IL, I0, np.nan, RSH, A)
    for key in ['p_mp', 'v_mp', 'i_sc']:
        assert np.isnan(out[key])
    assert_allclose(out['v_oc'], A * np.log(IL / I0))


@pytest.mark.parametrize('position', range(5))
def test_batzelis_pandas_index(position):
    args = list(P)
    index = pd.Index([7, 9])
    args[position] = pd.Series([args[position]] * 2, index=index)
    out = batzelis(*args)
    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(index)
