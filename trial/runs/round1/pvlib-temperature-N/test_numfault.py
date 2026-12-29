"""Additional checks for pvlib.temperature.

Expected values come from the published model equations (worked out here),
published parameter tables, or the function documentation.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pvlib import temperature as tm


def _fuentes_reference(poa, tair, wind, noct, step_h, height=5,
                       wind_height=9.144, emis=0.84, absorp=0.83, tilt=30,
                       width=0.31579, length=1.2):
    """Fuentes 1987 (SAND85-0330), Appendix A, written out from the report."""
    sigma = 5.669e-8
    d = 2 * width * length / (width + length)  # hydraulic diameter

    def conv(tave, v, dt, turbulence):
        rho = 0.003484 * 101325 / tave
        nu = 0.24237e-6 * tave**0.76 / rho
        k = 2.1695e-4 * tave**0.84
        re = v * d / nu
        if turbulence and re > 1.2e5:
            forced = 0.0282 / re**0.2 * rho * v * 1007 / 0.71**0.4
        else:
            forced = 0.86 / re**0.5 * rho * v * 1007 / 0.71**0.67
        gr = 9.8 / tave * dt * d**3 / nu**2 * np.sin(np.radians(tilt))
        free = 0.21 * (gr * 0.71)**0.32 * k / d
        return (free**3 + forced**3)**(1 / 3)

    tn = noct + 273.15
    hc = conv((tn + 293.15) / 2, 1.0, tn - 293.15, False)
    hg = emis * sigma * (tn**2 + 293.15**2) * (tn + 293.15)
    back = ((absorp * 800 - emis * sigma * (tn**4 - 282.21**4)
             - hc * (tn - 293.15)) / ((hg + hc) * (tn - 293.15)))
    tg = max(tn**4 - back * (tn**4 - 293.15**4), 0)**0.25
    tg = min(max(tg, 293.15), tn)  # ground between ambient and module
    ratio = (tg - 293.15) / (tn - 293.15)
    convrat = ((absorp * 800 - emis * sigma * (2 * tn**4 - 282.21**4 - tg**4))
               / (hc * (tn - 293.15)))
    cap = 11000.0
    if tn > 321.15:
        cap *= 1 + (tn - 321.15) / 12

    t0, sun0, out = 293.15, 0.0, []
    for g, ta_c, ws in zip(poa, tair, wind):
        ta, sun = ta_c + 273.15, g * absorp
        ts = 0.68 * 0.0552 * ta**1.5 + 0.32 * ta
        v = ws * (height / wind_height)**0.2 + 1e-4
        t = t0
        for _ in range(10):
            h = convrat * conv((t + ta) / 2, v, abs(t - ta), True)
            hs = emis * sigma * (t**2 + ts**2) * (t + ts)
            tgr = ta + ratio * (t - ta)
            hgr = emis * sigma * (t**2 + tgr**2) * (t + tgr)
            total = h + hs + hgr
            eig = -total / cap * step_h * 3600
            ex = np.exp(eig) if eig > -10 else 0
            t = t0 * ex + ((1 - ex) * (h * ta + hs * ts + hgr * tgr + sun0
                                       + (sun - sun0) / eig)
                           + sun - sun0) / total
        out.append(t - 273.15)
        t0, sun0 = t, sun
    return np.array(out)


def _series(values, freq):
    index = pd.date_range('2019-06-01', periods=len(values), freq=freq)
    return pd.Series(values, index=index, dtype=float)


# noct 22 and 80 push the ground temperature past its physical limits
# (ambient and module temperature); 45 and 49 are the PVWatts values.
@pytest.mark.parametrize('noct', [22., 30., 45., 49., 60., 80.])
def test_fuentes_matches_report_equations(noct):
    poa = [0, 0, 200, 800, 1000, 1000, 300, 0, 0, 900, 900, 50]
    tair = [-10, -5, 5, 20, 25, 35, 15, 0, -17, 30, 30, 10]
    wind = [3, 0, 1, 1, 15, 4, 0.5, 2, 3, 8, 0, 1]
    for freq, hours in [('1h', 1.0), ('5min', 1 / 12)]:
        result = tm.fuentes(_series(poa, freq), _series(tair, freq),
                            _series(wind, freq), noct)
        expected = _fuentes_reference(poa, tair, wind, noct, hours)
        assert_allclose(result.values, expected, rtol=0, atol=1e-6)


def test_fuentes_mounting_arguments():
    poa = [100, 700, 1000, 600]
    tair = [10, 20, 25, 15]
    wind = [2, 6, 12, 1]
    kwargs = dict(emis=0.9, absorp=0.7, tilt=60, width=1.0, length=2.0,
                  height=10, wind_height=2)
    result = tm.fuentes(
        _series(poa, '1h'), _series(tair, '1h'), _series(wind, '1h'), 47,
        module_height=10, wind_height=2, emissivity=0.9, absorption=0.7,
        surface_tilt=60, module_width=1.0, module_length=2.0)
    expected = _fuentes_reference(poa, tair, wind, 47, 1.0, **kwargs)
    assert_allclose(result.values, expected, rtol=0, atol=1e-6)


def _prilliman_reference(temp, wind, minutes, mass, a):
    # Prilliman et al. 2020, Eqs. 8-9: exponentially weighted mean over the
    # preceding 20 minutes; NaN temperatures are left out (documentation)
    count = int(20 / minutes)
    out = [temp[0]]
    for k in range(1, len(temp)):
        p = a[0] + a[1] * wind[k] + a[2] * mass + a[3] * wind[k] * mass
        num = den = 0.0  # "preceding" samples, the current one excluded
        for lag in range(1, min(count, k) + 1):
            if not np.isnan(temp[k - lag]):
                w = np.exp(-p * lag * minutes * 60)
                num += w * temp[k - lag]
                den += w
        out.append(num / den if den else np.nan)
    return np.array(out)


@pytest.mark.parametrize('minutes', [1, 5, 15, 19])
def test_prilliman_weighted_average(minutes):
    n = 30
    temp = 30 + 15 * np.sin(np.arange(n))
    temp[7] = np.nan
    wind = 1 + np.arange(n) % 5
    freq = f'{minutes}min'
    table_ii = [0.0046, 0.00046, -0.00023, -1.6e-5]  # paper, Table II
    for kwargs, mass, a in [
            ({}, 11.1, table_ii),
            ({'unit_mass': 20, 'coefficients': [0.006, 5e-4, -2e-4, -1e-5]},
             20, [0.006, 5e-4, -2e-4, -1e-5])]:
        with warnings.catch_warnings():
            # an all-NaN window divides 0 by 0, which gives the NaN expected
            warnings.simplefilter('ignore', RuntimeWarning)
            warnings.simplefilter('error', UserWarning)
            result = tm.prilliman(_series(temp, freq), _series(wind, freq),
                                  **kwargs)
        expected = _prilliman_reference(temp, wind, minutes, mass, a)
        assert_allclose(result.values, expected)


def test_prilliman_documented_edges():
    # documentation: sampling >= 20 min is returned unchanged; NaN wind gives
    # NaN output; partial windows are used for short series
    temp = _series([20, 40, 10], '20min')
    with pytest.warns(UserWarning, match='shorter than 20 minutes'):
        result = tm.prilliman(temp, _series([1, 1, 1], '20min'))
    pd.testing.assert_series_equal(result, temp)

    temp = _series([20, 40, 30], '1min')
    result = tm.prilliman(temp, _series([1, 1, 1], '1min'))
    assert result.index.equals(temp.index)
    assert_allclose(result.values, _prilliman_reference(
        temp.values, [1, 1, 1], 1, 11.1, [0.0046, 0.00046, -0.00023, -1.6e-5]))

    result = tm.prilliman(_series([20, 30, 40, 50], '5min'),
                          _series([1, 1, np.nan, 1], '5min'))
    assert np.isnan(result.values).tolist() == [False, False, True, False]


# SAM Photovoltaic Model Technical Reference, mounting standoff adjustment
@pytest.mark.parametrize('standoff, adjustment', [
    (-1, 0), (0, 0), (0.01, 18), (0.49, 18), (0.5, 11), (1.49, 11),
    (1.5, 6), (2.49, 6), (2.5, 2), (3.5, 2), (3.51, 0), (4, 0)])
def test_noct_sam_standoff(standoff, adjustment):
    result = tm.noct_sam(800., 20., 1., 45., 0.2,
                         mount_standoff=float(standoff))
    # SAM Eq. 10.37 with wind adjusted by 0.51 for a one-story array
    expected = 20 + (25 + adjustment) * (1 - 0.2 / 0.9) * 9.5 / (
        5.7 + 3.8 * 0.51)
    assert_allclose(result, expected)


def test_noct_sam_height_and_effective_irradiance():
    result = tm.noct_sam(1000., 10., 3., 47., 0.18, effective_irradiance=900.,
                         transmittance_absorptance=0.8, array_height=2)
    expected = 10 + 1000 / 800 * 27 * (1 - 0.18 / (0.8 * 0.9)) * 9.5 / (
        5.7 + 3.8 * 0.61 * 3)
    assert_allclose(result, expected)
    for height in (0, 3):
        with pytest.raises(ValueError, match='array_height'):
            tm.noct_sam(1000., 10., 3., 47., 0.18, array_height=height)


def test_sapm_published_parameters():
    # King et al. 2004 (SAND2004-3535), Table 1
    table = {'open_rack_glass_glass': (-3.47, -0.0594, 3),
             'close_mount_glass_glass': (-2.98, -0.0471, 1),
             'open_rack_glass_polymer': (-3.56, -0.0750, 3),
             'insulated_back_glass_polymer': (-2.81, -0.0455, 0)}
    for name, (a, b, dt) in table.items():
        params = tm.TEMPERATURE_MODEL_PARAMETERS['sapm'][name]
        assert params == {'a': a, 'b': b, 'deltaT': dt}
    # PVsyst help, thermal loss factors
    pvsyst = tm.TEMPERATURE_MODEL_PARAMETERS['pvsyst']
    for name, u_c in [('freestanding', 29), ('insulated', 15),
                      ('semi_integrated', 20)]:
        assert pvsyst[name] == {'u_c': u_c, 'u_v': 0}


def test_sapm_reference_irradiance():
    # King et al. 2004, Eqs. 11 and 12
    result = tm.sapm_cell(600., 15., 2., -3.5, -0.07, 3., irrad_ref=800.)
    expected = 600 * np.exp(-3.5 - 0.14) + 15 + 600 / 800 * 3
    assert_allclose(result, expected)
    assert_allclose(tm.sapm_cell_from_module(40., 500., 3.), 41.5)


def test_pvsyst_and_faiman_equations():
    # documented defaults and equations
    assert_allclose(tm.pvsyst_cell(800., 20.),
                    20 + 0.9 * 800 * 0.9 / 29)
    assert_allclose(tm.pvsyst_cell(800., 20., 3., 25., 2., 0.2, 0.85),
                    20 + 0.85 * 800 * 0.8 / 31)
    assert_allclose(tm.faiman(800., 20.), 20 + 800 / 31.84)
    assert_allclose(tm.faiman(800., 20., [0., 2.], [20., 30.], [5., 6.]),
                    [60, 20 + 800 / 42])


def test_faiman_rad_sky_loss():
    # Driesse et al. 2022 (SAND2022-11604): radiative loss to the sky
    sigma = 5.670374419e-8
    assert_allclose(tm.faiman_rad(800., 20.), 20 + 800 / 31.84)
    for kwargs, sky, eps in [({}, 1.0, 0.88),
                             ({'sky_view': 0.5, 'emissivity': 0.7}, 0.5, 0.7)]:
        result = tm.faiman_rad(800., 20., 2., ir_down=300., u0=20., u1=5.,
                               **kwargs)
        loss = eps * sky * (sigma * 293.15**4 - 300)
        assert_allclose(result, 20 + (800 - loss) / 30)


def test_ross():
    # Ross 1981: rise = (NOCT - 20)/80 * S with S in mW/cm2
    assert_allclose(tm.ross(600., 10., noct=48.), 10 + 28 / 80 * 60)
    assert_allclose(tm.ross(600., 10., k=0.0208), 10 + 0.0208 * 600)
    with pytest.raises(ValueError, match='Either'):
        tm.ross(600., 10.)
    with pytest.raises(ValueError, match='only one'):
        tm.ross(600., 10., noct=48., k=0.02)


_POA = np.array([200., 800., 1000.])
_TA = np.array([0., 20., 35.])
_WS = np.array([0., 2., 7.])


def test_generic_linear_equation():
    # Driesse et al. 2022: rise = G (alpha - eta) / (u_const + du_wind WS)
    expected = _TA + _POA * (0.9 - 0.2) / (20 + 5 * _WS)
    assert_allclose(tm.generic_linear(_POA, _TA, _WS, 20, 5, 0.2, 0.9),
                    expected)


def test_glm_faiman_and_pvsyst_equivalence():
    # a converted model must give the same temperatures as the original
    glm = tm.GenericLinearModel(0.19, 0.88).use_faiman(16, 8)
    assert_allclose(glm(_POA, _TA, _WS), tm.faiman(_POA, _TA, _WS, 16, 8))
    assert_allclose([glm.to_faiman()[k] for k in ('u0', 'u1')], [16, 8])
    assert_allclose(tm.generic_linear(_POA, _TA, _WS,
                                      **glm.get_generic_linear()),
                    tm.faiman(_POA, _TA, _WS, 16, 8))
    assert_allclose(glm(_POA, _TA, _WS, module_efficiency=0.1),
                    _TA + (tm.faiman(_POA, _TA, _WS, 16, 8) - _TA)
                    * (0.88 - 0.1) / (0.88 - 0.19))

    glm = tm.GenericLinearModel(0.19, 0.88)
    glm.use_pvsyst(25, 2, module_efficiency=0.15, alpha_absorption=0.8)
    expected = tm.pvsyst_cell(_POA, _TA, _WS, 25, 2, 0.15, 0.8)
    assert_allclose(glm(_POA, _TA, _WS), expected)
    assert_allclose(tm.pvsyst_cell(_POA, _TA, _WS, **glm.to_pvsyst()),
                    expected)


def test_glm_noct_sam_equivalence():
    glm = tm.GenericLinearModel(0.19, 0.88)
    glm.use_noct_sam(46, module_efficiency=0.17,
                     transmittance_absorptance=0.85)
    expected = tm.noct_sam(_POA, _TA, _WS, 46, 0.17,
                           transmittance_absorptance=0.85)
    assert_allclose(glm(_POA, _TA, _WS), expected)
    params = glm.to_noct_sam()
    assert_allclose(tm.noct_sam(_POA, _TA, _WS, **params), expected)


def test_glm_sapm_fit_points():
    # documentation: the models are equal at the two fit wind speeds
    for kwargs, winds in [({}, [1.4, 5.4]),
                          ({'wind_fit_low': 2., 'wind_fit_high': 8.}, [2, 8])]:
        winds = np.array(winds, dtype=float)
        expected = tm.sapm_module(900., 20., winds, -3.5, -0.08)
        glm = tm.GenericLinearModel(0.19, 0.88)
        glm.use_sapm(-3.5, -0.08, **kwargs)
        assert_allclose(glm(900., 20., winds), expected)
        params = glm.to_sapm(**kwargs)
        assert_allclose([params['a'], params['b']], [-3.5, -0.08])
