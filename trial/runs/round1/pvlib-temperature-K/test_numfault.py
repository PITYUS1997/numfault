"""Additional tests for pvlib.temperature.

Expected values are derived from the documented equations where practical.
The Fuentes values are regression values taken from the current code.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_series_equal

from pvlib import temperature


def test_parameter_table_values():
    assert temperature.TEMPERATURE_MODEL_PARAMETERS == {
        'sapm': {
            'open_rack_glass_glass':
                {'a': -3.47, 'b': -.0594, 'deltaT': 3},
            'close_mount_glass_glass':
                {'a': -2.98, 'b': -.0471, 'deltaT': 1},
            'open_rack_glass_polymer':
                {'a': -3.56, 'b': -.0750, 'deltaT': 3},
            'insulated_back_glass_polymer':
                {'a': -2.81, 'b': -.0455, 'deltaT': 0},
        },
        'pvsyst': {'freestanding': {'u_c': 29.0, 'u_v': 0},
                   'insulated': {'u_c': 15.0, 'u_v': 0},
                   'semi_integrated': {'u_c': 20.0, 'u_v': 0}},
    }


@pytest.mark.parametrize('model,name', [('sapm', 'nope'), ('nope', 'x')])
def test_model_params_error_message(model, name):
    msg = f'{name} is not a named set of parameters for the {model} cell'
    with pytest.raises(KeyError, match=msg):
        temperature._temperature_model_params(model, name)


def test_sapm_reference_irradiance():
    assert_allclose(
        temperature.sapm_cell_from_module(40., 600., 3., irrad_ref=800.),
        40. + 600. / 800. * 3.)
    expected = 600. * np.exp(-3. - .1 * 2.) + 15. + 600. / 500. * 4.
    result = temperature.sapm_cell(600., 15., 2., -3., -.1, 4.,
                                   irrad_ref=500.)
    assert_allclose(result, expected)


def test_pvsyst_and_faiman_default_wind_and_coefficients():
    assert_allclose(temperature.pvsyst_cell(1000., 10., u_v=1.),
                    10. + 1000. * .9 * .9 / 30.)
    assert_allclose(temperature.faiman(1000., 10.), 10. + 1000. / 31.84)
    assert_allclose(temperature.faiman_rad(1000., 10.), 10. + 1000. / 31.84)


def test_faiman_rad_all_terms_together():
    sigma = 5.670374419e-8
    qrad = 0.7 * 0.6 * (sigma * (25. + 273.15)**4 - 300.)
    expected = 25. + (800. - qrad) / (20. + 5. * 3.)
    result = temperature.faiman_rad(800., 25., 3., ir_down=300., u0=20.,
                                    u1=5., sky_view=0.6, emissivity=0.7)
    assert_allclose(result, expected)


def test_ross_noct_equation_and_zero_k():
    assert_allclose(temperature.ross(500., 10., noct=44.), 10. + 24 / 80 * 50)
    # zero is a supplied value, not a missing one
    assert temperature.ross(500., 10., k=0.) == 10.


@pytest.mark.parametrize('standoff,adder', [
    (-1, 0), (0, 0), (0.25, 18), (0.5, 11), (1.49, 11), (1.5, 6), (2.49, 6),
    (2.5, 2), (3.5, 2), (3.51, 0),
])
def test_noct_sam_mount_standoff_intervals(standoff, adder):
    expected = 20. + 800. / 800. * (45. + adder - 20.) * (
        1 - 0.18 / 0.9) * 9.5 / (5.7 + 3.8 * 0.51 * 2.)
    result = temperature.noct_sam(800., 20., 2., 45., 0.18,
                                  mount_standoff=standoff)
    assert_allclose(result, expected)


def test_noct_sam_two_story_wind_and_error_message():
    expected = 20. + 25. * (1 - 0.18 / 0.9) * 9.5 / (5.7 + 3.8 * 0.61 * 4.)
    result = temperature.noct_sam(800., 20., 4., 45., 0.18, array_height=2)
    assert_allclose(result, expected)
    with pytest.raises(ValueError, match='must be 1 or 2, 0 was given'):
        temperature.noct_sam(800., 20., 4., 45., 0.18, array_height=0)


def test_generic_linear_and_call_efficiency_override():
    expected = 20. + 800. * (0.9 - 0.2) / (20. + 4. * 3.)
    result = temperature.generic_linear(800., 20., 3., 20., 4., 0.2, 0.9)
    assert_allclose(result, expected)
    glm = temperature.GenericLinearModel(0.1, 0.9).use_faiman(20., 5.)
    expected = 20. + 800. * (0.9 - 0.3) / (16. + 4. * 3.)
    assert_allclose(glm(800., 20., 3., module_efficiency=0.3), expected)
    # the override is not stored
    assert glm.eta == 0.1


def test_glm_pvsyst_absolute_conversion():
    glm = temperature.GenericLinearModel(0.1, 0.9)
    assert glm.use_pvsyst(25., 2., module_efficiency=0.2,
                          alpha_absorption=0.8) is glm
    ratio = (0.8 - 0.2) / (0.8 * (1 - 0.2))
    assert_allclose([glm.u_const, glm.du_wind], [25. * ratio, 2. * ratio])
    # the generic model reproduces the source model
    assert_allclose(glm(800., 20., 3.), temperature.pvsyst_cell(
        800., 20., 3., 25., 2., 0.2, 0.8))


def test_glm_noct_sam_absolute_conversion():
    glm = temperature.GenericLinearModel(0.1, 0.9)
    assert glm.use_noct_sam(45., module_efficiency=0.2,
                            transmittance_absorptance=0.8) is glm
    u_noct = 800. * 0.8 / 25.
    assert_allclose([glm.u_const, glm.du_wind],
                    [0.6 * u_noct, 0.4 * 0.51 * u_noct])
    out = glm.to_noct_sam()
    assert_allclose(out['noct'], 45.)
    assert out['module_efficiency'] == 0.2
    assert out['transmittance_absorptance'] == 0.8


@pytest.mark.parametrize('low,high', [(1.4, 5.4), (0.5, 8.0)])
def test_glm_sapm_matches_at_fit_winds(low, high):
    a, b = -3.5, -0.1
    kwargs = {}
    if (low, high) != (1.4, 5.4):
        kwargs = {'wind_fit_low': low, 'wind_fit_high': high}
    glm = temperature.GenericLinearModel(0.15, 0.9)
    assert glm.use_sapm(a, b, **kwargs) is glm
    wind = np.array([low, high])
    assert_allclose(glm(900., 20., wind),
                    temperature.sapm_module(900., 20., wind, a, b))
    out = glm.to_sapm(**kwargs)
    assert_allclose([out['a'], out['b']], [a, b])


def _fuentes(noct=45, freq='h', wind=1., poa=(0, 200, 900, 400, 0), **kwargs):
    index = pd.date_range('2019-06-01', periods=len(poa), freq=freq)
    return temperature.fuentes(
        pd.Series(poa, index=index, dtype=float),
        pd.Series(20., index=index), pd.Series(wind, index=index),
        noct, **kwargs).values


@pytest.mark.parametrize('kwargs,expected', [
    ({}, [17.7037, 24.263, 46.0472, 34.6396, 19.8348]),
    # high installed NOCT also raises the thermal mass
    ({'noct': 55}, [16.7496, 24.8517, 53.2828, 43.0872, 22.5886]),
    ({'freq': '5min'}, [18.9731, 20.2932, 29.1034, 34.3742, 29.7785]),
    # turbulent forced convection
    ({'wind': 15.}, [19.3898, 21.3553, 28.332, 23.6681, 19.5423]),
    ({'module_height': 10}, [17.7945, 24.1376, 45.3752, 34.0901, 19.7604]),
    ({'wind_height': 3}, [17.8494, 24.0601, 44.9488, 33.7505, 19.7189]),
    ({'emissivity': 0.6}, [18.4045, 24.7744, 46.1346, 34.9291, 20.4789]),
    ({'absorption': 0.6}, [16.7141, 23.3106, 45.5389, 34.7344, 19.3854]),
    ({'surface_tilt': 80}, [17.6386, 24.3551, 45.986, 34.7265, 19.8694]),
    ({'module_width': 1.0}, [17.6001, 24.3462, 45.743, 34.8587, 20.0289]),
    ({'module_length': 2.0},
     [17.6963, 24.2619, 45.9934, 34.6682, 19.8623]),
])
def test_fuentes_parameters_regression(kwargs, expected):
    assert_allclose(_fuentes(**kwargs), expected, rtol=0, atol=2e-4)


def _smooth_by_hand(temps, wind, step, n, unit_mass):
    """Direct loop version of the Prilliman weighted average."""
    out = [temps[0]]
    for k in range(1, len(temps)):
        p = (0.0046 + 0.00046 * wind[k] - 0.00023 * unit_mass
             - 1.6e-5 * wind[k] * unit_mass)
        num = den = 0.
        for lag in range(1, n + 1):
            i = k - lag  # the window holds only earlier samples
            if i >= 0 and not np.isnan(temps[i]):
                weight = np.exp(-p * lag * step * 60)
                num += weight * temps[i]
                den += weight
        out.append(num / den)
    return out


def test_prilliman_default_unit_mass_long_series():
    index = pd.date_range('2019-01-01', freq='5min', periods=10,
                          tz='Etc/GMT+7')
    temps = [3., 8., 1., 15., np.nan, 30., 22., 27., 5., 9.]
    wind = [1., 0., 4., 2., 6., 1., 3., 0., 2., 5.]
    result = temperature.prilliman(pd.Series(temps, index=index),
                                   pd.Series(wind, index=index))
    expected = pd.Series(_smooth_by_hand(temps, wind, 5, 4, 11.1),
                         index=index)
    assert_series_equal(result, expected)


def test_prilliman_twenty_minute_boundary():
    index = pd.date_range('2019-01-01', freq='20min', periods=3)
    temps = pd.Series([1., 5., 9.], index=index)
    wind = pd.Series(1., index=index)
    with pytest.warns(UserWarning, match='shorter than 20 minutes'):
        result = temperature.prilliman(temps, wind)
    assert_series_equal(result, temps)

    index = pd.date_range('2019-01-01', freq='10min', periods=3)
    temps = pd.Series([1., 5., 9.], index=index)
    wind = pd.Series(1., index=index)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = temperature.prilliman(temps, wind)
    expected = _smooth_by_hand([1., 5., 9.], [1., 1., 1.], 10, 2, 11.1)
    assert_allclose(result, expected)
