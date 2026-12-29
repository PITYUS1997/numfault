"""
Well-founded check that fails on the current code; a person should decide.
"""
import numpy as np
from numpy.testing import assert_allclose

from pvlib.singlediode import bishop88


def test_bishop88_breakdown_current_gradient():
    # dI/dVd must be the derivative of the returned current (central
    # difference). The breakdown term of Bishop (1988) needs the chain rule
    # factor -1/breakdown_voltage, which the analytic gradient seems to lack.
    vd = np.array([-3., 1., 20.])
    args = (5.86405, 1.86e-8, 0.37, 335.73, 2.957)
    kw = dict(breakdown_factor=0.1, breakdown_voltage=-8., breakdown_exp=3.)
    h = 1e-5
    di = (bishop88(vd + h, *args, **kw)[0]
          - bishop88(vd - h, *args, **kw)[0]) / (2 * h)
    assert_allclose(bishop88(vd, *args, **kw, gradients=True)[3], di,
                    rtol=1e-6)
