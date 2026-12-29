"""Question: is the current gradient of bishop88 the derivative of its own current when breakdown is on?"""
import pytest
from pvlib.singlediode import bishop88


@pytest.mark.parametrize("vd", [-4., -2., 0.3])
def test_gradients_match_finite_differences_with_breakdown(vd):
    args = (6., 1e-9, .3, 300., 1.5)
    kw = dict(breakdown_factor=2e-3, breakdown_voltage=-5.5, breakdown_exp=3.28)
    h = 1e-4
    ih, vh, ph = bishop88(vd + h, *args, **kw)
    il, vl, pl = bishop88(vd - h, *args, **kw)
    grad_i, grad_v, grad, grad_p, grad2p = bishop88(vd, *args, gradients=True, **kw)[3:]
    assert grad_i == pytest.approx((ih - il) / (2*h), rel=1e-5)
    assert grad_v == pytest.approx((vh - vl) / (2*h), rel=1e-5)
    assert grad_p == pytest.approx((ph - pl) / (vh - vl), rel=1e-5)
    up, down = (bishop88(vd + s*h, *args, gradients=True, **kw)[6] for s in (1, -1))
    assert grad2p == pytest.approx((up - down) / (2*h), rel=1e-4)
