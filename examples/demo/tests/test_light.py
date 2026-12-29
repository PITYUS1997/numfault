import numpy as np
from sunny.light import daily_peak, efficiency, horizontal


def test_horizontal():
    assert horizontal(0.0, 100.0, 60.0) == 100.0


def test_peak():
    assert daily_peak(np.array([1.0, 5.0, 3.0])) == 5.0


def test_efficiency():
    np.testing.assert_allclose(efficiency(np.array([20.0, 30.0]), np.array([100.0, 100.0])), [0.2, 0.3])
