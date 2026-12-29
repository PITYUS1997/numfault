"""The critical angle belongs to the sounding, so the order in which its levels are listed must not matter."""
import numpy as np
from metpy.calc import critical_angle
from metpy.units import units


def test_level_order_does_not_matter():
    p = np.array([1000, 950, 900, 850, 800, 700, 600, 500]) * units.hPa
    h = np.array([100, 540, 990, 1460, 1950, 3010, 4200, 5570]) * units.m
    u = np.array([2, 5, 8, 10, 12, 15, 20, 25.]) * units('m/s')
    v = np.array([1, 6, 9, 10, 11, 12, 12, 10.]) * units('m/s')
    su, sv = 8 * units('m/s'), 2 * units('m/s')
    i = [3, 0, 7, 1, 5, 2, 6, 4]
    a, b = critical_angle(p, u, v, h, su, sv), critical_angle(p[i], u[i], v[i], h[i], su, sv)
    np.testing.assert_allclose(a.m_as('degree'), b.m_as('degree'))
