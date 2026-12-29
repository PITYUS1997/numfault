import numpy as np
from metpy.calc import tke


def test_energy_of_a_known_wind():
    # Worked by hand: u' is 2 or -2, so the mean of its square is 4 and e = 4 / 2 = 2.
    u, still = np.array([2., -2.]), np.zeros(2)
    np.testing.assert_allclose(tke(u, still, still), 2.)


def test_twice_the_speed_gives_four_times_the_energy():
    u, v, w = np.array([1., -3., 2.]), np.array([0., 1., -1.]), np.array([2., 2., -4.])
    np.testing.assert_allclose(tke(2 * u, 2 * v, 2 * w), 4 * tke(u, v, w))
