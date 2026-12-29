import numpy as np
from pvlib import pvsystem


def test_no_light_gives_zero_power_for_every_bundled_module():
    modules = pvsystem.retrieve_sam('SandiaMod')
    power = np.array([pvsystem.sapm(0., 25., modules[name])['p_mp'] for name in modules])
    assert np.isnan(power).sum() == 0
    np.testing.assert_array_equal(power, 0.)
