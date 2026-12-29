"""A single angle and a list with one angle must give the same full name. 45 degrees is north-east."""
from metpy.calc import angle_to_direction
from metpy.units import units


def test_single_angle_full_name():
    assert angle_to_direction(45 * units.degree, full=True) == angle_to_direction([45, 225] * units.degree, full=True)[0]
