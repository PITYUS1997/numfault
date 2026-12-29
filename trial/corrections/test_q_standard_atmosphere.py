"""U.S. Standard Atmosphere 1976, table value: 540.20 hPa at 5000 m geopotential height."""
from metpy.calc import height_to_pressure_std
from metpy.units import units


def test_pressure_at_5_km():
    assert abs(height_to_pressure_std(5000 * units.m).m_as('hPa') - 540.20) < 0.05
