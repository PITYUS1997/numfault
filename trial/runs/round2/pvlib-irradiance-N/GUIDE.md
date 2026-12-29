# NumFault repair guide

Each entry is a small error planted in a **copy** of the code. The tests still passed, so they would not notice it.
The code itself may be right. The task is to add checks, not to change the code.

Rules for every new check:

1. It passes on the code as it is, and fails when the planted error is there.
2. Its expected value comes from outside the code: a published formula worked out in the test, a published table, a physical limit, a symmetry, or the documentation. Name the source in a comment. Never paste in the code's own output.
3. Call the public functions the way a researcher would, with realistic inputs.
4. If a well-founded check fails on the code **as it is**, do not loosen it. Put it in a separate file, `test_numfault_questions.py`. It may show a real error, or something the authors chose on purpose. A person decides.

## F-27691362  pvlib/irradiance.py, line 1154, in `king`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(poa_sky_diffuse, 0)
planted: (poa_sky_diffuse)
```

**Effect:** results that are never negative become negative.

**An input that shows it:** 'dhi' multiplied by -1.

```
surface_tilt=40
dhi=2014-06-24 00:00:00-07:00 -0.000000 2014-06-24 06:00:00-07:00 -40.461498 2014-06-24 12:00:00-07:00 -118.458319 2014-06-24 18:00:00-07:00 -62.033763 Freq: 6h,...
ghi=2014-06-24 00:00:00-07:00 0.000000 2014-06-24 06:00:00-07:00 79.738604 2014-06-24 12:00:00-07:00 1042.480315 2014-06-24 18:00:00-07:00 257.207511 Freq: 6h, N...
solar_zenith=2014-06-24 00:00:00-07:00 124.039086 2014-06-24 06:00:00-07:00 82.854570 2014-06-24 12:00:00-07:00 10.564136 2014-06-24 18:00:00-07:00 72.416871 Freq: 6h, Na...
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-eb69eef7  pvlib/irradiance.py, line 1557, in `perez_driesse`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(dhi * (term1 + term2 + term3), 0)
planted: (dhi * (term1 + term2 + term3))
```

**Effect:** a result becomes infinite, or stops being infinite.

**An input that shows it:** 'dni_extra' set to zero.

```
surface_tilt=40
surface_azimuth=180
dhi=118.458
dni=939.954
dni_extra=0.0
solar_zenith=10.564
solar_azimuth=144.765
airmass=1.016
return_components=False
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-13ee508a  pvlib/irradiance.py, line 2615, in `_gti_dirint_lt_90`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(dhi, 0)
planted: (dhi)
```

**Effect:** results that are never negative become negative.

**An input that shows it:** 'pressure' set to zero.

```
poa_global=[ 20 300 1000]
aoi=[100 70 10]
aoi_lt_90=[False True True]
solar_zenith=[80 45 20]
solar_azimuth=[ 90 135 180]
times=DatetimeIndex(['2014-06-24 06:00:00-07:00', '2014-06-24 09:00:00-07:00', '2014-06-24 12:00:00-07:00'], dtype='datetime64[us, UTC-07:00]', freq=None)
surface_tilt=30
surface_azimuth=180
pressure=0.0
use_delta_kt_prime=True
temp_dew=None
albedo=0.25
model=perez
model_perez=allsitescomposite1990
max_iterations=30
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-cd97d69d  pvlib/irradiance.py, line 2688, in `_gti_dirint_gte_90`

**What goes wrong:** An angle in degrees is read as radians.

```
correct: tools.cosd(solar_zenith)
planted: np.cos(solar_zenith)
```

**Effect:** results that are never negative become negative.

**An input that shows it:** 'kt_prime' multiplied by 2.

```
poa_global=[ 20 300 1000]
aoi=[100 70 10]
solar_zenith=[80 45 20]
solar_azimuth=[ 90 135 180]
surface_tilt=30
times=DatetimeIndex(['2014-06-24 06:00:00-07:00', '2014-06-24 09:00:00-07:00', '2014-06-24 12:00:00-07:00'], dtype='datetime64[us, UTC-07:00]', freq=None)
kt_prime=2014-06-24 06:00:00-07:00 0.256173 2014-06-24 09:00:00-07:00 0.646591 2014-06-24 12:00:00-07:00 1.494271 dtype: float64
pressure=93193.0
temp_dew=None
albedo=0.25
```

**How to catch it:** Use an ordinary angle such as 35 degrees, and make sure the term it multiplies is not zero. Compare with a hand calculation, or check a physical limit such as 'not negative'.

## F-0056ff4f  pvlib/irradiance.py, line 2739, in `_gti_dirint_gte_90_kt_prime`

**What goes wrong:** A missing result is reported as zero.

```
correct: np.nan
planted: 0.0
```

**Effect:** a missing result is reported as a number.

**An input that shows it:** the input used by an existing test.

```
aoi=[100 70 10]
solar_zenith=[80 45 20]
solar_azimuth=[ 90 135 180]
times=DatetimeIndex(['2014-06-24 06:00:00-07:00', '2014-06-24 09:00:00-07:00', '2014-06-24 12:00:00-07:00'], dtype='datetime64[us, UTC-07:00]', freq=None)
kt_prime=2014-06-24 06:00:00-07:00 0.131265 2014-06-24 09:00:00-07:00 0.325127 2014-06-24 12:00:00-07:00 0.753106 dtype: float64
```

**How to catch it:** Use an input for which the documentation promises a missing value, and check with isnan that it is missing, not zero.

## F-ef0ca6f5  pvlib/irradiance.py, line 3056, in `orgill_hollands`

**What goes wrong:** The rule for a special case is no longer applied.

```
correct: np.where((kt >= 0.35) & (kt <= 0.75),
                  1.557 - 1.84*kt, df)
planted: (1.557 - 1.84*kt)
```

**Effect:** results change by up to 100%.

**An input that shows it:** 'min_cos_zenith' multiplied by 2.

```
ghi=2019-01-01 0 2019-01-01 50 2019-01-01 1000 2019-06-20 1000 dtype: int64
zenith=2019-01-01 120 2019-01-01 85 2019-01-01 10 2019-06-20 10 dtype: int64
datetime_or_doy=DatetimeIndex(['2019-01-01', '2019-01-01', '2019-01-01', '2019-06-20'], dtype='datetime64[us]', freq=None)
dni_extra=None
min_cos_zenith=0.13
max_zenith=87
```

**How to catch it:** Test one input on each side of the condition, and one exactly on it. The expected values must come from the documented rule.
