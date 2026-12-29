# NumFault repair guide

Each entry is a small error planted in a **copy** of the code. The tests still passed, so they would not notice it.
The code itself may be right. The task is to add checks, not to change the code.

Rules for every new check:

1. It passes on the code as it is, and fails when the planted error is there.
2. Its expected value comes from outside the code: a published formula worked out in the test, a published table, a physical limit, a symmetry, or the documentation. Name the source in a comment. Never paste in the code's own output.
3. Call the public functions the way a researcher would, with realistic inputs.
4. If a well-founded check fails on the code **as it is**, do not loosen it. Put it in a separate file, `test_numfault_questions.py`. It may show a real error, or something the authors chose on purpose. A person decides.

## F-19b16166  pvlib/clearsky.py, line 105, in `ineichen`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(tools.cosd(apparent_zenith), 0)
planted: (tools.cosd(apparent_zenith))
```

**Effect:** results that are never negative become negative.

**An input that shows it:** 'apparent_zenith' multiplied by 2.

```
apparent_zenith=2014-06-24 00:00:00-07:00 248.078173 2014-06-24 03:00:00-07:00 226.775599 2014-06-24 06:00:00-07:00 165.709141 2014-06-24 09:00:00-07:00 92.093520 2014-06-24...
airmass_absolute=2014-06-24 00:00:00-07:00 NaN 2014-06-24 03:00:00-07:00 NaN 2014-06-24 06:00:00-07:00 6.979355 2014-06-24 09:00:00-07:00 1.323555 2014-06-24 12:00:00-07:00 0...
linke_turbidity=3
altitude=0
dni_extra=1364.0
perez_enhancement=True
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-3ba6022a  pvlib/clearsky.py, line 1032, in `bird`

**What goes wrong:** The rule for a special case is no longer applied.

```
correct: np.where(zenith < 90, np.cos(ze_rad), 0.0)
planted: (np.cos(ze_rad))
```

**Effect:** results that are never negative become negative.

**An input that shows it:** 'zenith' multiplied by 2.

```
zenith=127.04839784803741
airmass_relative=2.2326257538725094
aod380=0.15
aod500=0.1
precipitable_water=1.5
ozone=0.3
pressure=101325.0
dni_extra=1413.981805
asymmetry=0.85
albedo=0.2
```

**How to catch it:** Test one input on each side of the condition, and one exactly on it. The expected values must come from the documented rule.

## F-215e33e9  pvlib/irradiance.py, line 925, in `haydavies`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(cos_tt, 0)
planted: (cos_tt)
```

**Effect:** a missing result is reported as a number.

**An input that shows it:** 'dni_extra' set to zero.

```
surface_tilt=40
surface_azimuth=180
dhi=[ 0. 40.461498 118.458319 62.033763]
dni=[ 0. 316.194906 939.954699 646.22886 ]
dni_extra=[0. 0. 0. 0.]
solar_zenith=[124.039086 82.85457 10.564136 72.416871]
solar_azimuth=[352.695507 66.714103 144.765678 287.041041]
projection_ratio=None
return_components=True
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-bfe53c19  pvlib/irradiance.py, line 938, in `haydavies`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(dhi * term1 * term2, 0)
planted: (dhi * term1 * term2)
```

**Effect:** results that are never negative become negative.

**An input that shows it:** 'dni_extra' multiplied by 0.5.

```
surface_tilt=40
surface_azimuth=180
dhi=[ 0. 40.461498 118.458319 62.033763]
dni=[ 0. 316.194906 939.954699 646.22886 ]
dni_extra=[660.582792 660.582792 660.582792 660.582792]
solar_zenith=[124.039086 82.85457 10.564136 72.416871]
solar_azimuth=[352.695507 66.714103 144.765678 287.041041]
projection_ratio=None
return_components=True
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-d0006590  pvlib/irradiance.py, line 939, in `haydavies`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(dhi * (AI * Rb), 0)
planted: (dhi * (AI * Rb))
```

**Effect:** results that are never negative become negative.

**An input that shows it:** 'dhi' multiplied by -1.

```
surface_tilt=32
surface_azimuth=180
dhi=-100.0
dni=1000
dni_extra=1400
solar_zenith=10
solar_azimuth=180
projection_ratio=None
return_components=False
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-9aebb2f7  pvlib/irradiance.py, line 1082, in `reindl`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(HB, 0)
planted: (HB)
```

**Effect:** a valid result becomes missing.

**An input that shows it:** 'solar_zenith' multiplied by 2.

```
surface_tilt=30
surface_azimuth=180
dhi=50
dni=10
ghi=51
dni_extra=1360
solar_zenith=179.998
solar_azimuth=230
return_components=False
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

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

## F-8cec83a4  pvlib/irradiance.py, line 1330, in `perez`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(dhi * (term1 + term2 + term3), 0)
planted: (dhi * (term1 + term2 + term3))
```

**Effect:** a result becomes infinite, or stops being infinite.

**An input that shows it:** 'dni_extra' set to zero, and 100 in place of zero.

```
surface_tilt=30
surface_azimuth=180
dhi=[100.]
dni=[800.]
dni_extra=0.0
solar_zenith=40.0
solar_azimuth=120.0
airmass=[1.5]
model=allsitescomposite1990
return_components=False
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

## F-0816a53a  pvlib/singlediode.py, line 165, in `bishop88`

**What goes wrong:** The rule for a special case is no longer applied.

```
correct: np.where(is_recomb, photocurrent * d2mutau / v_recomb, 0)
planted: (photocurrent * d2mutau / v_recomb)
```

**Effect:** a valid result becomes missing.

**An input that shows it:** 'd2mutau' missing (NaN).

```
diode_voltage=0.0
photocurrent=5.86405008
saturation_current=1.8606643119664568e-08
resistance_series=0.37
resistance_shunt=335.731981981982
nNsVth=2.9571471407009895
d2mutau=nan
NsVbi=inf
breakdown_factor=0.0
breakdown_voltage=-5.5
breakdown_exp=3.28
gradients=False
```

**How to catch it:** Test one input on each side of the condition, and one exactly on it. The expected values must come from the documented rule.

## F-ee834531  pvlib/singlediode.py, line 322, in `bishop88_i_from_v`

**What goes wrong:** The rule for a special case is no longer applied.

```
correct: np.where(voc_est < NsVbi, voc_est, 0.9999*NsVbi)
planted: (voc_est)
```

**Effect:** the function returns a result where it should stop with ValueError.

**An input that shows it:** 'NsVbi' set to zero.

```
voltage=0.0
photocurrent=5.86405008
saturation_current=1.8606643119664568e-08
resistance_series=0.37
resistance_shunt=335.731981981982
nNsVth=2.9571471407009895
d2mutau=0
NsVbi=0.0
breakdown_factor=0.0
breakdown_voltage=-5.5
breakdown_exp=3.28
method=brentq
method_kwargs=None
```

**How to catch it:** Test one input on each side of the condition, and one exactly on it. The expected values must come from the documented rule.

## F-0c097764  pvlib/singlediode.py, line 493, in `bishop88_v_from_i`

**What goes wrong:** The rule for a special case is no longer applied.

```
correct: np.where(voc_est < NsVbi, voc_est, 0.9999*NsVbi)
planted: (voc_est)
```

**Effect:** the function returns a result where it should stop with RuntimeError.

**An input that shows it:** 'NsVbi' missing (NaN).

```
current=0.0
photocurrent=5.86405008
saturation_current=1.8606643119664568e-08
resistance_series=0.37
resistance_shunt=335.731981981982
nNsVth=2.9571471407009895
d2mutau=0
NsVbi=nan
breakdown_factor=0.0
breakdown_voltage=-5.5
breakdown_exp=3.28
method=newton
method_kwargs=None
```

**How to catch it:** Test one input on each side of the condition, and one exactly on it. The expected values must come from the documented rule.

## F-53cd81e0  pvlib/singlediode.py, line 523, in `bishop88_v_from_i`

**What goes wrong:** The rule for a special case is no longer applied.

```
correct: np.where(voc_bound < NsVbi, voc_bound, xp)
planted: (voc_bound)
```

**Effect:** the function returns a result where it should stop with ValueError.

**An input that shows it:** 'NsVbi' set to zero.

```
current=0.0
photocurrent=5.86405008
saturation_current=1.8606643119664568e-08
resistance_series=0.37
resistance_shunt=335.731981981982
nNsVth=2.9571471407009895
d2mutau=0
NsVbi=0.0
breakdown_factor=0.0
breakdown_voltage=-5.5
breakdown_exp=3.28
method=brentq
method_kwargs=None
```

**How to catch it:** Test one input on each side of the condition, and one exactly on it. The expected values must come from the documented rule.

## F-7ea54ca1  pvlib/singlediode.py, line 889, in `_lambertw_i_from_v`

**What goes wrong:** A missing result is reported as zero.

```
correct: np.nan
planted: 0.0
```

**Effect:** a missing result is reported as a number.

**An input that shows it:** 'resistance_series' missing (NaN).

```
voltage=[28.185596]
photocurrent=[5.86405]
saturation_current=[1.860664e-08]
resistance_series=[nan]
resistance_shunt=[335.731982]
nNsVth=[2.957147]
```

**How to catch it:** Use an input for which the documentation promises a missing value, and check with isnan that it is missing, not zero.

## F-eef30fc4  pvlib/singlediode.py, line 1073, in `batzelis`

**What goes wrong:** The rule for a special case is no longer applied.

```
correct: np.where(Iph > 0, isc, 0)
planted: (isc)
```

**Effect:** a valid result becomes missing.

**An input that shows it:** 'resistance_series' missing (NaN).

```
photocurrent=0
saturation_current=1e-10
resistance_series=nan
resistance_shunt=inf
nNsVth=1.7
```

**How to catch it:** Test one input on each side of the condition, and one exactly on it. The expected values must come from the documented rule.

## F-1afe541a  pvlib/snow.py, line 406, in `loss_townsend`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.clip(loss_fraction, 0, 1)
planted: (loss_fraction)
```

**Effect:** a result becomes infinite, or stops being infinite.

**An input that shows it:** 'poa_global' set to zero.

```
snow_total=[25.4 25.4 12.7 2.54 0. 0. 0. 0. 0. 0. 12.7 25.4 ]
snow_events=[2 2 1 0 0 0 0 0 0 0 2 3]
surface_tilt=20
relative_humidity=[80 80 80 80 80 80 80 80 80 80 80 80]
temp_air=[0 0 0 0 0 0 0 0 0 0 0 0]
poa_global=[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
slant_height=2.54
lower_edge_height=0.254
string_factor=1.0
angle_of_repose=40
front_side_fraction=1.0
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-3cf38d4e  pvlib/soiling.py, line 101, in `hsu`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.maximum(pm10 - pm2_5, 0.)
planted: (pm10 - pm2_5)
```

**Effect:** a valid result becomes missing.

**An input that shows it:** 'pm10' set to zero.

```
rainfall=2019-01-01 00:00:00 0.0 2019-01-01 01:00:00 0.0 2019-01-01 02:00:00 0.0 2019-01-01 03:00:00 0.0 2019-01-01 04:00:00 1.0 2019-01-01 05:00:00 0.0 2019-01-01 06...
cleaning_threshold=0.5
surface_tilt=0.0
pm2_5=0.01
pm10=0.0
depo_veloc=None
rain_accum_period=0 days 01:00:00
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-3013ff20  pvlib/temperature.py, line 851, in `fuentes`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.clip(tground, 293.15, tinoct)
planted: (tground)
```

**Effect:** a valid result becomes missing.

**An input that shows it:** 'noct_installed' multiplied by 0.5.

```
poa_global=2019-01-01 00:00:00 0.0 2019-01-01 01:00:00 0.0 2019-01-01 02:00:00 0.0 2019-01-01 03:00:00 0.0 2019-01-01 04:00:00 0.0 ... 2019-01-07 19:00:00 0.0 2019-01-0...
temp_air=2019-01-01 00:00:00 -17 2019-01-01 01:00:00 -17 2019-01-01 02:00:00 -17 2019-01-01 03:00:00 -17 2019-01-01 04:00:00 -17 .. 2019-01-07 19:00:00 -4 2019-01-07 ...
wind_speed=2019-01-01 00:00:00 3 2019-01-01 01:00:00 3 2019-01-01 02:00:00 3 2019-01-01 03:00:00 3 2019-01-01 04:00:00 3 .. 2019-01-07 19:00:00 1 2019-01-07 20:00:00 1 ...
noct_installed=22.5
module_height=5
wind_height=9.144
emissivity=0.84
absorption=0.83
surface_tilt=30
module_width=0.31579
module_length=1.2
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

15 more missed fault(s) are left out, because no change in the results was found. That does not prove they are harmless.
