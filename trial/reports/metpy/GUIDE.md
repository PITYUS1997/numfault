# NumFault repair guide

Each entry is a small error planted in a **copy** of the code. The tests still passed, so they would not notice it.
The code itself may be right. The task is to add checks, not to change the code.

Rules for every new check:

1. It passes on the code as it is, and fails when the planted error is there.
2. Its expected value comes from outside the code: a published formula worked out in the test, a published table, a physical limit, a symmetry, or the documentation. Name the source in a comment. Never paste in the code's own output.
3. Call the public functions the way a researcher would, with realistic inputs.
4. If a well-founded check fails on the code **as it is**, do not loosen it. Put it in a separate file, `test_numfault_questions.py`. It may show a real error, or something the authors chose on purpose. A person decides.

## F-bd261a49  src/metpy/calc/thermo.py, line 5527, in `sweat_index`

**What goes wrong:** A lower or upper limit is no longer applied.

```
correct: np.clip(td850.m_as('degC'), 0, None)
planted: (td850.m_as('degC'))
```

**Effect:** results that are never negative become negative.

**An input that shows it:** 'pressure' multiplied by 2.

```
pressure=[2016.0 2000.0 1894.0 1850.0 ... 318.0 302.0 300.0 278.0] hectopascal
temperature=[27.4 26.4 22.9 21.4 ... -65.2 -68.1 -68.5 -72.5] degree_Celsius
dewpoint=[24.9 24.6 22.0 20.9 ... -68.4 -71.2 -71.6 -77.2] degree_Celsius
speed=[0.0 3.0 10.0 12.0 ... 29.0 32.0 26.0 26.0] knot
direction=[0.0 170.0 200.0 205.0 ... 35.0 50.0 50.0 50.0] degree
vertical_dim=0
```

**How to catch it:** Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it.

## F-7bba6eef  src/metpy/calc/tools.py, line 427, in `_get_bound_pressure_height`

**What goes wrong:** Missing values are no longer skipped.

```
correct: np.nanmin
planted: np.min
```

**Effect:** the function stops with ValueError instead of returning a result.

**An input that shows it:** 'pressure' with its first value missing (NaN).

```
pressure=[nan 900.0 800.0 700.0 600.0 500.0 400.0 300.0 200.0 100.0] hectopascal
bound=900 hectopascal
height=None
interpolate=True
```

**How to catch it:** Put NaN into one position. The result must equal the result for the same data with that position removed.

## F-29c75d01  src/metpy/calc/tools.py, line 428, in `_get_bound_pressure_height`

**What goes wrong:** Missing values are no longer skipped.

```
correct: np.nanmax
planted: np.max
```

**Effect:** the function stops with ValueError instead of returning a result.

**An input that shows it:** 'pressure' with its first value missing (NaN).

```
pressure=[nan 900.0 800.0 700.0 600.0 500.0 400.0 300.0 200.0 100.0] hectopascal
bound=900 hectopascal
height=None
interpolate=True
```

**How to catch it:** Put NaN into one position. The result must equal the result for the same data with that position removed.

## F-892b66e7  src/metpy/calc/tools.py, line 430, in `_get_bound_pressure_height`

**What goes wrong:** Missing values are no longer skipped.

```
correct: np.nanmax
planted: np.max
```

**Effect:** the function stops with ValueError instead of returning a result.

**An input that shows it:** 'height' with its first value missing (NaN).

```
pressure=[1000.0 900.0 800.0 700.0 600.0 500.0 400.0 300.0 200.0 100.0] hectopascal
bound=900 hectopascal
height=[nan 0.9879671974242984 1.947937573358983 3.010558025783667 4.204157802769398 5.571434423209202 7.181568453172953 9.159028242671463 11.768573960438642 15.788...
interpolate=True
```

**How to catch it:** Put NaN into one position. The result must equal the result for the same data with that position removed.

## F-ceae3818  src/metpy/calc/tools.py, line 431, in `_get_bound_pressure_height`

**What goes wrong:** Missing values are no longer skipped.

```
correct: np.nanmin
planted: np.min
```

**Effect:** the function stops with ValueError instead of returning a result.

**An input that shows it:** 'height' with its first value missing (NaN).

```
pressure=[1000.0 900.0 800.0 700.0 600.0 500.0 400.0 300.0 200.0 100.0] hectopascal
bound=900 hectopascal
height=[nan 0.9879671974242984 1.947937573358983 3.010558025783667 4.204157802769398 5.571434423209202 7.181568453172953 9.159028242671463 11.768573960438642 15.788...
interpolate=True
```

**How to catch it:** Put NaN into one position. The result must equal the result for the same data with that position removed.

## F-3d7237d5  src/metpy/calc/tools.py, line 591, in `get_layer`

**What goes wrong:** Missing values are no longer skipped.

```
correct: np.nanmax
planted: np.max
```

**Effect:** the function stops with ValueError instead of returning a result.

**An input that shows it:** 'pressure' with its first value missing (NaN).

```
pressure=[nan 900.0 800.0 700.0 600.0 500.0 400.0 300.0 200.0 100.0] hectopascal
args=[25.0 16.666666666666664 8.333333333333332 0.0 -8.333333333333336 -16.66666666666667 -25.0 -33.333333333333336 -41.66666666666667 -50.0] degree_Celsius
depth=150 hectopascal
interpolate=True
```

**How to catch it:** Put NaN into one position. The result must equal the result for the same data with that position removed.

## F-9e38bbb6  src/metpy/calc/tools.py, line 1867, in `angle_to_direction`

**What goes wrong:** A missing result is reported as zero.

```
correct: np.nan
planted: 0.0
```

**Effect:** the result has a different type.

**An input that shows it:** 'input_angle' multiplied by -1.

```
input_angle=-22.5 degree
full=False
level=3
```

**How to catch it:** Use an input for which the documentation promises a missing value, and check with isnan that it is missing, not zero.

4 more missed fault(s) are left out, because no change in the results was found. That does not prove they are harmless.
