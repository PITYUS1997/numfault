# NumFault repair guide

Each entry is a small error planted in a **copy** of the code. The tests still passed, so they would not notice it.
The code itself may be right. The task is to add checks, not to change the code.

Rules for every new check:

1. It passes on the code as it is, and fails when the planted error is there.
2. Its expected value comes from outside the code: a published formula worked out in the test, a published table, a physical limit, a symmetry, or the documentation. Name the source in a comment. Never paste in the code's own output.
3. Call the public functions the way a researcher would, with realistic inputs.
4. If a well-founded check fails on the code **as it is**, do not loosen it. Put it in a separate file, `test_numfault_questions.py`. It may show a real error, or something the authors chose on purpose. A person decides.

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
