# NumFault repair guide

Each entry is a small error planted in a **copy** of the code. The tests still passed, so they would not notice it.
The code itself may be right. The task is to add checks, not to change the code.

Rules for every new check:

1. It passes on the code as it is, and fails when the planted error is there.
2. Its expected value comes from outside the code: a published formula worked out in the test, a published table, a physical limit, a symmetry, or the documentation. Name the source in a comment. Never paste in the code's own output.
3. Call the public functions the way a researcher would, with realistic inputs.
4. If a well-founded check fails on the code **as it is**, do not loosen it. Put it in a separate file, `test_numfault_questions.py`. It may show a real error, or something the authors chose on purpose. A person decides.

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
