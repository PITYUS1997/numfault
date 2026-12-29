# NumFault repair guide

Each entry is a small error planted in a **copy** of the code. The tests still passed, so they would not notice it.
The code itself may be right. The task is to add checks, not to change the code.

Rules for every new check:

1. It passes on the code as it is, and fails when the planted error is there.
2. Its expected value comes from outside the code: a published formula worked out in the test, a published table, a physical limit, a symmetry, or the documentation. Name the source in a comment. Never paste in the code's own output.
3. Call the public functions the way a researcher would, with realistic inputs.
4. If a well-founded check fails on the code **as it is**, do not loosen it. Put it in a separate file, `test_numfault_questions.py`. It may show a real error, or something the authors chose on purpose. A person decides.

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
