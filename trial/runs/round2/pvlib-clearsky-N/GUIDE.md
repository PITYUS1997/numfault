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
