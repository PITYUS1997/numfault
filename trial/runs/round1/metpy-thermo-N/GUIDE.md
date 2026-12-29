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
