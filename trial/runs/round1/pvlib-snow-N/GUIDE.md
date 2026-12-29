# NumFault repair guide

Each entry is a small error planted in a **copy** of the code. The tests still passed, so they would not notice it.
The code itself may be right. The task is to add checks, not to change the code.

Rules for every new check:

1. It passes on the code as it is, and fails when the planted error is there.
2. Its expected value comes from outside the code: a published formula worked out in the test, a published table, a physical limit, a symmetry, or the documentation. Name the source in a comment. Never paste in the code's own output.
3. Call the public functions the way a researcher would, with realistic inputs.
4. If a well-founded check fails on the code **as it is**, do not loosen it. Put it in a separate file, `test_numfault_questions.py`. It may show a real error, or something the authors chose on purpose. A person decides.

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
