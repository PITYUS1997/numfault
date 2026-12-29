# NumFault repair guide

Each entry is a small error planted in a **copy** of the code. The tests still passed, so they would not notice it.
The code itself may be right. The task is to add checks, not to change the code.

Rules for every new check:

1. It passes on the code as it is, and fails when the planted error is there.
2. Its expected value comes from outside the code: a published formula worked out in the test, a published table, a physical limit, a symmetry, or the documentation. Name the source in a comment. Never paste in the code's own output.
3. Call the public functions the way a researcher would, with realistic inputs.
4. If a well-founded check fails on the code **as it is**, do not loosen it. Put it in a separate file, `test_numfault_questions.py`. It may show a real error, or something the authors chose on purpose. A person decides.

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
