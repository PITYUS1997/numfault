# Draft fault catalogue

> **Draft, not yet reviewed by a scientist.** Three worked entries that show the planned format. They were written with the help of AI tools.

Each entry starts from a real error that the maintainers of a public scientific package have already fixed. In all three cases the package's own tests for that code passed with the error in place. In the first two, a test even expected the wrong value.

None of the three was found by NumFault; the credit belongs to the people in the linked reports.

| Entry | Package | What went wrong | Existing tests | New check |
|---|---|---|---|---|
| [energy-square-root](#energy-square-root) | MetPy | A square root that does not belong in the formula | passed | finds it |
| [temperature-term-sign](#temperature-term-sign) | pvlib | Plus instead of minus | passed | finds it |
| [no-light-missing-power](#no-light-missing-power) | pvlib | No light gives "missing", not zero | passed | finds it |

## energy-square-root

- **Kind:** wrong formula
- **Real bug:** [MetPy issue 3756](https://github.com/Unidata/MetPy/issues/3756), fixed in [pull request 3757](https://github.com/Unidata/MetPy/pull/3757) (February 2025)
- **What went wrong:** the energy of turbulent wind was `0.5 * sqrt(u² + v² + w²)`. The square root does not belong there. The result was a speed, not an energy.
- **Pattern to plant:** `0.5 * (a + b + c)` → `0.5 * np.sqrt(a + b + c)`
- **Why the tests missed it:** the expected value in the test was worked out with the same wrong formula.
- **How to catch it:** double every wind speed. The energy must become four times as large. Also compare one simple case with a value worked out by hand.
- **Fix:** remove the square root.
- **Check:** [`test_energy_square_root.py`](checks/test_energy_square_root.py)

## temperature-term-sign

- **Kind:** sign
- **Real bug:** [pvlib issue 3067](https://github.com/pvlib/pvlib-python/issues/3067), fixed in [pull request 3069](https://github.com/pvlib/pvlib-python/pull/3069) (December 2026)
- **What went wrong:** when fitting a solar panel model, a small temperature term was added instead of subtracted. In the report's example, power at 65 °C came out as 172.0 W instead of 184.5 W.
- **Pattern to plant:** `a - (b + c * d)` → `a - b + c * d`
- **Why the tests missed it:** the expected value (1.311) was the program's own earlier output, not a value from an outside source. The corrected code gives 1.117.
- **How to catch it:** make data from a known value, fit it, and ask for the known value back.
- **Fix:** subtract the whole term.
- **Check:** [`test_temperature_term_sign.py`](checks/test_temperature_term_sign.py)

## no-light-missing-power

- **Kind:** missing value
- **Real bug:** [pvlib issue 3060](https://github.com/pvlib/pvlib-python/issues/3060), fixed in [pull request 3062](https://github.com/pvlib/pvlib-python/pull/3062) (December 2026)
- **What went wrong:** with no light, a solar panel gives no power. For many panels the code answered "missing" instead of zero, because it subtracted infinity from infinity.
- **Pattern to plant:** remove the rule that sets the result to zero when the light is zero.
- **Why the tests missed it:** they used one panel whose numbers happen to avoid the problem.
- **How to catch it:** ask for the power at zero light for every panel in the package's own list. Each answer must be exactly zero.
- **Fix:** set the voltage to zero when there is no light, and keep "missing" only when the temperature is missing.
- **Check:** [`test_no_light_no_power.py`](checks/test_no_light_no_power.py)

## Repeat it

`run.py` takes the code just before and just after each fix. The entry passes only if the package's own tests pass with the error, the new check fails with it, and the new check passes after the fix. It uses no AI and does not change your clones.

Make full clones and environments as in [`trial/README.md`](../trial/README.md#repeat-the-scoring), then:

```
env-pvlib/Scripts/python -m pip install statsmodels
python catalogue/run.py --pvlib pvlib env-pvlib/Scripts/python --metpy metpy env-metpy/Scripts/python
```

On 30 December 2026 all three passed, in under a minute on Windows. Only the test file for the affected code was run on the version with the error, not the whole test suite.
