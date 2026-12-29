---
name: science-checks
description: Add tests to scientific Python code that catch wrong science, not only crashes.
---
# Science checks

Goal: add checks that would fail if a formula, unit, sign, limit or missing-value rule in the code were wrong.

1. Read the module and its existing tests. For each public function list: the formula, units, sign and angle conventions, limits (min, max, clip), special-case branches (where, if, masks) and what happens to missing values.
2. For each item ask: "If this line were wrong or removed, would an existing test fail?" If not, add a check for it. Take the items no test reaches first.
3. Use realistic inputs. Avoid inputs that hide errors: zero, one, 45 or 90 degrees, or a term multiplied by zero.
4. For each limit and special case, test below, at and above the boundary, and check the value on both sides.
5. For missing values, put NaN (or a masked value) in the input and check exactly which outputs are missing and which are not. Missing must not turn into zero.
6. Take each expected value from a source outside the code: a published formula computed by hand in the test, a published table, a conservation law, a physical limit, a symmetry, or a known change when the input changes. Write the source in a comment. Never paste in the code's own output as the expected value.
7. Prefer checks through the public functions with several steps together, as a researcher would call them.
8. If a check fails on the current code, do not loosen it. Leave it out of the test file and report it for a person to decide.
