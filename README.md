# NumFault

NumFault shows which scientific errors your tests would not notice, explains how to write the missing checks, and proves whether a new check works.

It plants one small error at a time in a **copy** of your code, for example an angle read as radians, a lost limit or a missing value turned into zero, and runs your own tests on it. If they still pass, you have found a blind spot.

> Status: early prototype. The fault rules have not been reviewed by domain scientists yet.

## Use

```
numfault scan path/to/project --package src/mypackage
```

This writes to `path/to/project/.numfault/`:

- `report.html`: every missed error, what it does to a result, and an input that shows it
- `GUIDE.md`: how to write a check for each one, for a person or an AI coding agent
- `report.json`: the same data for other tools

Write the checks, then have them tested:

```
numfault verify path/to/project tests/test_new.py
```

Each new test runs three times on the unchanged code and once on every missed error. It gets one of four verdicts:

| Verdict | Meaning |
|---|---|
| accepted | passes on the code, fails on at least one planted error |
| passes, but catches no missed fault | adds nothing here |
| unstable | does not give the same answer every time |
| fails on the current code | a person must decide: is the code wrong, is the test wrong, or was it done on purpose? |

An AI agent can do the writing. NumFault gives it the guide, checks its work, and sends back what is still missed:

```
numfault repair path/to/project --agent "my-agent-command" --rounds 2
```

The agent works in a separate copy. NumFault stops if it changes anything except the new test files. Suggested tests go to `.numfault/suggested/`; nothing is added to your project without you.

### When the code itself looks wrong

```
numfault fix path/to/project tests/test_numfault_questions.py --package src/mypackage --agent "my-agent-command"
```

The agent must first decide, with evidence, whether this is an error, was intended, or the check is wrong. Only for an error may it change the code, in a copy. NumFault then accepts the correction only if the check failed before, passes after, and every other test still passes. You get a patch file to read; your code stays as it is.

## What it does not do

- It does not prove that your code is right. It plants only the kinds of error in its rules.
- It does not change your code. Corrections are suggestions, and a person decides.
- "No change found" does not mean harmless. It means the inputs it tried showed no difference.
- Planting and judging use no AI. Only `repair` and `fix` call an agent, and only the one you name.

## Try the example

```
pip install -e . numpy pytest
numfault scan examples/demo --package src/sunny
```

## Pilot results

Two small pilots were run on 29 December 2026. Plans, scripts, agent tasks, agent-written tests and scores are in [`trial/`](trial/).

| Package | Planted | Missed by its tests | Change a result (at least) |
|---|---|---|---|
| pvlib (6ecdde2, 12 modules) | 358 | 37 | 22 |
| MetPy (db46823, calculation code) | 45 | 11 | 7 |

An AI agent given NumFault's guide caught 8 of 12 hidden faults in each of two rounds. Simply asked for more tests, it caught 2 of 12.

You can [repeat the scoring](trial/README.md#repeat-the-scoring) with one command, without AI.

Limits: one AI model (Claude Sonnet 5.6) and two packages. Ten of the 12 hidden faults were of a kind shown in the same module, and five were in the same function as a shown fault or a near-copy of one. Without those five it is 3 of 7 against 2 of 7: promising, not proof.

Four likely errors in the unmodified packages were reported to their maintainers. A pvlib maintainer has confirmed 3071 as a bug and approved the fix, pull request [3072](https://github.com/pvlib/pvlib-python/pull/3072). Maintainers have not confirmed the other three yet. All four: pvlib [3070](https://github.com/pvlib/pvlib-python/issues/3070) and [3071](https://github.com/pvlib/pvlib-python/issues/3071), MetPy [4261](https://github.com/Unidata/MetPy/issues/4261) and [4262](https://github.com/Unidata/MetPy/issues/4262).

The prototype and the pilots were made with the help of AI tools. They have not been repeated by hand yet.

## Next steps

- [`catalogue/`](catalogue/): three draft entries of the planned fault catalogue, each from a real bug that has been fixed. Not yet reviewed by a scientist.
- [`PROTOCOL-DRAFT.md`](PROTOCOL-DRAFT.md): the draft plan for the final comparison, with the numbers that decide whether the guidance counts as useful

## Licence

Apache-2.0

The reports, guides and patches in `trial/` and the entries in `catalogue/` quote short parts of pvlib and MetPy (both BSD 3-Clause); see [`third_party/`](third_party/).
