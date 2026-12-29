# Pilot files

## Agent and versions

Every test-writing run, in both rounds and in the earlier MetPy trial, used one AI model: Claude Sonnet 5.6 (`claude-sonnet-5-6`, medium effort) in Claude Code 2.1.358. Python 3.13.7 on Windows 11. pvlib at `6ecdde2`, MetPy at `db46823`.

## Repeat the scoring

The agent-written tests are stored here, so the scores can be computed again without AI or a GPU:

```
git clone https://github.com/pvlib/pvlib-python.git pvlib
git -C pvlib checkout 6ecdde2
python -m venv env-pvlib
env-pvlib/Scripts/python -m pip install -r trial/requirements-pvlib.txt
env-pvlib/Scripts/python -m pip install --no-deps -e ./pvlib

git clone https://github.com/Unidata/MetPy.git metpy
git -C metpy checkout db46823
python -m venv env-metpy
env-metpy/Scripts/python -m pip install -r trial/requirements-metpy.txt
env-metpy/Scripts/python -m pip install --no-deps -e ./metpy

python trial/rescore.py --pvlib pvlib env-pvlib/Scripts/python --metpy metpy env-metpy/Scripts/python
```

On Linux and macOS write `bin` instead of `Scripts`; this has been tried on Windows only. If a scan says that a file has changed, clone with `-c core.autocrlf=false`. On 29 December 2026, with fresh copies and environments, all 25 runs gave the published scores in about a minute.

This repeats the scoring, not the agent runs: an agent would write different tests each time.

## Skipped pvlib tests

The pilot ran pvlib without some optional packages (statsmodels, numba, PySAM, solarfactors), so 62 of its tests were skipped. That could have made pvlib's tests look weaker than they are. On 30 December 2026 the affected test files were run again with those packages on each of the 37 missed faults: none was caught, so the counts stay the same. Five tests that need separately downloaded C code were still skipped. The MetPy calculation tests had no skipped tests.

`skipped_tests.py` repeats this; it takes about five minutes.

## Files

- `PLAN.md`, `PLAN2.md`: the plans, written before the guided runs; `PLAN.sha256` holds their checksums
- `NOTES.md`: results and what went wrong on the way
- `reports/`: what NumFault found in pvlib and MetPy
- `runs/`: the task and the tests written by the agent in each run. `K` = simple request, `N` = with the guide
- `round1.json`, `round2.json`: scores
- `corrections/`: suggested corrections, tested in copies only
- `earlier/`: two earlier trials, including the one where a general checklist did not help
- `raw/`: unprocessed output: the unused early score, summaries of the scans, and the checks of the suggested corrections
- Folder names of the author's computer were removed from the raw output
- `rescore.py`, `requirements-*.txt`: repeat the scoring, see above
- `skipped_tests.py`: see above
- `margin_simulation.py`: the simulation behind the numbers in [`PROTOCOL-DRAFT.md`](../PROTOCOL-DRAFT.md)
- The other `*.py` files are the scripts as they were run. They contain local paths and need editing to run elsewhere
