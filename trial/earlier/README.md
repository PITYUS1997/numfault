# Two earlier trials

Both were run on 29 December 2026, before the NumFault guide existed.

## `pvlib-scan/`
A first scan of pvlib with a simpler script: 160 planted faults. `res.json` holds the outcome of each fault, `effect.py` and `recheck.py` are the follow-up checks.

## `metpy-checklist/`
Question: does a short general checklist (`SKILL.md`) help an AI agent write better tests?

- 45 planted faults in MetPy; 11 were missed by the full test suite (`res_metpy.json`).
- 16 agent runs on four modules. `A` = simple request, `B` = with the checklist, two runs each (`runs/`).
- **Result: the checklist did not help.** Each arm caught 4 of 22 (11 faults, two runs each), and always the same two faults (`res_ai.json`).

This is why the later guide lists the exact lines whose faults were missed, instead of general advice.
The `A` runs on `thermo` and `tools` are the MetPy runs without the guide in the main pilot.

`SKILL.sha256` holds the checksum of the checklist taken before the runs. `prog`, imported by some scripts, only drew a progress window and is not included.
