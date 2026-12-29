# Pilot files

- `PLAN.md`, `PLAN2.md`: the plans, written before the guided runs; `PLAN.sha256` holds their checksums
- `NOTES.md`: results and what went wrong on the way
- `reports/`: what NumFault found in pvlib and MetPy
- `runs/`: the task and the tests written by the agent in each run. `K` = simple request, `N` = with the guide
- `round1.json`, `round2.json`: scores
- `corrections/`: suggested corrections, tested in copies only
- `earlier/`: two earlier trials, including the one where a general checklist did not help
- `raw/`: unprocessed output: the unused early score, summaries of the scans, and the checks of the suggested corrections
- Folder names of the author's computer were removed from the raw output
- `*.py`: the scripts as they were run. They contain local paths and need editing to run elsewhere
