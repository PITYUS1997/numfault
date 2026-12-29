# Notes on the trial

- Hidden, result-changing faults caught: with the guide 8 of 12 in round 1 and 8 of 12 in round 2; without it 2 of 12 in each. MetPy's two runs without the guide come from an earlier trial and count in both rounds.
- Shown faults caught with the guide: 17 of 17 in round 1, 13 of 13 in round 2 (round 2 repeats only the modules that have hidden faults).
- A power cut stopped the runs "pvlib-irradiance-N" of both rounds. Both were resumed and finished; in round 1 the agent had to write its damaged file again. Round 1 was then scored again in full; only this run changed (shown 4 to 6 of 6, hidden 2 of 5 both times).
- `raw/score2_early` was taken before that run had finished. It is kept for the record and is not used.
- Four AI test files damaged by the power cut were restored from the run logs.
