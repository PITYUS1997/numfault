# Draft plan for the final comparison

> **Draft, 30 December 2026.** Written before any of this work has started. Paid scientific reviewers may change it. The final version, with its checksum, is published before the final run. Changes are listed at the end.

**Question:** does the skill help an AI coding agent catch scientific mistakes it has not been shown?

## Packages

pvlib and MetPy are for development only. The comparison uses two new packages from other fields. They are chosen after a scan has shown that they have enough missed faults, and before any agent run.

## What is hidden

1. Before the skill is written, a reviewer reserves half of the fault patterns at random. They stay out of the skill, the guide and version 0.5. The author knows them, so a reviewer checks the skill for hints.
2. For the other patterns, the functions are split in half at random. The guide shows the misses in one half and hides the rest. Near-copies stay in the same half.

All hidden faults count in the main result. The reserved patterns are also reported separately and are published after the final run.

## What is compared

The same agent, model version and spending limit, without web access:

| Way | The agent gets |
|---|---|
| A | a simple request for more tests |
| B | the skill |
| C | the skill, the guide and the check command |

Each way runs three times on each new package. The main comparison is B against A. C against A is judged by the same rule. C gives guidance and feedback together, so it cannot show which of the two helped.

## Scoring

- The hidden faults that change a result are listed before the runs. Near-copies count once.
- A fault is caught if a new test passes on the correct code and fails with the fault. The three runs are averaged.
- Scoring uses no generative AI.
- Uncertainty: a 90% interval, made by resampling whole functions, not single runs.

## What counts as useful

The skill counts as useful if all of these are true:

1. It catches a larger share than A in both new packages.
2. Over both packages, the share is at least **15 percentage points** larger.
3. The lower end of the interval is above zero.
4. Reviewers judge a random sample of the checks without knowing where each came from. They do not reject a larger share of B's checks than of A's.

With fewer than **20 different hidden faults** in total, or fewer than 8 in one package, the result is called inconclusive. The result is published either way.

## Where the numbers come from

[`trial/margin_simulation.py`](trial/margin_simulation.py) simulates 2,000 studies for each case, with a simple request catching about 20% of the faults, close to the pilot's 2 of 12. Rules 1 to 3, with 20 faults and a margin of 15 points:

| True improvement | Studies that would call the skill useful |
|---|---|
| none | about 0.2% |
| 15 points | about 45% |
| 30 points | about 90% |
| 50 points | almost all |

So a small improvement could be missed, and a result that misses the margin does not prove that the skill is useless. The simulation treats every fault as separate and splits them evenly between the packages; real faults are less tidy.

Twenty is not a formality. The pilots found 29 result-changing misses in two packages before anything was hidden. If a scan finds too few, more faults are planted or another package is chosen, before any agent run.

## Repeat with an open model

The comparison is repeated on two packages with a fixed version of an open AI model. This is reported separately and does not change the main result. If the project runs late, this repeat is dropped, and the report says so.

## Changes

None yet.
