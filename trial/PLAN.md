# Trial plan (written before any AI run)

Question: does the NumFault guide help an AI agent write checks that catch faults the existing tests miss?

- Faults: every fault the tool plants in the 12 pvlib modules and the MetPy `calc` package that the tests miss and that changes a result in the tool's replay. MetPy files outside `calc` are dropped: their own tests were not in the test folder used.
- In each module half of these faults (rounded up, drawn at random with seed 2026) are SHOWN in the guide. The other half stay HIDDEN from the agent.
- K = simple request to improve the tests. N = the same request plus the guide and the verify command, which knows only the shown faults. Same model, at most 20 test functions, about 30 tool calls, one run per module.
- For MetPy the two earlier plain-request runs per module (A1, A2) serve as K; they were made before this tool existed.
- A catch: a test that passes three times on the correct code and fails on the faulty copy. Decided by the tool, not by AI.
- Shown and hidden faults are always reported separately. Catching a shown fault proves that the repair loop works; only hidden faults say whether the guide helps in general.
