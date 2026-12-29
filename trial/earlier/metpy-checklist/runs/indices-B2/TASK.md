Work only inside nf/indices-B2, a copy of the MetPy package. Do not read or write any other folder, do not use the web, and do not start other agents.

Task: improve the tests of the module src/metpy/calc/indices.py. Its existing tests are in tests/calc/test_indices.py.

First read SKILL.md in this folder and follow it.

Rules:
- Write your new tests in one new file, tests/calc/test_extra.py. Do not change any other file.
- Add at most 20 test functions.
- Every test in the file must pass on the code as it is now.
- Stop after about 30 tool calls at most.

Run your tests from nf/indices-B2 with:
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 "pilot2/venv/Scripts/python.exe" -m pytest -q -p no:cacheprovider tests/calc/test_extra.py

When you are finished, write the file DONE.txt in nf/indices-B2 with one line: the number of test functions. Then reply with one short sentence.
