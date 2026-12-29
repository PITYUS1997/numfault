Work only inside <work>/nf2b/pvlib-singlediode-K, a copy of the package. Do not read or write any other folder, do not use the web, and do not start other agents.

Task: improve the tests of the module pvlib/singlediode.py. Its existing tests are in tests/test_singlediode.py.

Rules:
- Write your new tests in one new file, tests/test_numfault.py. Do not change any other test or code file.
- Add at most 20 test functions.
- Every test in the file must pass on the code as it is now.
- Stop after about 30 tool calls at most.

Run your tests from <work>/nf2b/pvlib-singlediode-K with:
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 "<work>/pilot/venv/Scripts/python.exe" -m pytest -q -p no:cacheprovider tests/test_numfault.py

When you are finished, write the file DONE.txt in <work>/nf2b/pvlib-singlediode-K with one line: the number of test functions. Then reply with one short sentence.
