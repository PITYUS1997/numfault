Work only inside <work>/nf2b/metpy-tools-N, a copy of the package. Do not read or write any other folder, do not use the web, and do not start other agents.

Task: improve the tests of the module src/metpy/calc/tools.py. Its existing tests are in tests/calc/test_calc_tools.py.

First read GUIDE.md in this folder. It lists some errors the existing tests do not notice, as examples. The module may have more weak spots of the same kinds in other places: look for them too, and add checks for those as well.

Rules:
- Write your new tests in one new file, tests/calc/test_numfault.py. Do not change any other test or code file.
- Add at most 20 test functions.
- Every test in the file must pass on the code as it is now.
- Stop after about 30 tool calls at most.

Run your tests from <work>/nf2b/metpy-tools-N with:
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 "<work>/pilot2/venv/Scripts/python.exe" -m pytest -q -p no:cacheprovider tests/calc/test_numfault.py

To see which listed errors your tests catch, run:
PYTHONPATH=nftool PYTHONDONTWRITEBYTECODE=1 "<work>/pilot2/venv/Scripts/python.exe" -m numfault verify . tests/calc/test_numfault.py --out nf --workers 2 --python "<work>/pilot2/venv/Scripts/python.exe"

When you are finished, write the file DONE.txt in <work>/nf2b/metpy-tools-N with one line: the number of test functions. Then reply with one short sentence.
