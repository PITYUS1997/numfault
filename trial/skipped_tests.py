"""Run the pvlib tests that the pilot had skipped on each of the 37 missed faults. No AI.

python trial/skipped_tests.py CLONE PYTHON
CLONE is a pvlib clone; PYTHON has requirements-pvlib.txt plus statsmodels, numba, nlr-pysam and solarfactors.
"""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from numfault.faults import plant

TESTS = ["tests/bifacial/test_pvfactors.py", "tests/ivtools/sdm", "tests/test_irradiance.py",
         "tests/test_solarposition.py", "tests/test_spa.py"]


def run(fault, clone, python):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy = Path(tmp).resolve() / "copy"
        subprocess.run(["git", "clone", "-q", "--shared", "-n", clone, copy], check=True)
        subprocess.run(["git", "checkout", "-q", "6ecdde2"], cwd=copy, check=True)
        if fault:
            path = copy / fault["file"]
            path.write_bytes(plant(path.read_bytes(), fault))
        env = dict(os.environ, PYTHONPATH=str(copy), OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        where = subprocess.run([python, "-c", "import pvlib; print(pvlib.__file__)"], cwd=copy, env=env,
                               capture_output=True, text=True).stdout.strip()
        if not Path(where).resolve().is_relative_to(copy):
            raise RuntimeError(f"tested the wrong copy: {where}")
        r = subprocess.run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS], cwd=copy, env=env,
                           capture_output=True, text=True)
        if r.returncode not in (0, 1):
            raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
        return r.returncode == 0, r.stdout.strip().splitlines()[-1]


if __name__ == "__main__":
    clone, python = (str(Path(x).absolute()) for x in sys.argv[1:3])
    report = json.loads((HERE / "reports/pvlib/report.json").read_text(encoding="utf-8"))
    missed = [f for f in report["faults"] if f["status"] == "missed"]
    with ThreadPoolExecutor(10) as pool:
        (clean, line), *rest = pool.map(lambda f: run(f, clone, python), [None] + missed)
    print("unmodified:", line)
    if not clean:
        sys.exit("the tests must pass on the unmodified code first")
    for f, (passed, line) in zip(missed, rest):
        if not passed:
            print("caught:", f["id"], f["file"], f["line"], line)
    print(f"{len(missed)} faults, {sum(not p for p, _ in rest)} caught by the tests the pilot had skipped")
