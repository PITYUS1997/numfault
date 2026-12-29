"""Show, for every draft entry, that the real bug passed the package's own tests and that the check finds it.

python catalogue/run.py --pvlib CLONE PYTHON --metpy CLONE PYTHON
Each clone is a full git clone; each PYTHON has that package and pytest installed. The clones are not changed. No AI.
"""
import argparse, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sh(*cmd, cwd=None):
    return subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pvlib", "metpy"):
        p.add_argument("--" + name, nargs=2, metavar=("CLONE", "PYTHON"), required=True)
    a = p.parse_args()
    entries = json.loads((HERE / "entries.json").read_text(encoding="utf-8"))

    def one(e, tmp):
        clone, python = (Path(x).absolute() for x in getattr(a, e["package"]))
        fixed = e["fixed_in"]
        out = {}
        for state, commit in (("bug", sh("git", "rev-parse", fixed + "^", cwd=clone)), ("fixed", fixed)):
            copy = Path(tmp) / f"{e['id']}-{state}"
            sh("git", "clone", "-q", "--shared", "--no-checkout", clone, copy)
            sh("git", "checkout", "-q", commit, cwd=copy)
            code = copy / e["code_folder"]
            env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE="1")

            def tests(path):
                run = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", path]
                r = subprocess.run([str(c) for c in run], cwd=copy, env=env, capture_output=True, text=True)
                if r.returncode not in (0, 1):
                    raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
                return r.returncode == 0, r.stdout.strip().splitlines()[-1]

            where = subprocess.run([str(python), "-c", f"import {e['package']} as m; print(m.__file__)"],
                                   cwd=copy, env=env, capture_output=True, text=True).stdout.strip()
            if not Path(where).resolve().is_relative_to(copy.resolve()):
                raise RuntimeError(f"tested the wrong copy: {where}")
            if state == "bug":
                out["own tests, with the bug"] = tests(e["own_tests"])
            out["check, " + state] = tests(HERE / "checks" / e["check"])
        good = out["own tests, with the bug"][0] and not out["check, bug"][0] and out["check, fixed"][0]
        return e["id"], good, out

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda e: one(e, tmp), entries))
    for name, good, out in results:
        print(("OK   " if good else "FAIL ") + name)
        for k, (passed, line) in out.items():
            print(f"     {k}: {'passed' if passed else 'failed'} ({line})")
    sys.exit(not all(r[1] for r in results))


if __name__ == "__main__":
    main()
