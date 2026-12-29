"""Repeat the scoring of the pilots from the stored tests. Uses no AI and no GPU.

    python trial/rescore.py --pvlib CHECKOUT PYTHON --metpy CHECKOUT PYTHON

CHECKOUT is a clean copy of the package at the commit named in trial/README.md,
PYTHON is the interpreter of an environment in which its own tests run.
Give one package to score only that one.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from numfault.engine import Project  # noqa: E402


def stored_runs(package):
    """(round, run name, module, with the guide?, test file)"""
    for number in (1, 2):
        for d in sorted((HERE / f"runs/round{number}").glob(f"{package}-*")):
            pk, module, arm = d.name.split("-")
            yield number, d.name, f"{pk}-{module}", arm == "N", d / "test_numfault.py"
    if package == "metpy":  # the two runs without the guide come from the earlier trial
        for module in ("thermo", "tools"):
            for i in (1, 2):
                d = HERE / f"earlier/metpy-checklist/runs/{module}-A{i}"
                yield 0, f"metpy-{module}-K{i}", f"metpy-{module}", False, d / "test_extra.py"


def published():
    out = {}
    for number in (1, 2):
        for r in json.loads((HERE / f"round{number}.json").read_text(encoding="utf8")):
            n = 0 if r["run"][-1].isdigit() else number
            out[n, r["run"]] = (set(r["shown"]), set(r["hidden"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pvlib", "metpy"):
        ap.add_argument(f"--{name}", nargs=2, metavar=("CHECKOUT", "PYTHON"))
    ap.add_argument("--jobs", type=int, default=4, help="runs scored at the same time")
    a = ap.parse_args()
    split = json.loads((HERE / "split.json").read_text(encoding="utf8"))
    old = published()
    work = []
    for package in ("pvlib", "metpy"):
        if getattr(a, package):
            work += [(package, *getattr(a, package), *run) for run in stored_runs(package)]
    if not work:
        ap.error("give --pvlib, --metpy or both")

    def score(job):
        package, checkout, python, number, run, module, guided, file = job
        python = str(Path(python).absolute())                    # the tests run in another folder
        report = json.loads((HERE / f"reports/{package}/report.json").read_text(encoding="utf8"))
        shown, hidden = split[module]["shown"], split[module]["hidden"]
        report["faults"] = [f for f in report["faults"] if f["id"] in shown + hidden]
        with Project(checkout, report["package"], report["tests"], python, 2, report["pytest_args"], log=lambda _: None) as p:
            caught = p.verify(report, [file])["caught"]
        return job, {i for i in shown if caught[i]}, {i for i in hidden if caught[i]}, len(shown), len(hidden)

    different, total = 0, {}
    with ThreadPoolExecutor(a.jobs) as pool:
        for job, shown, hidden, n_shown, n_hidden in pool.map(score, work):
            package, _, _, number, run, _, guided, _ = job
            same = old.get((number, run)) == (shown, hidden)
            different += not same
            print(f"{'earlier' if not number else f'round {number}'}  {run:22} shown {len(shown)}/{n_shown}  hidden {len(hidden)}/{n_hidden}"
                  f"  {'same as published' if same else 'DIFFERENT from published'}", flush=True)
            for r in ((1, 2) if not number else (number,)):   # the earlier runs count in both rounds, as an average of two
                t = total.setdefault((r, guided), [0, 0])
                share = 1 if number else 0.5
                t[0] += share * len(hidden)
                t[1] += share * n_hidden
    print()
    for (r, guided), (hit, n) in sorted(total.items()):
        print(f"round {r}, {'with the guide' if guided else 'simply asked'}: {hit:g} of {n:g} hidden faults caught")
    print("Every run matches the published scores." if not different else f"{different} runs differ from the published scores.")
    return bool(different)


if __name__ == "__main__":
    sys.exit(main())
