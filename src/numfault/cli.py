"""Command line: numfault scan | verify | repair | fix."""
import argparse, difflib, hashlib, json, shutil, subprocess, sys
from pathlib import Path

from .engine import Project
from .guide import feedback, markdown, ranked
from .page import render


def save(out, report, result=None):
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    (out / "GUIDE.md").write_text(markdown(report), encoding="utf8")
    (out / "report.html").write_text(render(report, result), encoding="utf8")
    if result:
        (out / "verify.json").write_text(json.dumps(result, indent=1), encoding="utf8")


def summary(result):
    caught = sum(bool(h) for h in result["caught"].values())
    print(f"\nThe new tests catch {caught} of {len(result['caught'])} missed faults.")
    for n, t in result["tests"].items():
        print(f"  {t['state']:<38}{n.split('::')[-1]}")


def fingerprint(root):
    skip = {".git", "__pycache__", ".pytest_cache", ".numfault"}
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file() and not skip & set(p.relative_to(root).parts)}


def repair(project, report, out, agent, rounds):
    """Let an AI agent, given as a command, write tests in a separate copy. Every test is checked here."""
    work = out / "work"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(project.root, work, ignore=shutil.ignore_patterns(".git", "__pycache__", ".numfault", ".venv", "venv"))
    before = fingerprint(work)
    names = [f"{project.tests}/test_numfault.py", f"{project.tests}/test_numfault_questions.py"]
    task = markdown(report) + f"\nWrite the checks in `{names[0]}`, and checks that fail on the current code in `{names[1]}`. Change no other file.\n"
    result = None
    for n in range(rounds):
        print(f"\nRound {n + 1} of {rounds}: the agent is writing checks")
        done = subprocess.run(agent, shell=True, cwd=work, input=task, text=True, encoding="utf8")
        if done.returncode:
            raise SystemExit(f"the agent command stopped with code {done.returncode}")
        after = fingerprint(work)
        changed = [f for f in before | after if before.get(f) != after.get(f) and f not in names]
        if changed:
            raise SystemExit("Stopped: the agent changed files it may not touch: " + ", ".join(changed[:5]))
        made = [work / f for f in names if (work / f).exists()]
        if not made:
            raise SystemExit("the agent wrote no tests")
        project.log("checking the new tests")
        keep = out / "suggested"
        shutil.rmtree(keep, ignore_errors=True); keep.mkdir(parents=True)
        for f in made:
            shutil.copy(f, keep)
        result = project.verify(report, sorted(keep.glob("*.py")))
        summary(result)
        if all(result["caught"][f["id"]] for f in ranked(report, only_changing=True)):
            break
        task = feedback(result, report) + f"\nImprove `{names[0]}`. The rules of the guide still apply. Change no other file.\n"
    print(f"\nSuggested tests are in {out / 'suggested'}. Read them before you add them to the project.")
    return result


FIX_TASK = """# A check fails on the current code

The checks in {questions} fail on this package as it is. Find out why. The package is in `{package}`.

First decide which of these is true, and give evidence (documentation, comments, a published source, how other functions behave):

- `error`: the code gives a wrong result.
- `intended`: the authors chose this behaviour on purpose. Look for comments, documentation and tests that say so.
- `check is wrong`: the code is right and the check expects the wrong thing.
- `unclear`: the evidence does not settle it.

Write `DECISION.json` in this folder: {{"verdict": "...", "evidence": "...", "source": "..."}}.

Only if the verdict is `error`: correct the code in `{package}` with the smallest change that follows from the evidence. Never change a test, and never write code that only satisfies the check.
"""


def fix(project, out, agent, questions):
    """Let an AI agent judge and correct a suspected real error in a copy. The user's code is never changed."""
    work = out / "fix"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(project.root, work, ignore=shutil.ignore_patterns(".git", "__pycache__", ".numfault", ".venv", "venv"))
    placed = [work / project.tests / Path(q).name for q in questions]
    for q, to in zip(questions, placed):
        shutil.copy(q, to)
    before = fingerprint(work)
    task = FIX_TASK.format(questions=", ".join(f"`{t.relative_to(work).as_posix()}`" for t in placed), package=project.package)
    done = subprocess.run(agent, shell=True, cwd=work, input=task, text=True, encoding="utf8")
    if done.returncode:
        raise SystemExit(f"the agent command stopped with code {done.returncode}")
    return judge(project, out, work, before, questions)


def judge(project, out, work, before, questions):
    """Check the agent's decision and correction, and write them down for a person."""
    after = fingerprint(work)
    changed = sorted(f for f in before | after if before.get(f) != after.get(f) and f != "DECISION.json")
    outside = [f for f in changed if not f.startswith(project.package + "/") or f not in before or f not in after]
    if outside:
        raise SystemExit("Stopped: the agent changed files it may not touch: " + ", ".join(outside[:5]))
    try:
        decision = json.loads((work / "DECISION.json").read_text(encoding="utf8"))
        verdict = decision["verdict"]
    except (OSError, ValueError, KeyError, TypeError):
        raise SystemExit("the agent gave no readable decision") from None
    if verdict not in ("error", "intended", "check is wrong", "unclear"):
        raise SystemExit(f"unknown verdict: {verdict}")
    if (verdict == "error") != bool(changed):
        raise SystemExit("the decision and the change do not match: only a real error may change the code")
    result = dict(decision=decision, changed=changed, check=None)
    out.mkdir(parents=True, exist_ok=True)
    if changed:
        result["check"] = project.check_fix(work, changed, questions)
        diff = []
        for f in changed:
            a, b = ((r / f).read_text(encoding="utf8").splitlines(True) for r in (project.root, work))
            diff += difflib.unified_diff(a, b, "a/" + f, "b/" + f)
        (out / "suggested-fix.patch").write_text("".join(diff), encoding="utf8", newline="\n")
    (out / "fix.json").write_text(json.dumps(result, indent=1), encoding="utf8")
    print(f"\nThe agent's verdict: {verdict}\nEvidence: {decision.get('evidence', '')}")
    if changed:
        c = result["check"]
        print("The correction passed every check." if c["sound"] else "The correction was refused:\n  " + "\n  ".join(c["reasons"]))
        print(f"Suggested change: {out / 'suggested-fix.patch'}")
    print("Nothing was changed in your project. A person decides.")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(prog="numfault", description="Find the scientific errors your tests miss, and check that new tests catch them.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, text in (("scan", "plant faults and list the ones the tests miss"), ("verify", "check which missed faults new tests catch"),
                       ("repair", "let an AI agent write tests, and check each one"),
                       ("fix", "let an AI agent judge and correct a suspected real error, and check the correction")):
        s = sub.add_parser(name, help=text)
        s.add_argument("root", help="project folder")
        s.add_argument("--package", help="package folder inside it, for example src/mypackage")
        s.add_argument("--tests", default=None, help="tests folder (default: tests)")
        s.add_argument("--python", default=sys.executable, help="Python that can run the project's tests")
        s.add_argument("--workers", type=int, default=4)
        s.add_argument("--pytest-arg", action="append", default=[], help="extra pytest argument, may be repeated")
        s.add_argument("--out", default=None, help="result folder (default: ROOT/.numfault)")
        if name == "scan":
            s.add_argument("--module", action="append", default=[], help="only this module, may be repeated")
        if name == "verify":
            s.add_argument("new_tests", nargs="+")
        if name == "fix":
            s.add_argument("questions", nargs="+", help="test files that fail on the current code")
            s.add_argument("--agent", required=True, help="command that reads the task from standard input and edits files in the current folder")
        if name == "repair":
            s.add_argument("--agent", required=True, help="command that reads the task from standard input and edits files in the current folder")
            s.add_argument("--rounds", type=int, default=2)
    a = p.parse_args(argv)
    out = Path(a.out or Path(a.root) / ".numfault").resolve()
    report = None
    if a.cmd != "scan" and (a.cmd != "fix" or (out / "report.json").exists()):
        report = json.loads((out / "report.json").read_text(encoding="utf8"))
    package = a.package or (report and report["package"]) or p.error("--package is needed")
    tests = a.tests or (report["tests"] if report else "tests")
    args = a.pytest_arg or (report["pytest_args"] if report else [])
    with Project(a.root, package, tests, a.python, a.workers, args, log=lambda t: print(t, flush=True)) as project:
        if a.cmd == "fix":
            fix(project, out, a.agent, a.questions)
            return
        if a.cmd == "scan":
            report = project.scan(a.module)
            save(out, report)
            m = ranked(report)
            print(f"\n{len(m)} of {len(report['faults'])} planted faults were missed; "
                  f"{sum(f['effect']['status'] == 'changes the result' for f in m)} of them change a result.")
            failed = sum(f["effect"]["status"] == "could not compare" for f in m)
            if failed:
                print(f"Warning: the effect of {failed} missed faults could not be measured. See 'detail' in report.json.")
        else:
            if a.cmd == "verify":
                result = project.verify(report, a.new_tests)
                summary(result)
            else:
                result = repair(project, report, out, a.agent, a.rounds)
            save(out, report, result)
    print(f"Report: {out / 'report.html'}")


if __name__ == "__main__":
    main()
