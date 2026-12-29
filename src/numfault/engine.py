"""Run the package's own tests against one planted fault at a time, always in separate copies."""
import hashlib, json, math, os, pickle, queue, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .faults import RULES, find_faults, plant

HERE = Path(__file__).resolve().parent
SKIP = shutil.ignore_patterns(".git", ".hg", ".tox", ".venv", "venv", "node_modules", "__pycache__", ".numfault", "docs", "build", "dist")
GROUP = {"recorded": 0, "changed": 1, "gap": 2, "zero": 3, "negative": 4}


class Project:
    def __init__(self, root, package, tests="tests", python=sys.executable, workers=4, pytest_args=(), timeout=600, log=print):
        self.root, self.package = Path(root).resolve(), Path(package).as_posix().strip("/")
        self.tests, self.python = Path(tests).as_posix().strip("/"), str(python)
        self.workers, self.pytest_args, self.timeout, self.log = max(1, workers), list(pytest_args), timeout, log
        if not (self.root / self.package).is_dir():
            raise SystemExit(f"package folder not found: {self.root / self.package}")
        self.import_root = Path(self.package).parent.as_posix()
        self.name = Path(self.package).name
        self.tmp = None

    def __enter__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="numfault-"))
        (self.tmp / "helpers").mkdir()                       # only our plugin goes on the path, not our site-packages
        for name in ("capture", "replay"):                   # and not our own modules, which could hide others of the same name
            shutil.copy(HERE / f"_{name}.py", self.tmp / "helpers" / f"numfault_{name}.py")
        self.copies = queue.Queue()
        for i in range(self.workers):
            d = self.tmp / f"c{i}"
            shutil.copytree(self.root, d, ignore=SKIP)
            self.copies.put(d)
        return self

    def __exit__(self, *_):
        shutil.rmtree(self.tmp, ignore_errors=True)

    # --- running things in a copy -------------------------------------------------
    def env(self, d, **more):
        paths = [str(d / self.import_root), str(self.tmp / "helpers")]
        return dict(os.environ, PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf8", **more)

    def run(self, d, args, **env):
        low = {"creationflags": 0x4000} if os.name == "nt" else {}
        try:
            r = subprocess.run([self.python, *map(str, args)], cwd=d, env=self.env(d, **env), capture_output=True, text=True,
                               encoding="utf8", errors="replace", timeout=self.timeout, **low)
            return r.returncode, r.stdout + r.stderr
        except subprocess.TimeoutExpired:
            return 124, "time limit reached"

    def pytest(self, d, targets, *extra, **env):
        code = ("import sys,os,importlib,pytest;m=importlib.import_module(%r);p=os.path.normcase(os.path.abspath(m.__file__));"
                "sys.exit(pytest.main(sys.argv[1:]) if p.startswith(os.path.normcase(%r)) else 'wrong copy imported: '+p)") % (self.name, str(d))
        return self.run(d, ["-c", code, "-q", "--tb=no", "-p", "no:cacheprovider", *self.pytest_args, *extra, *targets], **env)

    def with_fault(self, fault, job):
        d = self.copies.get()
        try:
            if fault is None:
                return job(d)
            p = d / fault["file"]
            before = p.read_bytes()
            try:
                p.write_bytes(plant(before, fault))
                return job(d)
            finally:
                p.write_bytes(before)
        finally:
            self.copies.put(d)

    def map(self, f, items):
        with ThreadPoolExecutor(self.workers) as e:
            return list(e.map(f, items))

    # --- step 1: plant and test ---------------------------------------------------
    def own_tests(self, file):
        stem = Path(file).stem
        hits = [p for p in (self.root / self.tests).rglob("test_*.py") if re.search(rf"(^|_){re.escape(stem)}(_|$)", p.stem[5:])]
        return sorted(p.relative_to(self.root).as_posix() for p in hits) or [self.tests]

    def scan(self, only=()):
        faults, hashes = [], {}
        for p in sorted((self.root / self.package).rglob("*.py")):
            rel = p.relative_to(self.root).as_posix()
            if (only and p.stem not in only) or "/tests/" in rel or p.name.startswith("test_"):
                continue
            source, found = find_faults(p.read_bytes())
            hashes[rel] = hashlib.sha256(source).hexdigest()
            for f in found:
                f.update(file=rel, id="F-" + hashlib.sha256(f"{rel}{f['kind']}{f['span']}{f['new']}".encode()).hexdigest()[:8])
            faults += found
        self.log(f"{len(faults)} possible faults in {len({f['file'] for f in faults})} files")
        sets = sorted({tuple(self.own_tests(f["file"])) for f in faults})
        bad = [(s, out) for s, (rc, out) in zip(sets, self.map(lambda s: self.with_fault(None, lambda d: self.pytest(d, s)), sets)) if rc]
        if bad:
            raise SystemExit("The tests must pass on the unchanged code first. They did not:\n" + bad[0][1][-1500:])

        def verdict(rc):
            return {0: "missed", 1: "caught", 124: "caught"}.get(rc, "broken")

        def first(f):
            rc, _ = self.with_fault(f, lambda d: self.pytest(d, self.own_tests(f["file"]), "-x"))
            f["status"] = verdict(rc)
            self.log(f"{f['id']} {f['file']}:{f['line']} {f['kind']}: {f['status']}")
        self.map(first, faults)

        def second(f):
            rc, _ = self.with_fault(f, lambda d: self.pytest(d, [self.tests], "-x"))
            f["status"] = verdict(rc)
            self.log(f"{f['id']} full test suite: {f['status']}")
        again = [f for f in faults if f["status"] == "missed" and self.own_tests(f["file"]) != [self.tests]]
        if again:
            # The unchanged code runs next to the faulty copies, so nobody waits for it; its result is checked first.
            clean, *_ = self.map(lambda f: self.with_fault(None, lambda d: self.pytest(d, [self.tests])) if f is None else second(f), [None, *again])
            if clean[0]:
                raise SystemExit("The full test suite must pass on the unchanged code first:\n" + clean[1][-1500:])
        self.effects([f for f in faults if f["status"] == "missed"])
        return dict(tool="numfault", project=self.name, package=self.package, tests=self.tests, pytest_args=self.pytest_args,
                    files=hashes, faults=faults)

    # --- step 2: what does a missed fault change? ----------------------------------
    def effects(self, missed):
        for f in missed:
            f["effect"] = dict(status="not reached")
        todo = [f for f in missed if f["function"]]
        for pick in (lambda f: self.own_tests(f["file"]), lambda f: [self.tests]):
            left = [f for f in todo if not f.get("_calls")]
            groups = {}
            for f in left:
                groups.setdefault(tuple(pick(f)), []).append(f)
            self.map(lambda g: self.with_fault(None, lambda d: self._capture(d, *g)), list(groups.items()))
        self.map(self._compare, [f for f in todo if f.get("_calls")])
        for f in missed:
            f.pop("_calls", None)

    def _capture(self, d, tests, faults):
        key = lambda f: f["file"] + ":" + f["function"]
        calls = self.tmp / ("calls-" + hashlib.sha256(repr((tests, sorted(map(key, faults)))).encode()).hexdigest()[:12] + ".pkl")
        t = [dict(key=key(f), function=f["function"], first=f["first"], path=str(d / f["file"])) for f in faults]
        self.pytest(d, tests, "-p", "numfault_capture", NUMFAULT_TARGETS=json.dumps(t), NUMFAULT_CALLS=str(calls))
        if calls.exists():
            seen = pickle.loads(calls.read_bytes())   # only bytes objects written by our own plugin
            for f in faults:
                if seen.get(key(f)):
                    f["_calls"] = str(calls)

    def _compare(self, f):
        module = ".".join(Path(f["file"]).relative_to(self.import_root).with_suffix("").parts).removesuffix(".__init__")

        def replay(d, tag):
            spec, out = self.tmp / f"{f['id']}-{tag}.json", self.tmp / f"{f['id']}-{tag}.out"
            spec.write_text(json.dumps(dict(module=module, path=str(d / f["file"]), function=f["function"], first=f["first"],
                                            key=f["file"] + ":" + f["function"], calls=f["_calls"])), encoding="utf8")
            rc, text = self.run(d, [self.tmp / "helpers" / "numfault_replay.py", spec, out])
            return json.loads(out.read_text(encoding="utf8")) if rc == 0 and out.exists() else text[-300:]
        a = self.with_fault(None, lambda d: replay(d, "a"))
        again = self.with_fault(None, lambda d: replay(d, "again"))
        b = self.with_fault(f, lambda d: replay(d, "b"))
        if any(isinstance(x, str) for x in (a, again, b)):
            f["effect"] = dict(status="could not compare", detail=next(x for x in (a, again, b) if isinstance(x, str)))
            self.log(f"{f['id']} effect: could not compare: {f['effect']['detail'][-150:]}")
            return
        found = []
        for x, y, z in zip(a, again, b):
            if difference(x["result"], y["result"]):
                continue                                     # not repeatable on the correct code: no evidence
            how = difference(x["result"], z["result"])
            if how:
                found.append((GROUP[x["group"]], how[0], len(str(x["shown"])), dict(
                    input=x["label"], group=x["group"], arguments=x["shown"], symptom=how[1], correct=brief(x["result"], z["result"]), faulty=brief(z["result"], x["result"]), series=series(x["result"], z["result"]))))
        found.sort(key=lambda t: t[:3])
        f["effect"] = dict(status="changes the result", differs=len(found), tried=len(a), example=found[0][3]) if found \
            else dict(status="no change found", tried=len(a))
        self.log(f"{f['id']} effect: {f['effect']['status']}")

    # --- step 3: do new tests really catch the faults? -------------------------------
    def verify(self, report, new_tests, repeats=3):
        new_tests = [Path(t).resolve() for t in new_tests]
        for file, h in report["files"].items():
            if hashlib.sha256((self.root / file).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h:
                raise SystemExit(f"{file} has changed since the scan; run the scan again")

        def job(d):
            names = []
            for t in new_tests:
                inside = t.is_relative_to(self.root / self.tests)
                to = d / (t.relative_to(self.root) if inside else Path(self.tests) / t.name)
                shutil.copy(t, to)
                names.append(to.relative_to(d).as_posix())
            rc, out = self.pytest(d, names, "-rA")
            state = dict((n, s) for s, n in re.findall(r"^(PASSED|FAILED|ERROR) (\S+)", out, re.M))
            return rc, state, out[-1500:]
        clean = self.map(lambda _: self.with_fault(None, job), range(repeats))
        if any(rc not in (0, 1) for rc, _, _ in clean):
            raise SystemExit("The new tests could not run on the unchanged code:\n" + next(o for rc, _, o in clean if rc not in (0, 1)))
        names = sorted({n for _, s, _ in clean for n in s})
        tests = {}
        for n in names:
            seen = {s.get(n) for _, s, _ in clean}
            tests[n] = dict(state="accepted" if seen == {"PASSED"} else "unstable" if "PASSED" in seen else "fails on the current code", catches=[])
        good = {n for n, t in tests.items() if t["state"] == "accepted"}

        missed = [f for f in report["faults"] if f["status"] == "missed"]

        def one(f):
            rc, state, _ = self.with_fault(f, job)
            hits = sorted(n for n in good if state.get(n) in ("FAILED", "ERROR"))
            return f["id"], hits
        caught = {}
        for i, hits in self.map(one, missed):
            for n in hits:
                tests[n]["catches"].append(i)
            caught[i] = hits
        for t in tests.values():
            if t["state"] == "accepted" and not t["catches"]:
                t["state"] = "passes, but catches no missed fault"
        return dict(tests=tests, caught=caught, repeats=repeats)


    # --- step 4: is a suggested correction of the code itself sound? ------------------
    def check_fix(self, fixed, changed, questions, repeats=3):
        """`fixed` is a folder holding the corrected files listed in `changed`; `questions` are the checks that fail today."""
        questions = [Path(q).resolve() for q in questions]

        def job(d, corrected, everything=False):
            keep = {f: (d / f).read_bytes() for f in changed}
            placed = [d / self.tests / q.name for q in questions]
            try:
                for q, to in zip(questions, placed):
                    shutil.copy(q, to)
                if corrected:
                    for f in changed:
                        (d / f).write_bytes((Path(fixed) / f).read_bytes())
                rc, out = self.pytest(d, [self.tests] if everything else [t.relative_to(d).as_posix() for t in placed], "-rA")
                return rc, dict((n, s) for s, n in re.findall(r"^(PASSED|FAILED|ERROR) (\S+)", out, re.M)), out[-1500:]
            finally:
                for f, b in keep.items():
                    (d / f).write_bytes(b)
                for t in placed:
                    t.unlink(missing_ok=True)
        plan = [(False, False)] * repeats + [(True, False)] * repeats + [(True, True)]
        r = self.map(lambda a: self.with_fault(None, lambda d: job(d, *a)), plan)
        before, after, full = r[:repeats], r[repeats:-1], r[-1]
        names = sorted({n for _, s, _ in before + after for n in s})
        tests = {n: dict(fails_before=all(s.get(n) == "FAILED" for _, s, _ in before), passes_after=all(s.get(n) == "PASSED" for _, s, _ in after)) for n in names}
        broken = sorted(n for n, s in full[1].items() if s != "PASSED")
        fails = [n for n, t in tests.items() if t["fails_before"]]
        why = []
        if not fails:
            why.append("no check fails on the current code, so there is no evidence of an error")
        why += [f"{n} still does not pass after the correction" for n, t in tests.items() if not t["passes_after"]]
        if full[0]:
            why.append("other tests fail after the correction: " + (", ".join(broken[:5]) or full[2][-300:]))
        return dict(sound=not why, reasons=why, tests=tests, full_suite_passes=full[0] == 0)


def difference(a, b, rel=1e-6):
    """Return (rank, words) if two results differ, else None. Lower rank is more serious."""
    if isinstance(a, str) or isinstance(b, str):
        if a == b:
            return None
        if isinstance(b, str):
            return 1, f"the function stops with {b.removeprefix('error: ')} instead of returning a result"
        return 2, f"the function returns a result where it should stop with {a.removeprefix('error: ')}"
    if len(a) != len(b):
        return 1, "the result has a different shape"
    worst = 0.0
    for x, y in zip(a, b):
        if isinstance(x, str) or isinstance(y, str):
            if x != y:
                return 1, "the result has a different type"
            continue
        if len(x) != len(y):
            return 1, "the result has a different shape"
        for u, v in zip(x, y):
            if math.isnan(u) and math.isnan(v) or u == v:
                continue
            if math.isnan(v):
                return 0, "a valid result becomes missing"
            if math.isnan(u):
                return 0, "a missing result is reported as a number"
            if math.isinf(u) or math.isinf(v):
                return 0, "a result becomes infinite, or stops being infinite"
            if v < 0 <= min(x, default=0) and abs(u - v) > 1e-9:
                return 0, "results that are never negative become negative"
            if abs(u - v) > 1e-12:
                worst = max(worst, abs(u - v) / max(abs(u), abs(v)))
    return (1, f"results change by up to {worst:.0%}" if worst >= 0.01 else f"results change by up to {worst:.1g} of their value") if worst > rel else None


def brief(r, other=None):
    """A result in a few words. Long lists are cut to the part where they differ from the other result."""
    if isinstance(r, str):
        return r
    parts = []
    for k, x in enumerate(r[:4]):
        if isinstance(x, str):
            parts.append(x)
            continue
        y = other[k] if isinstance(other, list) and k < len(other) else x
        start = next((i for i, (u, v) in enumerate(zip(x, y)) if not isinstance(y, str) and difference([[u]], [[v]])), 0)
        start = max(0, min(start - 1, len(x) - 6))
        parts.append(("... " if start else "") + ", ".join("missing" if math.isnan(v) else f"{v:.6g}" for v in x[start:start + 6]) + (" ..." if len(x) > start + 6 else ""))
    t = "; ".join(parts)
    return t if len(t) <= 220 else t[:217] + "..."


def series(a, b, most=120):
    """The first pair of number lists that differ, thinned for a small plot."""
    if isinstance(a, str) or isinstance(b, str):
        return None
    for x, y in zip(a, b):
        if not isinstance(x, str) and not isinstance(y, str) and len(x) == len(y) >= 4 and difference([x], [y]):
            step = -(-len(x) // most)
            clean = lambda v: [None if not math.isfinite(u) else float(f"{u:.6g}") for u in v[::step]]
            return [clean(x), clean(y)]
    return None


__all__ = ["Project", "RULES", "difference"]
