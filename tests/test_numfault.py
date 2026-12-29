import json, shutil, sys
from pathlib import Path

import pytest

from numfault import cli
from numfault.engine import Project, difference
from numfault.faults import RULES, find_faults, plant

DEMO = Path(__file__).parents[1] / "examples" / "demo"
GOOD = '''
import numpy as np
from sunny.light import daily_peak, efficiency, horizontal

def test_formula():
    # cos(60 degrees) = 0.5
    assert abs(horizontal(800.0, 100.0, 60.0) - 500.0) < 1e-9

def test_sun_below_horizon():
    assert horizontal(800.0, 100.0, 120.0) == 100.0

def test_gap():
    assert daily_peak(np.array([1.0, np.nan, 3.0])) == 3.0

def test_no_light_is_missing():
    assert np.isnan(efficiency(np.array([5.0, 5.0]), np.array([0.0, 100.0]))[0])

def test_useless():
    assert True

def test_wrong():
    assert horizontal(800.0, 100.0, 0.0) == 1.0
'''


@pytest.fixture(scope="module")
def scanned(tmp_path_factory):
    root = tmp_path_factory.mktemp("p") / "demo"
    shutil.copytree(DEMO, root, ignore=shutil.ignore_patterns(".numfault", "__pycache__"))
    before = cli.fingerprint(root)
    cli.main(["scan", str(root), "--package", "src/sunny"])
    assert cli.fingerprint(root) == before
    return root, json.loads((root / ".numfault/report.json").read_text())


def by(report, kind):
    return [f for f in report["faults"] if f["kind"] == kind]


def test_scan_finds_missed_faults_and_effects(scanned):
    _, r = scanned
    for kind in ("unit-conversion-dropped", "limit-removed", "gap-handling-dropped", "missing-becomes-zero"):
        f, = by(r, kind)
        assert f["status"] == "missed" and f["effect"]["status"] == "changes the result", f
    gap, = by(r, "gap-handling-dropped")
    assert gap["effect"]["example"]["group"] == "gap"


def test_guide_never_shows_the_correct_value(scanned):
    root, r = scanned
    f, = by(r, "gap-handling-dropped")
    g = (root / ".numfault/GUIDE.md").read_text(encoding="utf8")
    assert f["id"] in g and "correct code" not in g.lower()


def test_verify_sorts_good_useless_and_wrong_tests(scanned, tmp_path):
    root, r = scanned
    t = tmp_path / "test_new.py"; t.write_text(GOOD)
    cli.main(["verify", str(root), str(t)])
    v = json.loads((root / ".numfault/verify.json").read_text())
    state = {k.split("::")[-1]: x["state"] for k, x in v["tests"].items()}
    assert state["test_useless"] == "passes, but catches no missed fault"
    assert state["test_wrong"] == "fails on the current code"
    assert state["test_gap"] == state["test_formula"] == state["test_no_light_is_missing"] == "accepted"
    for kind in ("unit-conversion-dropped", "limit-removed", "gap-handling-dropped", "missing-becomes-zero"):
        assert v["caught"][by(r, kind)[0]["id"]]


def test_repair_loop_gives_feedback_and_keeps_project_clean(scanned, tmp_path):
    root, _ = scanned
    before = cli.fingerprint(root)
    agent = tmp_path / "agent.py"
    agent.write_text("import sys,pathlib\nt=sys.stdin.read()\np=pathlib.Path('tests/test_numfault.py')\n"
                     f"p.write_text({GOOD!r} if 'Still not caught' in t else 'def test_a():\\n    assert True\\n')\n")
    cli.main(["repair", str(root), "--agent", f'"{sys.executable}" "{agent}"'])
    v = json.loads((root / ".numfault/verify.json").read_text())
    assert any(v["caught"].values()) and cli.fingerprint(root) == before


def test_repair_stops_if_agent_touches_the_code(scanned, tmp_path):
    agent = tmp_path / "bad.py"
    agent.write_text("import pathlib\npathlib.Path('src/sunny/light.py').write_text('')\n")
    with pytest.raises(SystemExit, match="may not touch"):
        cli.main(["repair", str(scanned[0]), "--agent", f'"{sys.executable}" "{agent}"'])


def test_failing_project_is_refused(tmp_path):
    root = tmp_path / "demo"; shutil.copytree(DEMO, root, ignore=shutil.ignore_patterns(".numfault"))
    (root / "tests/test_light.py").write_text("def test_a():\n    assert False\n")
    with pytest.raises(SystemExit, match="must pass"), Project(root, "src/sunny", workers=1) as p:
        p.scan()


def test_plant_refuses_changed_code():
    src, (f, *_) = find_faults(b"import numpy as np\nx = np.radians(3)\n")
    f["file"] = "a.py"
    with pytest.raises(ValueError):
        plant(b"import numpy as np\ny = 1 + np.radians(3)\n", f)
    assert b"x = (3)" in plant(src, f)


def test_every_kind_has_advice_and_difference_ranks():
    assert all(len(v) == 2 for v in RULES.values())
    nan = float("nan")
    assert difference([[1.0, nan]], [[1.0, nan]]) is None
    assert "missing" in difference([[1.0]], [[nan]])[1]
    assert "negative" in difference([[1.0]], [[-1.0]])[1]
    assert "stops" in difference([[1.0]], "error: ValueError")[1]


QUESTION = """
from sunny.light import horizontal

def test_ground_never_gets_negative_light():
    assert horizontal(800.0, 0.0, 120.0) == 0.0
"""


@pytest.fixture
def faulty(tmp_path):
    """The demo with a real error in it, and a check that shows it."""
    root = tmp_path / "demo"; shutil.copytree(DEMO, root, ignore=shutil.ignore_patterns(".numfault", "__pycache__"))
    code = root / "src/sunny/light.py"
    code.write_text(code.read_text().replace("np.maximum(direct * np.cos(np.radians(zenith)), 0)", "direct * np.cos(np.radians(zenith))"))
    q = tmp_path / "test_question.py"; q.write_text(QUESTION)

    def run(change, verdict="error"):
        agent = tmp_path / "agent.py"
        agent.write_text("import json,pathlib\np=pathlib.Path('src/sunny/light.py')\nt=p.read_text()\n"
                         f"p.write_text(t.replace({change[0]!r},{change[1]!r}))\n"
                         f"pathlib.Path('DECISION.json').write_text(json.dumps(dict(verdict={verdict!r},evidence='docstring: never negative')))\n")
        before = cli.fingerprint(root)
        cli.main(["fix", str(root), str(q), "--package", "src/sunny", "--agent", f'"{sys.executable}" "{agent}"'])
        assert cli.fingerprint(root) == before
        return json.loads((root / ".numfault/fix.json").read_text())
    return run


def test_fix_accepts_a_sound_correction(faulty):
    r = faulty(("direct * np.cos(np.radians(zenith))", "np.maximum(direct * np.cos(np.radians(zenith)), 0)"))
    assert r["check"]["sound"], r


def test_fix_refuses_a_correction_that_breaks_other_tests(faulty):
    r = faulty(("direct * np.cos(np.radians(zenith)) + diffuse", "0.0 * diffuse"))
    assert not r["check"]["sound"] and "other tests fail" in r["check"]["reasons"][0]


def test_fix_leaves_intended_behaviour_alone(faulty):
    r = faulty(("no such text", ""), "intended")
    assert r["changed"] == [] and r["check"] is None


def test_fix_refuses_a_change_without_an_error(faulty):
    with pytest.raises(SystemExit, match="do not match"):
        faulty(("+ diffuse", "+ diffuse + 0"), "intended")


def test_helpers_do_not_hide_standard_modules():
    """A project that imports html, or any module we also have a file for, must get its own."""
    with Project(DEMO, "src/sunny", workers=1) as p:
        names = {f.name for f in (p.tmp / "helpers").iterdir()}
        assert names == {"numfault_capture.py", "numfault_replay.py"}
    ours = {f.stem for f in (DEMO.parents[1] / "src/numfault").glob("*.py")}
    assert not ours & set(sys.stdlib_module_names)


def test_report_shows_where_long_results_differ():
    from numfault.engine import brief
    from numfault.page import plot
    a, b = [[0.0] * 20], [[0.0] * 14 + [-7.5] + [0.0] * 5]
    assert "-7.5" in brief(b, a) and "-7.5" not in brief(a, b) and brief(a, b).startswith("...")
    assert "missing" in brief([[float("nan"), 1.0]], [[0.0, 1.0]])
    assert plot([a[0], b[0]]).count(" />") == 2          # an unquoted value would swallow the slash and hide the second line
