"""Turn a scan into a repair guide: for each missed fault, what breaks and how to write the check."""
from .faults import RULES

ORDER = {"changes the result": 0, "not reached": 1, "could not compare": 2, "no change found": 3}

INTRO = """# NumFault repair guide

Each entry is a small error planted in a **copy** of the code. The tests still passed, so they would not notice it.
The code itself may be right. The task is to add checks, not to change the code.

Rules for every new check:

1. It passes on the code as it is, and fails when the planted error is there.
2. Its expected value comes from outside the code: a published formula worked out in the test, a published table, a physical limit, a symmetry, or the documentation. Name the source in a comment. Never paste in the code's own output.
3. Call the public functions the way a researcher would, with realistic inputs.
4. If a well-founded check fails on the code **as it is**, do not loosen it. Put it in a separate file, `test_numfault_questions.py`. It may show a real error, or something the authors chose on purpose. A person decides.

"""


def ranked(report, only_changing=False):
    f = [f for f in report["faults"] if f["status"] == "missed"]
    if only_changing:
        f = [x for x in f if x["effect"]["status"] in ("changes the result", "not reached")]
    return sorted(f, key=lambda x: (ORDER.get(x["effect"]["status"], 2), x["file"], x["line"]))


def entry(f):
    wrong, how = RULES[f["kind"]]
    e = f["effect"]
    out = [f"## {f['id']}  {f['file']}, line {f['line']}" + (f", in `{f['function']}`" if f["function"] else ""), "",
           f"**What goes wrong:** {wrong}", "", "```", f"correct: {f['old']}", f"planted: {f['new']}", "```", ""]
    if e["status"] == "changes the result":
        x = e["example"]
        # The correct value is left out on purpose: it would tempt the writer to copy the code's own output.
        out += [f"**Effect:** {x['symptom']}.", "", f"**An input that shows it:** {x['input']}.", "", "```", *x["arguments"], "```", ""]
    elif e["status"] == "not reached":
        out += ["**Effect:** unknown, because no test runs this function with inputs that could be recorded. A first test of the function is needed.", ""]
    return "\n".join(out + [f"**How to catch it:** {how}", ""])


def markdown(report):
    faults = ranked(report, only_changing=True)
    skipped = len(ranked(report)) - len(faults)
    text = INTRO + "\n".join(map(entry, faults))
    if skipped:
        text += f"\n{skipped} more missed fault(s) are left out, because no change in the results was found. That does not prove they are harmless.\n"
    return text


def feedback(result, report):
    """What an agent or a person still has to do after a verification."""
    left = [f for f in ranked(report, only_changing=True) if not result["caught"].get(f["id"])]
    out = []
    for n, t in result["tests"].items():
        if t["state"] != "accepted":
            out.append(f"- `{n}`: {t['state']}.")
    text = "# Result of the check\n\n" + ("\n".join(out) + "\n\n" if out else "")
    return text + ("Still not caught:\n\n" + "\n".join(map(entry, left)) if left else "Every fault in the guide is now caught.\n")
