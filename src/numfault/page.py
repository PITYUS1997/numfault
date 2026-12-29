"""One self-contained HTML report. No scripts, no outside files."""
from html import escape as e

from .faults import RULES
from .guide import ranked

CSS = """
:root{--bg:#f7f8f8;--ink:#14191c;--soft:#58646b;--line:#dde1e3;--ok:#16785a;--new:#3b6fd4;--bad:#c0392b;--mid:#946200;--card:#fff;--code:#f1f3f4}
@media(prefers-color-scheme:dark){:root{--bg:#0d1012;--ink:#e8ecee;--soft:#94a0a7;--line:#252b2f;--ok:#4cc79b;--new:#7da5f5;--bad:#f58271;--mid:#e0b04c;--card:#13181b;--code:#0a0d0f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Segoe UI",system-ui,-apple-system,sans-serif}
main{max-width:1060px;margin:auto;padding:56px 28px 96px}p{max-width:66ch;margin:0 0 12px}.soft{color:var(--soft)}
header{border-bottom:1px solid var(--line);padding-bottom:36px}.brand{font-weight:650;margin-bottom:44px;display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap}.brand span{color:var(--soft);font-weight:400}
h1{font-size:clamp(30px,5vw,46px);line-height:1.1;letter-spacing:-.022em;font-weight:650;margin:0 0 18px;max-width:19ch;text-wrap:balance}h2{font-size:24px;letter-spacing:-.01em;margin:60px 0 8px}
.bar{display:flex;height:18px;border-radius:4px;overflow:hidden;gap:2px;margin:32px 0 14px}.bar i{display:block;background:var(--c)}
.key{display:flex;flex-wrap:wrap;gap:8px 30px}.key b,td,.num{font-variant-numeric:tabular-nums}.key span::before{content:"";display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:8px;background:var(--c)}
.map{display:grid;grid-template-columns:minmax(120px,220px) 1fr 80px;gap:12px 20px;align-items:start;margin-top:20px}.map code{overflow-wrap:anywhere;font-size:14px}.cells{display:flex;flex-wrap:wrap;gap:3px;padding-top:4px}.cells i,.cells a{width:13px;height:13px;border-radius:3px;background:var(--c);display:block}.cells a:hover,.cells a:focus-visible{outline:2px solid var(--ink);outline-offset:1px}.map .num{text-align:right;color:var(--soft);font-size:14px}
article{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:18px 0;overflow:hidden;break-inside:avoid;scroll-margin-top:16px}article:target{border-color:var(--ink)}
.top{padding:22px 24px 0}.top h3{font-size:19px;line-height:1.3;margin:0 0 4px;letter-spacing:-.005em}.where,pre,code{font-family:Consolas,"SF Mono",ui-monospace,monospace}.where{font-size:13px;color:var(--soft);overflow-wrap:anywhere}
.two{display:grid;grid-template-columns:1fr 1fr;gap:24px;padding:18px 24px 22px}.two>*{min-width:0}pre{background:var(--code);border:1px solid var(--line);padding:12px 14px;border-radius:6px;overflow:auto;font-size:13px;line-height:1.7;margin:0 0 14px}
dl{margin:0;display:grid;gap:12px}dt{color:var(--soft);font-size:14px}dd{margin:0;overflow-wrap:anywhere}.ok{color:var(--ok)}.bad{color:var(--bad)}.mid{color:var(--mid)}.new{color:var(--new)}
.vals{display:grid;grid-template-columns:1fr 1fr;gap:16px}.vals dd{font-size:15px;font-variant-numeric:tabular-nums}figure{margin:0 0 14px}svg{width:100%;height:auto;display:block}figcaption{font-size:13px;color:var(--soft);margin-top:6px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;margin-top:16px}th,td{text-align:left;padding:10px 16px 10px 0;border-bottom:1px solid var(--line);vertical-align:top}th{font-weight:600}td:first-child{font-family:Consolas,monospace;font-size:14px;overflow-wrap:anywhere}
@media(max-width:760px){.two{grid-template-columns:1fr;gap:4px}.map{grid-template-columns:1fr 60px}.map .cells{grid-column:1/-1;grid-row:auto;order:3}}
"""


def plot(series):
    """Correct and faulty results of the same input, as two lines. Gaps are missing values."""
    a, b = series
    known = [v for v in a + b if v is not None]
    if len(known) < 2:
        return ""
    lo, hi = min(known + [0]), max(known + [0])
    if hi == lo:
        return ""
    w, h, n = 480, 170, len(a)
    X, Y = (lambda i: 6 + i * (w - 12) / (n - 1)), (lambda v: 8 + (hi - v) * (h - 16) / (hi - lo))

    def line(v, style):
        runs, run = [], []
        for i, u in enumerate(v + [None]):
            if u is None:
                runs.append(run); run = []
            else:
                run.append(f"{X(i):.1f},{Y(u):.1f}")
        return "".join(f"<polyline points='{' '.join(r)}' fill=none {style} />" if len(r) > 1 else f"<circle cx={r[0].split(',')[0]} cy={r[0].split(',')[1]} r=3 {style} />" for r in runs if r)
    label = "Results of one input. Correct: " + ("missing values shown as gaps" if None in a else "complete") + ". Planted error: " + ("has gaps" if None in b else "complete") + "."
    return (f"<figure><svg viewBox='0 0 {w} {h}' role=img aria-label='{e(label, True)}'><line x1=6 x2={w - 6} y1={Y(0):.1f} y2={Y(0):.1f} stroke='var(--line)'/>"
            + line(a, "stroke='var(--ok)' stroke-width=2.5") + line(b, "stroke='var(--bad)' stroke-width=2 stroke-dasharray='5 4'")
            + "</svg><figcaption><span class=ok>Solid: correct code.</span> <span class=bad>Dashed: with the planted error.</span> The thin line is zero; gaps are missing values.</figcaption></figure>")


def upper(t):
    return t[:1].upper() + t[1:]


def card(f, result):
    wrong, how = RULES[f["kind"]]
    x, hits = f["effect"], (result or {}).get("caught", {}).get(f["id"])
    changes = x["status"] == "changes the result"
    y = x.get("example", {})
    title = upper(y["symptom"]) if changes else wrong.rstrip(".")
    out = [f"<article id={f['id']}><div class=top><h3>{e(title)}</h3><div class=where>{e(f['file'])}:{f['line']} · {e(f['function'] or 'module level')} · {f['id']}</div></div><div class=two><div>",
           f"<pre><span class=ok>correct  {e(f['old'])}</span>\n<span class=bad>planted  {e(f['new'])}</span></pre><dl>",
           f"<div><dt>What goes wrong in the code</dt><dd>{e(wrong)}</dd></div>",
           f"<div><dt>How to catch it</dt><dd>{e(how)}</dd></div>"]
    if result:
        out.append("<div><dt>After repair</dt>" + (f"<dd class=new>Caught by {e(', '.join(h.split('::')[-1] for h in hits[:3]))}" + (f" and {len(hits) - 3} more" if len(hits) > 3 else "") + "</dd></div>" if hits else "<dd class=bad>Still missed</dd></div>"))
    out.append("</dl></div><div>")
    if changes:
        out.append((plot(y["series"]) if y.get("series") else "") + f"<dl><div><dt>Input that shows it</dt><dd>{e(upper(y['input']))}</dd></div>"
                   f"<div class=vals><div><dt>Correct code</dt><dd class=ok>{e(y['correct'])}</dd></div><div><dt>Planted error</dt><dd class=bad>{e(y['faulty'])}</dd></div></div></dl>")
    else:
        words = {"no change found": f"No change found in {x.get('tried', 0)} tries. This does not prove it is harmless.",
                 "not reached": "No test runs this function with inputs that could be recorded."}
        out.append(f"<dl><div><dt>Effect</dt><dd class=mid>{e(words.get(x['status'], 'Could not be compared.'))}</dd></div></dl>")
    return "".join(out) + "</div></div></article>"


def render(report, result=None):
    faults, missed = report["faults"], ranked(report)
    new = {i for i, hits in (result or {}).get("caught", {}).items() if hits}

    def state(f):
        return "caught" if f["status"] == "caught" else "broken" if f["status"] == "broken" else "new" if f["id"] in new else "missed"
    color = dict(caught="var(--ok)", new="var(--new)", missed="var(--bad)", broken="var(--soft)")
    words = dict(caught="caught by the existing tests", new="caught only by the new tests", missed="still missed" if result else "missed", broken="could not run")
    count = {s: sum(state(f) == s for f in faults) for s in color}
    shown = [s for s in color if count[s] or s in ("caught", "missed")]
    changing = [f for f in missed if f["effect"]["status"] == "changes the result"]
    files = {}
    for f in faults:
        files.setdefault(f["file"], []).append(f)
    n = len(missed)
    out = ["<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>NumFault report: {e(report['project'])}</title><style>{CSS}</style></head><body><main><header><div class=brand>NumFault <span>Report on {e(report['project'])}</span></div>",
           f"<h1>{n} of {len(faults)} planted errors went unnoticed</h1>" if n else f"<h1>All {len(faults)} planted errors were noticed</h1>",
           f"<p>One small scientific error at a time was planted in a copy of {e(report['project'])}, and the project’s own tests were run. "
           f"For {len(changing)} of the unnoticed errors, NumFault found an input where the result changes.</p>",
           "<div class=bar>" + "".join(f"<i style='flex:{count[s]};--c:{color[s]}'></i>" for s in shown if count[s]) + "</div>",
           "<div class=key>" + "".join(f"<span style='--c:{color[s]}'><b>{count[s]}</b> {words[s]}</span>" for s in shown) + "</div></header>",
           "<h2>Where the blind spots are</h2><p class=soft>Each square is one planted error. Select a missed one to see it.</p><div class=map>"]
    for file, fs in sorted(files.items(), key=lambda k: -sum(f["status"] == "missed" for f in k[1])):
        cells = "".join(f"<a href='#{f['id']}' title='{e(f['kind'], True)}, line {f['line']}' style='--c:{color[state(f)]}'></a>" if f["status"] == "missed" else f"<i style='--c:{color[state(f)]}'></i>" for f in fs)
        out.append(f"<code>{e(file.removeprefix(report['package'] + '/'))}</code><div class=cells>{cells}</div><div class=num>{sum(f['status'] == 'missed' for f in fs)} of {len(fs)}</div>")
    out.append("</div>")
    if changing:
        out.append("<h2>Unnoticed errors that change a result</h2>" + "".join(card(f, result) for f in changing))
    rest = [f for f in missed if f not in changing]
    if rest:
        out.append("<h2>Unnoticed errors with no shown effect</h2>" + "".join(card(f, result) for f in rest))
    if result:
        cls = {"accepted": "ok", "fails on the current code": "bad"}
        out.append(f"<h2>New tests</h2><p class=soft>Each ran {result['repeats']} times on the unchanged code, then once on every missed error.</p><div class=scroll><table><tr><th>Test<th>Verdict<th>Catches</tr>")
        for t, v in sorted(result["tests"].items(), key=lambda k: (k[1]["state"] != "fails on the current code", -len(k[1]["catches"]), k[0])):
            note = " A person must decide: the code may be wrong, the check may be wrong, or it was done on purpose." if v["state"].startswith("fails") else ""
            out.append(f"<tr><td>{e(t.split('::')[-1])}<td class={cls.get(v['state'], 'mid')}>{e(upper(v['state']))}.{note}<td>{len(v['catches']) or '–'}</tr>")
        out.append("</table></div>")
    out.append("<h2>What this report does not show</h2><p>These errors were planted. They are not errors found in the project. NumFault plants only the kinds of error in its rules, so a clean result does not prove that the code is right.</p>"
               "<p>No AI is used to plant errors or to decide what was caught.</p></main></body></html>")
    return "".join(out)
