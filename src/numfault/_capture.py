"""pytest plugin: record the inputs with which the package's own tests call chosen functions."""
import hashlib, json, os, pickle, sys, threading

_targets = {}
_calls, _seen = {}, set()
LIMIT, MAX_BYTES = 12, 300_000


def _hook(frame, event, arg):
    if event != "call":
        return
    c = frame.f_code
    key = _targets.get((c.co_name, c.co_firstlineno))
    if key is None or os.path.normcase(os.path.abspath(c.co_filename)) != key[1]:
        return
    got = _calls.setdefault(key[0], [])
    if len(got) >= LIMIT:
        return
    sys.setprofile(None)
    try:
        n = c.co_argcount + c.co_kwonlyargcount
        names, loc = c.co_varnames, frame.f_locals
        pos = [loc[v] for v in names[:c.co_argcount]]
        kw = {v: loc[v] for v in names[c.co_argcount:n]}
        if c.co_flags & 4:
            pos += list(loc[names[n]]); n += 1
        if c.co_flags & 8:
            kw.update(loc[names[n]])
        blob = pickle.dumps((pos, kw))
        h = hashlib.sha256(key[0].encode() + blob).digest()
        if len(blob) <= MAX_BYTES and h not in _seen:
            _seen.add(h); got.append(blob)
    except Exception:
        pass
    finally:
        sys.setprofile(_hook)


def pytest_configure(config):
    for t in json.loads(os.environ["NUMFAULT_TARGETS"]):
        _targets[(t["function"].split(".")[-1], t["first"])] = (t["key"], os.path.normcase(os.path.abspath(t["path"])))
    sys.setprofile(_hook); threading.setprofile(_hook)


def pytest_unconfigure(config):
    sys.setprofile(None); threading.setprofile(None)
    with open(os.environ["NUMFAULT_CALLS"], "wb") as f:
        pickle.dump(_calls, f)
