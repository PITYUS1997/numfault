"""Replay recorded inputs, and small variations of them, and write the results as JSON.

Run once on the correct copy and once on the faulty copy; the two outputs are compared outside.
"""
import copy, gc, importlib, inspect, json, os, pickle, sys, types, warnings

import numpy as np

MAX_VARIANTS = 400


def parts(x):
    """Return (float array, rebuild function) for a number-like value, or None."""
    if isinstance(x, (bool, np.bool_, str, bytes)) or x is None:
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        return np.array(float(x)), lambda a: float(a)
    if hasattr(x, "magnitude") and hasattr(x, "units"):
        inner = parts(x.magnitude)
        return inner and (inner[0], lambda a: x.__class__(inner[1](a), x.units))
    if isinstance(x, np.ma.MaskedArray):
        return None
    if isinstance(x, np.ndarray) and x.dtype.kind in "fi":
        return x.astype(float), lambda a: a
    if type(x).__module__.startswith("pandas") and type(x).__name__ == "Series" and x.dtype.kind in "fi":
        return x.to_numpy(float), lambda a: type(x)(a, index=x.index, name=x.name)
    if type(x).__name__ == "DataArray" and x.dtype.kind in "fi" and not hasattr(x.data, "units"):
        return np.asarray(x.values, float), lambda a: x.copy(data=a)
    return None


def variants(pos, kw, names=()):
    """Yield (label, group, positional, keyword) for the recorded input and small changes to it.

    An input of zero can hide an error in the term it multiplies, so zeros are also tried as 100.
    """
    yield "the input used by an existing test", "recorded", pos, kw
    yield from changes(pos, kw, names)

    def fill(v):
        p = parts(v)
        return p[1](np.where(p[0] == 0, 100.0, p[0])) if p and p[0].size and (p[0] == 0).all() else v
    q, w = [fill(v) for v in pos], {k: fill(v) for k, v in kw.items()}
    if any(a is not b for a, b in zip(q, pos)) or any(w[k] is not kw[k] for k in kw):
        yield "the input of an existing test, with 100 in place of zero", "changed", q, w
        for label, group, x, y in changes(q, w, names):
            yield label + ", and 100 in place of zero", group, x, y


def changes(pos, kw, names=()):
    slots = [(f"'{names[i]}'" if i < len(names) else f"input {i + 1}", i, None) for i in range(len(pos))] + [(f"'{k}'", None, k) for k in kw]
    for name, i, k in slots:
        value = pos[i] if k is None else kw[k]
        p = parts(value)
        if p is None or p[0].size == 0:
            continue
        a, build = p

        def swap(new):
            q, w = list(pos), dict(kw)
            if k is None: q[i] = build(new)
            else: w[k] = build(new)
            return q, w
        if a.size > 1:
            for where, idx in (("first", 0), ("middle", a.size // 2), ("last", a.size - 1)):
                b = a.copy(); b.flat[idx] = np.nan
                yield f"{name} with its {where} value missing (NaN)", "gap", *swap(b)
        else:
            yield f"{name} missing (NaN)", "gap", *swap(np.full(a.shape, np.nan))
        yield f"{name} set to zero", "zero", *swap(np.zeros(a.shape))
        for factor in (0.5, 2.0, -1.0):
            yield f"{name} multiplied by {factor:g}", "changed" if factor > 0 else "negative", *swap(a * factor)


def leaves(r, depth=0):
    if r is None or isinstance(r, (str, bytes)):
        return [str(r)[:80]]
    if depth < 4 and isinstance(r, dict):
        return [x for k in r for x in leaves(r[k], depth + 1)]
    if type(r).__name__ == "DataFrame":
        r = r.to_numpy()
    if depth < 4 and isinstance(r, (tuple, list)) and not all(isinstance(v, (int, float)) for v in r):
        return [x for v in r for x in leaves(v, depth + 1)]
    r = getattr(r, "magnitude", r)
    if isinstance(r, np.ma.MaskedArray):
        r = r.filled(np.nan) if r.dtype.kind == "f" else r.data
    try:
        a = np.asarray(r)
        if a.dtype.kind not in "fiub":
            return [type(r).__name__]
        return [[float(v) for v in a.astype(float).ravel()[:3000]]]
    except Exception:
        return [type(r).__name__]


def short(x):
    x = getattr(x, "magnitude", x) if not hasattr(x, "units") else x
    with np.printoptions(precision=6, threshold=12, edgeitems=4):
        t = " ".join(str(x).split())
    return t if len(t) <= 160 else t[:157] + "..."


def find(path, name, first):
    path = os.path.normcase(os.path.abspath(path))
    for f in gc.get_objects():
        if isinstance(f, types.FunctionType) and f.__code__.co_name == name and f.__code__.co_firstlineno == first \
                and os.path.normcase(os.path.abspath(f.__code__.co_filename)) == path:
            return f
    raise LookupError(name)


def main():
    spec = json.load(open(sys.argv[1], encoding="utf8"))
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    module = importlib.import_module(spec["module"])
    if os.path.normcase(os.path.abspath(module.__file__)) != os.path.normcase(os.path.abspath(spec["path"])):
        raise SystemExit(f"wrong copy imported: {module.__file__}")
    f = find(spec["path"], spec["function"].split(".")[-1], spec["first"])
    names = list(inspect.signature(f).parameters)
    out = []
    for n, blob in enumerate(pickle.load(open(spec["calls"], "rb")).get(spec["key"], [])):
        for label, group, pos, kw in variants(*pickle.loads(blob), names):
            if len(out) >= MAX_VARIANTS:
                break
            shown = [(f"{names[i]}=" if i < len(names) else "") + short(v) for i, v in enumerate(pos)] + [f"{k}={short(v)}" for k, v in kw.items() if v is not None]
            try:
                p, w = copy.deepcopy((pos, kw))
                np.random.seed(0)
                r = leaves(f(*p, **w))
            except Exception as e:
                r = "error: " + type(e).__name__
            out.append(dict(call=n, label=label, group=group, shown=shown, result=r))
    json.dump(out, open(sys.argv[2], "w", encoding="utf8"))


if __name__ == "__main__":
    main()
