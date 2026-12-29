"""Fixed rules that plant one scientific fault at a time. No AI is used here."""
import ast

# kind -> (what goes wrong, how to write a check that catches it)
RULES = {
    "unit-conversion-dropped": (
        "An angle conversion between degrees and radians is skipped.",
        "Call the function with an ordinary angle (not 0) and compare with a value worked out by hand from the published formula."),
    "degrees-as-radians": (
        "An angle in degrees is read as radians.",
        "Use an ordinary angle such as 35 degrees, and make sure the term it multiplies is not zero. Compare with a hand calculation, or check a physical limit such as 'not negative'."),
    "sign-flipped": (
        "The sign of an angle term is reversed.",
        "Use an input where the term is clearly not zero. Check the direction of the change, or a mirrored input that must give a mirrored result."),
    "limit-removed": (
        "A lower or upper limit is no longer applied.",
        "Test an input that goes past the limit. The result must stop at the limit. Also test one input just inside it."),
    "special-case-removed": (
        "The rule for a special case is no longer applied.",
        "Test one input on each side of the condition, and one exactly on it. The expected values must come from the documented rule."),
    "gap-handling-dropped": (
        "Missing values are no longer skipped.",
        "Put NaN into one position. The result must equal the result for the same data with that position removed."),
    "missing-becomes-zero": (
        "A missing result is reported as zero.",
        "Use an input for which the documentation promises a missing value, and check with isnan that it is missing, not zero."),
    "kelvin-offset-dropped": (
        "The offset between Celsius and kelvin is left out.",
        "Compare with a published value at an ordinary temperature such as 20 degrees Celsius."),
}


def _name(f):
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


def find_faults(source: bytes):
    """Return every fault the rules can plant in this source, as byte spans and new text."""
    source = source.replace(b"\r\n", b"\n")
    tree = ast.parse(source)
    offsets = [0]
    for line in source.split(b"\n"):
        offsets.append(offsets[-1] + len(line) + 1)

    def span(n):
        return offsets[n.lineno - 1] + n.col_offset, offsets[n.end_lineno - 1] + n.end_col_offset

    def text(n):
        a, b = span(n)
        return source[a:b].decode()

    out = []

    def add(kind, node, new, owner):
        a, b = span(node)
        faulty = source[:a] + new.encode() + source[b:]
        try:
            ast.parse(faulty)
        except SyntaxError:
            return
        out.append(dict(kind=kind, line=node.lineno, span=[a, b], old=text(node), new=new, **owner))

    def visit(node, owner, prefix):
        for child in ast.iter_child_nodes(node):
            own, pre = owner, prefix
            if isinstance(child, ast.ClassDef) and not owner["function"]:
                pre = prefix + child.name + "."
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and not owner["function"]:
                first = min([child.lineno] + [d.lineno for d in child.decorator_list])
                own = dict(function=prefix + child.name, first=first)
            check(child, own)
            visit(child, own, pre)

    def check(n, own):
        if isinstance(n, ast.Call):
            f, a = _name(n.func), n.args
            np_call = isinstance(n.func, ast.Attribute) and _name(n.func.value) in ("np", "numpy")
            if f in ("radians", "deg2rad", "degrees", "rad2deg") and len(a) == 1:
                add("unit-conversion-dropped", n, f"({text(a[0])})", own)
            if f in ("cosd", "sind", "tand") and len(a) == 1:
                add("degrees-as-radians", n, f"np.{f[:-1]}({text(a[0])})", own)
            if f in ("sin", "sind", "tan", "tand") and len(a) == 1:
                add("sign-flipped", n, f"(-{text(n)})", own)
            if f in ("maximum", "minimum", "clip") and len(a) >= 2 and np_call:
                add("limit-removed", n, f"({text(a[0])})", own)
            if f == "where" and len(a) == 3:
                add("special-case-removed", n, f"({text(a[1])})", own)
            if f in ("nansum", "nanmean", "nanmax", "nanmin"):
                add("gap-handling-dropped", n.func, text(n.func).replace("nan", ""), own)
        if isinstance(n, ast.Constant) and type(n.value) is float and n.value == 273.15:
            add("kelvin-offset-dropped", n, "0.0", own)
        if isinstance(n, ast.Attribute) and n.attr == "nan" and _name(n.value) in ("np", "numpy"):
            add("missing-becomes-zero", n, "0.0", own)

    visit(tree, dict(function="", first=0), "")
    return source, out


def plant(source: bytes, fault):
    """Return the source with this one fault in it. Refuses if the code has changed since."""
    source = source.replace(b"\r\n", b"\n")
    a, b = fault["span"]
    if source[a:b].decode() != fault["old"]:
        raise ValueError(f"{fault['file']}:{fault['line']} has changed since the scan; run the scan again")
    return source[:a] + fault["new"].encode() + source[b:]
