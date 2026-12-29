"""Run assay-style tests under pytest: a test argument is supplied by the function of that name in the module."""
import inspect, itertools
def pytest_generate_tests(metafunc):
    m=metafunc.module; names=[n for n in inspect.signature(metafunc.function).parameters]
    if not names: return
    def values(n):
        f=getattr(m,n)
        r=f()
        return list(r) if inspect.isgenerator(r) or isinstance(r,(list,tuple)) else [r]
    combos=list(itertools.product(*[values(n) for n in names]))
    metafunc.parametrize(names,combos,ids=[str(i) for i in range(len(combos))])
