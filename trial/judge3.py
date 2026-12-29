import sys,os,json
from pathlib import Path
sys.path.insert(0,'E:/jocuccok/numfault/src')
from numfault import cli; from numfault.engine import Project
R=Path(__file__).resolve().parent; n=sys.argv[1]; d=Path(os.environ['TEMP'])/'nf3'/n; q=R/'q'/f'test_q_{n}.py'
with Project(R.parent/'pilot2/src/MetPy','src/metpy','tests/calc',R.parent/'pilot2/venv/Scripts/python.exe',3) as p:
    r=cli.judge(p,R/'fix'/n,d,json.loads((R/f'before_{n}.json').read_text()),[q])
    print(n,json.dumps(r['decision'],ensure_ascii=False)[:1500]); print(r['check'] and {k:v for k,v in r['check'].items()})
