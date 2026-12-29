import sys,os,json
from pathlib import Path
sys.path.insert(0,'E:/jocuccok/numfault/src')
from numfault import cli; from numfault.engine import Project
R=Path(__file__).resolve().parent; n=sys.argv[1]; d=Path(os.environ['TEMP'])/'nf3'/n; q=R/'qp'/f'test_q_{n}.py'
ARGS=json.loads((R/'pvlib/report.json').read_text(encoding='utf8'))['pytest_args']
with Project(R.parent/'pilot/pvlib','pvlib','tests',R.parent/'pilot/venv/Scripts/python.exe',3,ARGS) as p:
    r=cli.judge(p,R/'fix'/n,d,json.loads((R/f'before_{n}.json').read_text()),[q])
    print(n,json.dumps(r['decision'],ensure_ascii=False)[:1500]); print(r['check'] and {k:v for k,v in r['check'].items()})
