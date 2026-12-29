"""Score every AI run on all result-changing missed faults, shown and hidden apart. No AI."""
import json,os,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,'E:/jocuccok/numfault/src')
from numfault.engine import Project
R=Path(__file__).resolve().parent; S=R.parent; T=Path(os.environ['TEMP']); split=json.loads((R/'split.json').read_text())
CFG={'metpy':(S/'pilot2/src/MetPy','src/metpy','tests/calc',S/'pilot2'),'pvlib':(S/'pilot/pvlib','pvlib','tests',S/'pilot')}
jobs=[(d.name,d/CFG[d.name.split('-')[0]][2]/'test_numfault.py') for d in sorted((T/'nf2').iterdir())]+[(f'metpy-{m}-K{i}',T/f'nf/{m}-A{i}/tests/calc/test_extra.py') for m in('thermo','tools') for i in '12']
def one(j):
    run,file=j; pk,m,arm=run.split('-'); root,pack,tests,env=CFG[pk]; sp=split[f'{pk}-{m}']; rep=json.loads((R/pk/'report.json').read_text(encoding='utf8'))
    rep['faults']=[f for f in rep['faults'] if f['id'] in sp['shown']+sp['hidden']]
    with Project(root,pack,tests,env/'venv/Scripts/python.exe',2,rep['pytest_args'],log=lambda t:None) as p: v=p.verify(rep,[file])
    st=[t['state'] for t in v['tests'].values()]
    return dict(run=run,module=f'{pk}-{m}',arm=arm,cases=len(st),fail=sum(s.startswith(('fails','unstable')) for s in st),shown=[i for i in sp['shown'] if v['caught'][i]],hidden=[i for i in sp['hidden'] if v['caught'][i]],n_shown=len(sp['shown']),n_hidden=len(sp['hidden']),verify=v)
if __name__=='__main__':
    with ThreadPoolExecutor(10) as e: res=list(e.map(one,jobs))
    (R/'score2_final.json').write_text(json.dumps(res,indent=1))
    for r in res: print(r['run'].ljust(24),'cases',r['cases'],'bad',r['fail'],'shown %d/%d hidden %d/%d'%(len(r['shown']),r['n_shown'],len(r['hidden']),r['n_hidden']))
    for pk in('pvlib','metpy'):
        for arm in('K','N'):
            x=[r for r in res if r['module'].startswith(pk) and r['arm'][0]==arm]; print(pk,arm,'shown',sum(len(r['shown']) for r in x),'/',sum(r['n_shown'] for r in x),'hidden',sum(len(r['hidden']) for r in x),'/',sum(r['n_hidden'] for r in x))
