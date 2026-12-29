"""Recompute effects of an existing scan with the current tool version and rebuild its report."""
import sys,json
from pathlib import Path
sys.path.insert(0,'E:/jocuccok/numfault/src')
from numfault import cli; from numfault.engine import Project
R=Path(__file__).resolve().parent; S=R.parent; pk=sys.argv[1]; out=R/pk; rep=json.loads((out/'report.json').read_text(encoding='utf8'))
root,py=((S/'pilot2/src/MetPy',S/'pilot2') if pk=='metpy' else (S/'pilot/pvlib',S/'pilot'))
if pk=='metpy': rep['faults']=[f for f in rep['faults'] if '/calc/' in f['file']]; rep['files']={k:v for k,v in rep['files'].items() if '/calc/' in k}
with Project(root,rep['package'],rep['tests'],py/'venv/Scripts/python.exe',5,rep['pytest_args'],log=lambda t:None) as p:
    p.effects([f for f in rep['faults'] if f['status']=='missed'])
cli.save(out,rep); from collections import Counter
print(pk,len(rep['faults']),Counter((f['status'],(f.get('effect') or {}).get('status')) for f in rep['faults']))
