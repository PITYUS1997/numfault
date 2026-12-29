import json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
R=os.path.dirname(os.path.abspath(__file__)); PY=os.path.join(R,'venv','Scripts','python.exe')
a=json.load(open('res.json')); s=[x for x in a if x['rc']==0]
bad=[x for x in a if x['rc'] and any(e in x['tail'] for e in('NameError','SyntaxError','ImportError','UnboundLocal'))]
print('killed only by broken code:',len(bad))
def g(i):
    d=os.path.join(R,'w%d'%i); out=[]
    for x in s[i::9]:
        p=os.path.join(d,'pvlib',x['mod']+'.py'); o=open(p,'rb').read(); o0=o; o=o.replace(b'\r\n',b'\n'); y,z=x['span']
        assert o[y:z].decode()==x['old']
        try:
            open(p,'wb').write(o[:y]+x['new'].encode()+o[z:])
            r=subprocess.run([PY,'-m','pytest','-q','-x','-p','no:cacheprovider','tests','--ignore=tests/iotools'],cwd=d,env=dict(os.environ,PYTHONPATH=d,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True)
            f=[l for l in r.stdout.splitlines() if l.startswith('FAILED')]
            out.append((x['mod'],x['line'],x['kind'],r.returncode,f[:1]))
        finally: open(p,'wb').write(o0)
    return out
with ThreadPoolExecutor(9) as e:
    for o in e.map(g,range(9)):
        for q in o: print(*q)
