"""Clean run first; then each missed fault. A catch = a test that passes on correct code fails on the faulty copy."""
import os,json,re,ast,shutil,subprocess,collections
from concurrent.futures import ThreadPoolExecutor
import prog
from seed2 import R,SRC,PY,ENV,path
N=os.path.join(os.environ['TEMP'],'nf'); T='tests/calc/test_extra.py'
miss=[x for x in json.load(open(os.path.join(R,'res_metpy.json'))) if x['rc']==0 and x['rc_full']==0]
runs=sorted(os.listdir(N))
def go(d,extra=[]):
    r=subprocess.run([PY,'-c',"import sys,metpy,os,pytest;assert os.path.abspath(metpy.__file__).startswith(%r);sys.exit(pytest.main(%r))"%(d,['-q','-rfE','--tb=no','--timeout=60','-p','no:cacheprovider',T]+extra)],cwd=d,env=dict(ENV,PYTHONPATH=os.path.join(d,'src')),capture_output=True,text=True,encoding='utf8',errors='replace',timeout=400)
    return r.returncode,set(re.findall(r'^(?:FAILED|ERROR) (\S+)',r.stdout,re.M)),r.stdout[-300:]
def copy(tag,run):
    d=os.path.join(R,'s_'+tag); shutil.rmtree(d,ignore_errors=True); os.makedirs(d)
    for a in('src','tests','staticdata'): shutil.copytree(os.path.join(SRC,a),os.path.join(d,a))
    for a in('pyproject.toml','setup.cfg','conftest.py'):
        if os.path.exists(os.path.join(SRC,a)): shutil.copy(os.path.join(SRC,a),d)
    shutil.copy(os.path.join(N,run,T),os.path.join(d,T)); return d
def one(run):
    m,c=run.split('-'); src=open(os.path.join(N,run,T),encoding='utf8').read()
    n=sum(isinstance(f,ast.FunctionDef) and f.name.startswith('test') for f in ast.walk(ast.parse(src)))
    d=copy(run,run); rc,bad,tail=go(d); out=dict(run=run,tests=n,clean_rc=rc,clean_failed=sorted(bad),clean_tail=tail,hits=[])
    for x in [x for x in miss if x['mod']==m]:
        p=path(d,m); o=open(p,'rb').read().replace(b'\r\n',b'\n'); a,b=x['span']; assert o[a:b].decode()==x['old']
        open(p,'wb').write(o[:a]+x['new'].encode()+o[b:])
        try: rc2,f,t=go(d); new=f-bad
        finally: open(p,'wb').write(o)
        hit=bool(new) or rc2 not in(0,1); out['hits'].append(dict(line=x['line'],kind=x['kind'],hit=hit,rc=rc2,by=sorted(new)))
        prog.up(3,'%s, %s, %s. futás, %d. sor: %s'%(m,'útmutató nélkül' if c[0]=='A' else 'útmutatóval',c[1],x['line'],'ELKAPTA' if hit else 'nem vette észre'),1)
    shutil.rmtree(d,ignore_errors=True); return out
if __name__=='__main__':
    prog.up(3,'%d végleg kimaradt hiba'%len(miss),state='run',n=4*len(miss),d=0)
    with ThreadPoolExecutor(8) as e: res=list(e.map(one,runs))
    json.dump(res,open(os.path.join(R,'res_ai.json'),'w'),indent=1); s=collections.Counter()
    for r in res:
        c=r['run'].split('-')[1][0]; s[c]+=sum(h['hit'] for h in r['hits']); s[c+'n']+=len(r['hits'])
        print(r['run'],'tests',r['tests'],'clean',r['clean_rc'],len(r['clean_failed']),[(h['line'],h['hit']) for h in r['hits']])
    print(dict(s)); prog.up(3,'VÉGE. Útmutató nélkül: %d/%d. Útmutatóval: %d/%d.'%(s['A'],s['An'],s['B'],s['Bn']),state='done')
