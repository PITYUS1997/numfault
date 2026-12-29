import ast, sys, os, shutil, subprocess, json, random, time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
ROOT=os.path.dirname(os.path.abspath(__file__)); SRC=os.path.join(ROOT,'pvlib'); PY=os.path.join(ROOT,'venv','Scripts','python.exe')
MODS=['irradiance','solarposition','temperature','shading','iam','atmosphere','tracking','snow','soiling','clearsky','albedo','singlediode']
def name(f): return f.attr if isinstance(f,ast.Attribute) else getattr(f,'id','')
def find(path):
    s=open(path,encoding='utf8').read(); t=ast.parse(s); out=[]
    L=s.encode().splitlines(True); off=[0]
    for l in L: off.append(off[-1]+len(l))
    b=s.encode()
    P=lambda n:(off[n.lineno-1]+n.col_offset, off[n.end_lineno-1]+n.end_col_offset)
    seg=lambda n:b[slice(*P(n))].decode()
    def add(k,n,new): out.append(dict(kind=k,line=n.lineno,span=P(n),old=seg(n),new=new))
    for n in ast.walk(t):
        if isinstance(n,ast.Call):
            f=name(n.func); a=n.args
            if f in('radians','deg2rad','degrees','rad2deg') and len(a)==1: add('unit: conversion dropped',n,'('+seg(a[0])+')')
            if f in('cosd','sind','tand') and len(a)==1: add('unit: degrees read as radians',n,'np.%s(%s)'%(f[:-1],seg(a[0])))
            if f in('sin','sind','tan','tand') and len(a)==1: add('sign: angle convention flipped',n,'(-%s)'%seg(n))
            if f in('maximum','minimum','clip') and len(a)>=2 and isinstance(n.func,ast.Attribute) and name(n.func.value)=='np': add('limit: physical bound removed',n,'('+seg(a[0])+')')
            if f=='where' and len(a)==3: add('special value: guard removed',n,'('+seg(a[1])+')'); 
            if f in('nansum','nanmean','nanmax','nanmin'): add('special value: NaN handling dropped',n.func,seg(n.func).replace('nan',''))
        if isinstance(n,ast.Constant) and n.value in(273.15,): add('unit: kelvin offset dropped',n,'0.0')
        if isinstance(n,ast.Attribute) and n.attr=='nan' and name(n.value)=='np': add('special value: NaN becomes 0',n,'0.0')
    return b,out
def main():
    jobs=[]
    for m in MODS:
        b,o=find(os.path.join(SRC,'pvlib',m+'.py'))
        for x in o:
            x['mod']=m; new=b[:x['span'][0]]+x['new'].encode()+b[x['span'][1]:]
            try: ast.parse(new)
            except SyntaxError: continue
            x['src']=new; jobs.append(x)
    print('candidates',len(jobs)); random.seed(20261229)
    N=int(sys.argv[1]); jobs=random.sample(jobs,min(N,len(jobs)))
    W=10; q=Queue(); 
    for i in range(W):
        d=os.path.join(ROOT,'w%d'%i); shutil.rmtree(d,ignore_errors=True); shutil.copytree(SRC,d,ignore=shutil.ignore_patterns('.git','docs')); q.put(d)
    def run(x):
        d=q.get(); p=os.path.join(d,'pvlib',x['mod']+'.py'); o=open(p,'rb').read()
        try:
            open(p,'wb').write(x['src']); env=dict(os.environ,PYTHONPATH=d,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            chk="import pvlib,os,sys,pytest;assert os.path.abspath(pvlib.__file__).startswith(%r),pvlib.__file__;sys.exit(pytest.main(['-q','-x','--timeout=60','-p','no:cacheprovider','tests/test_%s.py']))"%(d,x['mod'])
            r=subprocess.run([PY,'-c',chk],cwd=d,env=env,capture_output=True,text=True)
            x['rc']=r.returncode; x['tail']=(r.stdout+r.stderr)[-300:]
        finally: open(p,'wb').write(o); q.put(d)
        return x
    # baseline
    base={m:run(dict(mod=m,src=open(os.path.join(SRC,'pvlib',m+'.py'),'rb').read()))['rc'] for m in MODS}; print('baseline',base)
    t=time.time()
    with ThreadPoolExecutor(W) as e: res=list(e.map(run,jobs))
    for x in res: x.pop('src')
    json.dump(res,open(os.path.join(ROOT,'res.json'),'w'),indent=1)
    print('secs',round(time.time()-t),'rcs',{c:sum(x['rc']==c for x in res) for c in {x['rc'] for x in res}})
    ks={}
    for x in res: ks.setdefault(x['kind'],[0,0]); ks[x['kind']][0]+=1; ks[x['kind']][1]+=x['rc']==0
    for k,v in sorted(ks.items()): print(k,'n=%d survived=%d'%tuple(v))
    for x in res:
        if x['rc']==0: print(x['mod'],x['line'],x['kind'],'|',x['old'][:90].replace('\n',' '),'=>',x['new'][:70].replace('\n',' '))
main()
