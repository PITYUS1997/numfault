import os,sys,ast,json,shutil,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from finder import find
import prog
R=os.path.dirname(os.path.abspath(__file__)); SRC=os.path.join(R,'src','MetPy'); PY=os.path.join(R,'venv','Scripts','python.exe'); W=4
T={'tools':'calc_tools'}
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONIOENCODING='utf8')
def pt(d,args,to=400):
    chk="import sys,metpy,os,pytest;assert os.path.abspath(metpy.__file__).startswith(%r),metpy.__file__;sys.exit(pytest.main(%r))"%(d,['-q','-x','--timeout=60','-p','no:cacheprovider']+args)
    r=subprocess.run([PY,'-c',chk],cwd=d,env=dict(ENV,PYTHONPATH=os.path.join(d,'src')),capture_output=True,text=True,encoding='utf8',errors='replace',creationflags=0x4000,timeout=to)
    return r.returncode,(r.stdout+r.stderr)[-400:].replace(R,'.')
def path(d,m): return os.path.join(d,'src','metpy','calc',m+'.py')
def pool():
    q=Queue()
    for i in range(W):
        d=os.path.join(R,'c%d'%i); shutil.rmtree(d,ignore_errors=True); shutil.copytree(SRC,d,ignore=shutil.ignore_patterns('.git','docs','talks','tutorials','examples')); q.put(d)
    return q
def main():
    prog.init(); prog.up(0,'Munkamásolatok készítése',state='run'); q=pool(); jobs=[]
    for m in ['basic','cross_sections','indices','kinematics','thermo','tools','turbulence']:
        b,o=find(path(SRC,m))
        for x in o:
            new=b[:x['span'][0]]+x['new'].encode()+b[x['span'][1]:]
            try: ast.parse(new)
            except SyntaxError: continue
            x.update(mod=m,src=new); jobs.append(x)
    mods=sorted({x['mod'] for x in jobs}); prog.up(0,'%d lehetséges hiba, %d modul'%(len(jobs),len(mods)),n=len(jobs)+len(mods))
    def run(x,args,st):
        d=q.get(); p=path(d,x['mod']); o=open(p,'rb').read()
        try:
            open(p,'wb').write(x['src'])
            try: return pt(d,args)
            except subprocess.TimeoutExpired: return 99,'timeout'
        finally: open(p,'wb').write(o); q.put(d)
    def base(m):
        rc,t=run(dict(mod=m,src=open(path(SRC,m),'rb').read()),['tests/calc/test_%s.py'%T.get(m,m)],0); prog.up(0,'Változatlan %s: %s'%(m,'rendben' if rc==0 else 'HIBA'),1); return m,rc,t
    def one(x):
        x['rc'],x['tail']=run(x,['tests/calc/test_%s.py'%T.get(x['mod'],x['mod'])],0)
        prog.up(0,'%s %d. sor, %s: %s'%(x['mod'],x['line'],x['kind'],'KIMARADT' if x['rc']==0 else 'elkapták'),1); return x
    with ThreadPoolExecutor(W) as e:
        bs=list(e.map(base,mods)); print(bs)
        if any(rc for _,rc,_ in bs): prog.up(0,'A változatlan kód hibázik, leállok'); sys.exit(1)
        res=list(e.map(one,jobs)); s=[x for x in res if x['rc']==0]
        prog.up(0,'%d hibából elsőre %d maradt ki'%(len(res),len(s)),state='done'); prog.up(1,state='run',n=len(s))
        def full(x):
            x['rc_full'],x['tail_full']=run(x,['tests/calc'],1); prog.up(1,'%s %d. sor: %s'%(x['mod'],x['line'],'végleg kimaradt' if x['rc_full']==0 else 'a teljes készlet elkapta'),1)
        list(e.map(full,s))
    for x in res: x.pop('src')
    json.dump(res,open(os.path.join(R,'res_metpy.json'),'w'),indent=1)
    f=[x for x in s if x['rc_full']==0]; prog.up(1,'Végeredmény: %d hibából %d maradt ki'%(len(res),len(f)),state='done')
    for x in res: print(x['mod'],x['line'],x['kind'],x['rc'],x.get('rc_full'),'|',x['old'][:90].replace('\n',' '),'=>',x['new'][:60].replace('\n',' '))
if __name__=='__main__': main()
