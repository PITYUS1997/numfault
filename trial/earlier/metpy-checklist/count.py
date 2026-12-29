import sys,os,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from finder import find
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'src')
for n,s in {'MetPy':'src/metpy/calc','fluids':'fluids','pyet':'pyet','windpowerlib':'windpowerlib','python-skyfield':'skyfield'}.items():
    c=collections.Counter(); k=collections.Counter()
    for d,ds,fs in os.walk(os.path.join(R,n,s)):
        if 'test' in d: continue
        for f in fs:
            if f.endswith('.py') and 'test' not in f:
                try: o=find(os.path.join(d,f))[1]
                except Exception as e: print('ERR',f,e); continue
                c[f]+=len(o)
                for x in o: k[x['kind']]+=1
    print(n,sum(c.values()),c.most_common(8)); print('   ',dict(k))
