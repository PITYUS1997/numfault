"""For each fault that all AI-written tests missed: does it change a result on inputs with a missing value?"""
import sys,os,json,importlib,types,warnings,inspect; R=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(R,'src','MetPy','src'))
import numpy as np; warnings.simplefilter('ignore')
from metpy.units import units; import metpy.calc as mc
from metpy.calc import tools,thermo,indices,basic
P=np.array([1000,950,900,850,800,700,600,500,400,300.]); H=np.array([100,540,990,1460,1950,3010,4200,5570,7180,9160.]); T=np.array([25,21,17,13,10,2,-6,-17,-30,-46.]); D=np.array([20,18,14,10,4,-6,-15,-28,-42,-58.])
def nan(a,i): b=a.copy(); b[i]=np.nan; return b
hp,m,C=units.hPa,units.m,units.degC
cases={}
for i in (None,0,4,9):
    p=(P if i is None else nan(P,i))*hp; h=(H if i is None else nan(H,i))*m; t=T*C; d=D*C; t2=(T if i is None else nan(T,i))*C; d2=(D if i is None else nan(D,i))*C
    cases.update({f'get_layer NaN pressure {i}':lambda f,p=p:f('tools','get_layer')(p,T*C,depth=200*hp),f'get_layer NaN pressure, given bottom {i}':lambda f,p=p:f('tools','get_layer')(p,T*C,bottom=900*hp,depth=200*hp),
     f'get_layer NaN height {i}':lambda f,h=h:f('tools','get_layer')(P*hp,T*C,height=h,depth=2000*m),
     f'precipitable_water NaN pressure {i}':lambda f,p=p:f('indices','precipitable_water')(p,D*C),f'precipitable_water NaN dewpoint {i}':lambda f,d2=d2:f('indices','precipitable_water')(P*hp,d2),
     f'parcel_profile NaN pressure {i}':lambda f,p=p:f('thermo','parcel_profile')(p,25*C,20*C),f'parcel_profile above LCL {i}':lambda f,p=p:f('thermo','parcel_profile')(p[:2],25*C,10*C)})
cases['coriolis degrees']=lambda f:f('basic','coriolis_parameter')(45*units.degrees); cases['coriolis bad radians']=lambda f:f('basic','coriolis_parameter')(45.)
def out(fn,get):
    try: r=fn(get); return [np.round(np.asarray(getattr(x,'m',x),float),6).tolist() for x in (r if isinstance(r,tuple) else (r,))]
    except Exception as e: return type(e).__name__+': '+str(e)[:70]
base={k:out(c,lambda mod,n:getattr(importlib.import_module('metpy.calc.'+mod),n)) for k,c in cases.items()}
for x in json.load(open(os.path.join(R,'res_metpy.json'))):
    if x['rc'] or x['rc_full']: continue
    M=importlib.import_module('metpy.calc.'+x['mod']); b=open(M.__file__,'rb').read().replace(b'\r\n',b'\n'); y,z=x['span']; src=(b[:y]+x['new'].encode()+b[z:]).decode()
    n=types.ModuleType(M.__name__); n.__file__=M.__file__; n.__package__='metpy.calc'; exec(compile(src,M.__file__,'exec'),n.__dict__)
    get=lambda mod,name:getattr(n if mod==x['mod'] else importlib.import_module('metpy.calc.'+mod),name)
    ch=[(k,base[k],v) for k,c in cases.items() if repr(v:=out(c,get))!=repr(base[k])]
    print(x['mod'],x['line'],'CHANGES' if ch else 'no change found',len(ch)); 
    for k,a,v in ch[:2]: print('    ',k,'\n        correct:',str(a)[:170],'\n        faulty: ',str(v)[:170])
