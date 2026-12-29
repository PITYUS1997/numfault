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
