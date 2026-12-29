import json,os,random,shutil,sys
from pathlib import Path
sys.path.insert(0,'E:/jocuccok/numfault/src')
from numfault.guide import markdown
R=Path(__file__).resolve().parent; S=R.parent; N=Path(os.environ['TEMP'])/'nf2'; N.mkdir(exist_ok=True)
CFG={'metpy':(S/'pilot2/src/MetPy','tests/calc',S/'pilot2/venv/Scripts/python.exe','src',''),'pvlib':(S/'pilot/pvlib','tests',S/'pilot/venv/Scripts/python.exe','.','')}
rnd=random.Random(2026); split={}; tasks=[]
for pk,(root,tests,py,imp,_) in CFG.items():
    rep=json.loads((R/pk/'report.json').read_text(encoding='utf8')); mods={}
    for f in rep['faults']:
        if f['status']=='missed' and f['effect']['status']=='changes the result' and (pk!='metpy' or '/calc/' in f['file']): mods.setdefault(f['file'],[]).append(f)
    for file,fs in sorted(mods.items()):
        m=Path(file).stem; fs.sort(key=lambda f:(f['line'],f['span'])); shown=sorted(x['id'] for x in rnd.sample(fs,(len(fs)+1)//2))
        split[f'{pk}-{m}']=dict(shown=shown,hidden=[f['id'] for f in fs if f['id'] not in shown])
        for arm in ('N',) if pk=='metpy' else ('K','N'):
            d=N/f'{pk}-{m}-{arm}'
            if d.exists(): continue
            shutil.copytree(root,d,ignore=shutil.ignore_patterns('.git','docs','talks','tutorials','examples','benchmarks','paper','__pycache__','.numfault','*.egg-info'))
            own=(d/tests/('test_calc_tools.py' if (pk,m)==('metpy','tools') else f'test_{m}.py')).relative_to(d).as_posix()
            run=f'PYTHONPATH={imp} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 "{py.as_posix()}" -m pytest -q -p no:cacheprovider {tests}/test_numfault.py'
            t=f"Work only inside {d.as_posix()}, a copy of the package. Do not read or write any other folder, do not use the web, and do not start other agents.\n\nTask: improve the tests of the module {file}. Its existing tests are in {own}.\n\n"
            if arm=='N':
                sub=dict(rep,faults=[f for f in rep['faults'] if f['id'] in shown]); (d/'nf').mkdir(); (d/'nf/report.json').write_text(json.dumps(sub),encoding='utf8'); (d/'GUIDE.md').write_text(markdown(sub),encoding='utf8')
                shutil.copytree('E:/jocuccok/numfault/src/numfault',d/'nftool/numfault',ignore=shutil.ignore_patterns('__pycache__')); c=d/'nftool/numfault/cli.py'
                c.write_text(c.read_text(encoding='utf8').replace('    package = a.package or','    if a.cmd != "verify":\n        raise SystemExit("only verify is available here")\n    package = a.package or',1),encoding='utf8')
                t+="First read GUIDE.md in this folder. It lists some errors the existing tests do not notice, as examples. The module may have more weak spots of the same kinds in other places: look for them too, and add checks for those as well.\n\n"
            t+=f"Rules:\n- Write your new tests in one new file, {tests}/test_numfault.py. Do not change any other test or code file.\n- Add at most 20 test functions.\n- Every test in the file must pass on the code as it is now.\n- Stop after about 30 tool calls at most.\n\nRun your tests from {d.as_posix()} with:\n{run}\n\n"
            if arm=='N': t+=f"To see which listed errors your tests catch, run:\nPYTHONPATH=nftool PYTHONDONTWRITEBYTECODE=1 \"{py.as_posix()}\" -m numfault verify . {tests}/test_numfault.py --out nf --workers 2 --python \"{py.as_posix()}\"\n\n"
            t+=f"When you are finished, write the file DONE.txt in {d.as_posix()} with one line: the number of test functions. Then reply with one short sentence.\n"
            (d/'TASK.md').write_text(t,encoding='utf8'); tasks.append(d.name)
(R/'split.json').write_text(json.dumps(split,indent=1)); print({k:(len(v['shown']),len(v['hidden'])) for k,v in split.items()}); print(tasks)
