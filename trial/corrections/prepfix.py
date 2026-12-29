import sys,os,shutil,json
from pathlib import Path
sys.path.insert(0,'E:/jocuccok/numfault/src')
from numfault import cli
R=Path(__file__).resolve().parent; N=Path(os.environ['TEMP'])/'nf3'; root=R.parent/'pilot2/src/MetPy'; py=(R.parent/'pilot2/venv/Scripts/python.exe').as_posix()
for q in sorted((R/'q').glob('*.py')):
    n=q.stem[7:]; d=N/n; shutil.copytree(root,d,ignore=shutil.ignore_patterns('.git','docs','talks','tutorials','examples','benchmarks','__pycache__','*.egg-info'))
    shutil.copy(q,d/'tests/calc'/q.name)
    (d/'TASK.md').write_text(cli.FIX_TASK.format(questions=f'`tests/calc/{q.name}`',package='src/metpy')+f"\nWork only inside {d.as_posix()}, do not use the web, do not start other agents. About 30 tool calls at most.\n\nRun tests from that folder with:\nPYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \"{py}\" -m pytest -q -p no:cacheprovider tests/calc/{q.name}\n\nWhen finished, reply with one short sentence.\n",encoding='utf8')
    (R/f'before_{n}.json').write_text(json.dumps(cli.fingerprint(d))); print(d.as_posix())
