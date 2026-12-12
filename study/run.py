"""Reproduce the base study, controls, and optional cross-archive extensions."""
import argparse
import os
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--packets',type=Path,help='Also run the two analyses requiring Community Alignment packets')
p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();out=a.out.resolve();out.mkdir(exist_ok=True,parents=True)
if out==ROOT/'results':p.error('Choose a separate regeneration directory')
source=out/'source.jsonl'; audit=out/'audit-counts.json'; forecast=out/'sealed_forecasts.json'
common=['--source',source,'--audit',audit,'--forecasts',forecast]
restricted=out/'independent-source.jsonl'
judge_inputs=['--source',restricted,'--scores',ROOT/'results']
judge_seal=out/'retained_judge_forecasts.json'
jobs=[('study/prepare.py',['--data',a.data,'--source',source,'--audit',audit,'--independent-source',restricted]),
      ('study/restricted_forecast.py',['--source',restricted,'--out',out/'restricted_forecast.json']),
      ('study/forecast.py',['--source',source,'--out',forecast]),
      ('study/evaluate.py',[*common,'--out',out/'audit.json']),
      ('study/robustness.py',['--data',a.data,*common,'--out',out/'robustness.json']),
      ('study/external_workers.py',['--data',a.data,'--out',out/'external_workers.json']),
      ('study/one_bit.py',['--source',source,'--out',out/'one_bit.json']),
      ('study/reddit_evaluate.py',['--source',source,'--audit',audit,'--qwen',ROOT/'results'/'reddit-qwen.jsonl.gz','--sky',ROOT/'results'/'reddit-sky.jsonl.gz','--out',out/'reddit_judges.json']),
      ('study/retention_forecast.py',['--source',restricted,'--out',out/'retention_forecasts.json']),
      ('study/retention_evaluate.py',['--source',restricted,'--audit',audit,'--forecasts',out/'retention_forecasts.json','--data',a.data,'--out',out/'retention_audit.json']),
      ('study/retained_judges.py',['seal',*judge_inputs,'--out',judge_seal]),
      ('study/retained_judges.py',['audit',*judge_inputs,'--audit',audit,'--sealed',judge_seal,'--worker-data',a.data,'--out',out/'retained_judge_audit.json']),
      ('study/native_margins.py',['--data',a.data/'helpsteer-preference.jsonl.gz','--out',out/'native_margins.json']),
      ('theory/check_retention.py',['--out',out/'retention_certificates.json']),
      ('theory/check.py',['--out',out/'theory.json']),
      ('study/retained_baselines.py',['--data',out,'--out',out/'retained_baselines.json']),
      ('study/guided_release.py',['--data',out,'--public',a.data,'--out',out/'guided_release.json']),
      ('study/finite_certificate.py',['--out',out/'finite_certificate.json'])]
extensions=['retained_baselines.json','guided_release.json','finite_certificate.json']
if a.packets:
    for name in ('equal_coverage','finite_archive'):
        opt=['--certificate',out/'finite_certificate.json'] if name=='finite_archive' else []
        jobs.append(('study/'+name+'.py',['--data',out,'--packets',a.packets,*opt,'--out',out/(name+'.json')]))
        extensions.append(name+'.json')
for script,opts in jobs:
    if script in ('study/guided_release.py','study/equal_coverage.py','study/finite_archive.py'):
        opts.extend(['--refs',ROOT/'results'])
    subprocess.run([sys.executable,ROOT/script,*opts],check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
def matches(left,right):
    if isinstance(left,dict) and isinstance(right,dict):
        return left.keys()==right.keys() and all(matches(left[k],right[k]) for k in left)
    if isinstance(left,list) and isinstance(right,list):
        return len(left)==len(right) and all(matches(x,y) for x,y in zip(left,right))
    if type(left) in (int,float) and type(right) in (int,float):
        return math.isclose(left,right,rel_tol=1e-8,abs_tol=1e-10)
    return left==right

for name in ['sealed_forecasts.json','restricted_forecast.json','audit.json','robustness.json','external_workers.json','one_bit.json','reddit_judges.json','theory.json','retention_forecasts.json','retention_audit.json','native_margins.json','retention_certificates.json','retained_judge_forecasts.json','retained_judge_audit.json',*extensions]:
    one=(out/name).read_bytes()
    two=(ROOT/'results'/name).read_bytes()
    if one==two:
        print(name,'matches reference exactly',flush=True)
    elif matches(json.loads(one),json.loads(two)):
        print(name,'matches reference to floating point tolerance',flush=True)
    else:
        raise ValueError(f'Regeneration disagrees with {name}')
