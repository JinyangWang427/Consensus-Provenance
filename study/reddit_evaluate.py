"""Grade frozen text judges against the displayed winner, all source votes, and reserved workers."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from estimation import panel_draws


def read_scores(f):
    with gzip.open(f,'rt') as stream:
        return {r['item']:r['margin'] for r in map(json.loads,stream)}


def run(source,audit,qwen,sky):
    results={}; groups=defaultdict(list); seen=0
    for r in source:
        if r['dataset']!='Reddit' or r['mode']!='reserved' or int(r['group'][:16],16)%2!=1 or r['source'][0]<5:
            continue
        seen+=1;k=r['item']
        if k not in qwen or k not in sky:continue
        n,y=r['source']; N,Y=audit[k]
        mass=panel_draws(n,y,5); count=np.arange(6)
        sources=np.array([mass[count>=3].sum(),y/n,Y/N])
        choices=(np.sign([qwen[k],sky[k]])+1)/2
        scores=(1-choices[:,None])+(2*choices[:,None]-1)*sources
        # Exact signed-minority identity for each judge, including margin ties.
        for choice, pair in zip(choices,scores):
            I=np.where(count>=3,choice,1-choice)
            minority=np.minimum(count,5-count)
            np.testing.assert_allclose(pair[0]-pair[1],mass@(minority*(2*I-1))/5,atol=1e-10)
        groups[r['group']].append(scores)
    by_prompt=np.array([np.mean(groups[g],axis=0) for g in sorted(groups)])
    rng=np.random.default_rng(20261212)
    b=rng.integers(len(by_prompt),size=(3000,len(by_prompt)))
    points=by_prompt.mean(0);boot=by_prompt[b].mean(1)
    def summarize(p,v):return {'value':float(p),'paired_prompt_CI':np.quantile(v,[.025,.975]).tolist()}
    for j,name in enumerate(['qwen','sky']):
        z={}
        for i,method in enumerate(['public_majority','all_source_votes','external_workers']):
            z[method]=summarize(points[j,i],boot[:,j,i])
        for i,method in enumerate(['public','all_votes']):
            z[method+'_minus_external']=summarize(points[j,i]-points[j,2],boot[:,j,i]-boot[:,j,2])
        z['decrease_absolute_external_grade_error']=summarize(abs(points[j,0]-points[j,2])-abs(points[j,1]-points[j,2]),
            np.abs(boot[:,j,0]-boot[:,j,2])-np.abs(boot[:,j,1]-boot[:,j,2]))
        results[name]=z
    results['sky_minus_qwen']={name:summarize(points[1,i]-points[0,i],boot[:,1,i]-boot[:,0,i]) for i,name in enumerate(['public_majority','all_source_votes','external_workers'])}
    return {'eligible_test_pairs':seen,'qwen_scored':len(qwen),'sky_scored':len(sky),'matched_pairs':sum(len(g) for g in groups.values()),'matched_prompts':len(groups),'metrics':results}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','audit','qwen','sky','out']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    preds=[read_scores(x) for x in [a.qwen,a.sky]]
    result=run([json.loads(l) for l in a.source.read_text().splitlines()],json.loads(a.audit.read_text()),*preds)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
