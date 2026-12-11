"""Seal cohort-level predictions before the external worker outcomes are read."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from estimation import source_hist,analytic_rules,beta_binomial,margin_statistics,moment_interval


def split(g):
    return int(g[:16],16)%2


def grouped(rows):
    groups=defaultdict(list)
    for group,z in rows:groups[group].append(z)
    return np.array([np.mean(groups[g],axis=0) for g in sorted(groups)])


def counts_needed(row,n):
    return row['source'][0]>=n+int(row['mode']=='all')


def run(source):
    rows=[json.loads(l) for l in source.read_text().splitlines()]
    results={}
    for n in (3,5):
        cv=[(r['group'],np.r_[*margin_statistics(r['source'],n)]) for r in rows
            if r['dataset']=='CoVal' and r['mode']=='all' and not split(r['group']) and counts_needed(r,n)]
        h,y=np.split(grouped(cv).mean(0),2)
        # Half an effective prompt prevents a zero denominator in a sparse stratum.
        prior=y.sum()
        def smoothed(den,num):return (len(set(g for g,_ in cv))*num+.5*prior)/(len(set(g for g,_ in cv))*den+.5)
        per_count=smoothed(h,y)
        by_bit=np.r_[per_count[0],np.repeat(smoothed(h[1:].sum(),y[1:].sum()),n//2)]
        batches=defaultdict(list)
        for r in rows:
            if counts_needed(r,n):batches[r['dataset'],r['mode']].append(r)
        for (ds,mode),samples in sorted(batches.items()):
            tr=[(r['group'],source_hist(r['source'],n)) for r in samples if not split(r['group'])]
            te=[(r['group'],source_hist(r['source'],n)) for r in samples if split(r['group'])]
            if not te:continue
            hist=grouped(te).mean(0)
            rules=analytic_rules(n)
            rules['CoVal_constant']=np.full(n//2+1,prior)
            rules['CoVal_count']=per_count
            rules['CoVal_unanimity_bit']=by_bit
            if tr:rules['beta_binomial']=beta_binomial(n,grouped(tr).mean(0))
            results[f'{ds}/{mode}/{n}']=dict(dataset=ds,mode=mode,n=n,test_prompts=len(set(g for g,_ in te)),
                test_items=len(te),fit_prompts=len(set(g for g,_ in tr)),hist=hist.tolist(),
                weights={k:v.tolist() for k,v in rules.items()},
                means={k:float(hist@v) for k,v in rules.items()},
                iid_moment_interval=moment_interval(hist) if n==5 else None)
    return {'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'cohorts':results}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.source),indent=2,allow_nan=False)+'\n')
