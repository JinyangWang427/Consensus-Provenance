"""Analyze completed, blinded human responses. Input JSONL fields: task_id, worker, choice."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np


def analyze(admin, judgments, draws=3000):
    lookup={t:(item,d) for item,a in admin.items() for t,d in a['assignments'].items()}
    seen={}; skips=Counter(); assigned=defaultdict(set); workload=Counter()
    for r in judgments:
        task=r['task_id']; worker=r['worker']; choice=r['choice']
        if not worker or task not in lookup or choice not in ('A','B','Skip'):
            raise ValueError('Invalid task, worker, or response')
        item,correct=lookup[task]
        if worker in assigned[item]:raise ValueError('Worker saw same prompt more than once')
        assigned[item].add(worker);workload[worker]+=1
        if choice=='Skip':
            skips[admin[item]['count']]+=1
            continue
        if task in seen:raise ValueError('Two usable judgments for one assigned task')
        seen[task]=(worker,int(choice==correct))
    missing=set(lookup)-set(seen)
    if missing:raise ValueError(f'{len(missing)} tasks require a non-skip human judgment')
    if max(workload.values())>12:raise ValueError('Study limit is twelve tasks per worker')
    methods=list(next(iter(admin.values()))['forecasts'])
    names=['agreement']+['Brier_'+m for m in methods]+['Brier_gain_count_vs_constant',
        'Brier_gain_sky_counts_vs_sky','Brier_gain_7B_counts_vs_7B']
    workers={w:i for i,w in enumerate(sorted(workload))};worker_idx=[];blocks=[];strata=[];inclusion=[]
    for record in admin.values():
        values=[];wis=[]
        for t in record['assignments']:
            w,y=seen[t]
            err={m:(record['forecasts'][m]-y)**2 for m in methods}
            values.append([y,*[err[m] for m in methods],
                err['CoVal_constant']-err['CoVal_count'],err['sky']-err['sky_counts'],err['7B']-err['7B_counts']])
            wis.append(workers[w])
        blocks.append(values);worker_idx.append(wis);strata.append(record['count']);inclusion.append(record['weight'])
    blocks=np.array(blocks);wi=np.array(worker_idx); strata=np.array(strata); inclusion=np.array(inclusion)
    bins=[np.flatnonzero(strata==s) for s in [3,4,5]]
    mass=np.array([inclusion[idx].sum() for idx in bins]);mass/=mass.sum()
    by_stratum=np.stack([blocks[idx].mean(axis=(0,1)) for idx in bins])
    point=mass@by_stratum
    rng=np.random.default_rng(20261212); plain=[]; crossed=[]
    for _ in range(draws):
        ids=[rng.choice(idx,size=len(idx),replace=True) for idx in bins]
        plain.append(mass@np.stack([blocks[idx].mean(axis=(0,1)) for idx in ids]))
        worker_weights=rng.multinomial(len(workers),np.repeat(1/len(workers),len(workers)))
        weighted=[]
        for idx in ids:
            ws=worker_weights[wi[idx]]
            if ws.sum()==0:break
            weighted.append(np.sum(blocks[idx]*ws[:,:,None],axis=(0,1))/ws.sum())
        if len(weighted)==len(ids):crossed.append(mass@np.stack(weighted))
    def ci(values):
        return {k:v.tolist() for k,v in zip(names,np.quantile(values,[.025,.975],axis=0).T)}
    return {'distinct_workers':len(workers),'usable_votes':len(seen),'skips_by_stratum':dict(skips),
        'estimates':dict(zip(names,point.tolist())),'agreement_by_support':dict(zip([3,4,5],by_stratum[:,0].tolist())),
        'stratified_prompt_CI':ci(plain),'crossed_worker_prompt_CI':ci(crossed)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['admin','responses','out']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();admin=json.loads(a.admin.read_text())
    rows=[json.loads(l) for l in a.responses.read_text().splitlines()]
    a.out.write_text(json.dumps(analyze(admin,rows),indent=2,allow_nan=False)+'\n')
