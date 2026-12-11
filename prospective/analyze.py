"""Analyze completed, blinded human responses. Input JSONL fields: task_id, worker, choice."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

from fieldwork import dispatch_audit, locked_inputs, make_packets, read_roster
from precision import release_forecast


def first_assignment_sensitivity(admin, first_choices):
    """Sharp binary gain endpoints when an original assignee skips or fails to return."""
    mass = sum(r['weight'] for r in admin.values())
    bounds = np.zeros(2)
    counts = defaultdict(Counter)
    for record in admin.values():
        f = record['forecasts']['CoVal_count']
        q = record['forecasts']['CoVal_constant']
        for task, winner in record['assignments'].items():
            response = first_choices[task]
            counts[f"{record['count']}/winner_{winner}"][response or 'No return'] += 1
            ys = (0, 1) if response in ('Skip', None) else (int(response == winner),)
            gains = [(q-y)**2 - (f-y)**2 for y in ys]
            bounds += record['weight'] / (2*mass) * np.array([min(gains), max(gains)])
    return {'gain_bounds': bounds.tolist(), 'original_choices_by_support_and_winner_position': counts}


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
    mean_f = np.average([r['forecasts']['CoVal_count'] for r in admin.values()],
                        weights=[r['weight'] for r in admin.values()])
    release=release_forecast(admin)
    names=['agreement']+['Brier_'+m for m in methods]+['Brier_gain_count_vs_constant',
        'Brier_gain_sky_counts_vs_sky','Brier_gain_7B_counts_vs_7B',
        'Brier_gain_count_vs_mean_matched','published_winner_A_minus_B_support','designed_release_observed','designed_release_signed_error']
    workers={w:i for i,w in enumerate(sorted(workload))};worker_idx=[];blocks=[];strata=[];inclusion=[]
    for record in admin.values():
        values=[];wis=[]
        for t in record['assignments']:
            w,y=seen[t]
            err={m:(record['forecasts'][m]-y)**2 for m in methods}
            retained_y = (0.4 if record['count']==3 else 1.)*y/release['coverage']
            values.append([y,*[err[m] for m in methods],
                err['CoVal_constant']-err['CoVal_count'],err['sky']-err['sky_counts'],err['7B']-err['7B_counts'],
                (mean_f-y)**2-err['CoVal_count'], (2 if record['assignments'][t]=='A' else -2)*y,
                retained_y,release['forecast']-retained_y])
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
    return {'distinct_workers':len(workers),'distinct_workers_with_usable_votes':len({w for w,_ in seen.values()}),
        'usable_votes':len(seen),'skips_by_stratum':dict(skips),
        'estimates':dict(zip(names,point.tolist())),'agreement_by_support':dict(zip([3,4,5],by_stratum[:,0].tolist())),
        'stratified_prompt_CI':ci(plain),'crossed_worker_prompt_CI':ci(crossed)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['admin','responses','out']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--tasks',type=Path,help='Defaults to tasks.jsonl next to --admin')
    p.add_argument('--roster',type=Path,required=True,help='Private packet,worker CSV')
    p.add_argument('--backfill',type=Path,help='Chronological replacement assignments, JSONL')
    a=p.parse_args()
    admin,_=locked_inputs(a.admin,a.tasks or a.admin.with_name('tasks.jsonl'))
    rows=[json.loads(l) for l in a.responses.read_text().splitlines()]
    backfills=[json.loads(l) for l in a.backfill.read_text().splitlines()] if a.backfill else []
    first,ledger=dispatch_audit(admin,make_packets(admin),read_roster(a.roster),backfills,rows)
    result=analyze(admin,rows)
    result['dispatch']=ledger
    result['original_offers']=first_assignment_sensitivity(admin,first)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
