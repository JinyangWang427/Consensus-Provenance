"""Open the sealed audit counts and evaluate the precomputed cohort forecasts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from estimation import margin_statistics, panel_draws
from forecast import split, counts_needed


def single_panel(rows,n,audit,coeff,rng,replicates=1000):
    # Sample one source panel and one different audit ballot for every item.
    memo=defaultdict(list)
    for row in rows:memo[row['group']].append(row)
    prediction=np.zeros(replicates); truth=np.zeros(replicates)
    for items in memo.values():
        pp=np.zeros(replicates); tt=np.zeros(replicates)
        for r in items:
            total,yes=r['source']
            source_yes=rng.choice(n+1,size=replicates,p=panel_draws(total,yes,n))
            if r['mode']=='all':
                prob=(yes-source_yes)/(total-n)
            else:
                count,positive=audit[r['item']]; prob=positive/count
            agrees=(rng.random(replicates)<prob)==(source_yes>n//2)
            tt+=agrees; pp+=coeff[np.minimum(source_yes,n-source_yes)]
        prediction+=pp/len(items); truth+=tt/len(items)
    diff=(prediction-truth)/len(memo)
    return {'replicates':replicates,'mean_signed_error':float(diff.mean()),
            'realization_error_percentiles':np.quantile(diff,[.025,.975]).tolist()}


def evaluate(rows,audit,sealed):
    out={}
    cohorts=defaultdict(list)
    for r in rows:
        if split(r['group']):cohorts[r['dataset'],r['mode']].append(r)
    for key,s in sealed['cohorts'].items():
        n=s['n']; cur=[r for r in cohorts[s['dataset'],s['mode']] if counts_needed(r,n)]
        grouped=defaultdict(list)
        for r in cur:
            held=None if s['mode']=='all' else audit[r['item']]
            h,y=margin_statistics(r['source'],n,held)
            grouped[r['group']].append(np.r_[h,y])
        m=np.stack([np.mean(grouped[g],axis=0) for g in sorted(grouped)])
        rng=np.random.default_rng(20261212)
        bs=rng.integers(len(m),size=(3000,len(m)))
        k=n//2+1
        h=m[:,:k]; y=m[:,k:]
        truth=y.sum(1)
        assert np.allclose(h.mean(0),s['hist'])
        stats={'test_prompts':len(m),'test_items':len(cur),'reference':float(truth.mean()),
               'reference_CI':np.quantile(truth[bs].mean(1),[.025,.975]).tolist() if len(m)>1 else None,
               'inference_scope':'single prompt, no interval' if len(m)==1 else 'descriptive clustered interval; see sample size', 'methods':{}}
        for name,raw in s['weights'].items():
            w=np.array(raw); prediction=h@w; diff=prediction-truth
            if not np.isclose(prediction.mean(),s['means'][name]):raise ValueError('Frozen forecasts changed')
            ci=np.quantile(diff[bs].mean(1),[.025,.975])
            stats['methods'][name]={'forecast':float(prediction.mean()),'error':float(diff.mean()),
                 'error_CI':ci.tolist() if len(m)>1 else None,'within_three_points':bool(ci[0]>-.03 and ci[1]<.03) if len(m)>1 else None}
            if name.startswith('CoVal') or name=='beta_binomial':
                brier=h@(w*w)+y@(1-2*w)
                stats['methods'][name]['individual_Brier']=float(brier.mean())
        if 'CoVal_count' in s['weights']:
            def risk(j):
                w=np.array(s['weights'][j]);return h@(w*w)+y@(1-2*w)
            difference=risk('CoVal_constant')-risk('CoVal_count')
            stats['external_count_Brier_gain']={'value':float(difference.mean()),
                'prompt_CI':np.quantile(difference[bs].mean(1),[.025,.975]).tolist() if len(m)>1 else None}
        stats['observed_support_by_minority_count']=[float(a/b) if b>0 else None for a,b in zip(y.mean(0),h.mean(0))]
        stats['single_realized_panel']=single_panel(cur,n,audit,np.array(s['weights']['minimax_counts']),rng)
        out[key]=stats
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','audit','forecasts','out']:p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    sealed=json.loads(a.forecasts.read_text()); sd=hashlib.sha256(a.source.read_bytes()).hexdigest()
    if sd!=sealed['source_sha256']:raise ValueError('Source data changed after forecasting')
    rows=[json.loads(l) for l in a.source.read_text().splitlines()]
    audit=json.loads(a.audit.read_text())
    result=evaluate(rows,audit,sealed)
    a.out.write_text(json.dumps({'forecast_sha256':hashlib.sha256(a.forecasts.read_bytes()).hexdigest(),
       'cohorts':result},allow_nan=False,indent=2)+'\n')
    for key,z in result.items():
        if key.endswith('/5'):
            m=z['methods']['minimax_counts']
            print(key,z['test_prompts'],z['test_items'],round(z['reference'],4),round(m['error'],4),
                  [round(x,4) for x in m['error_CI']] if m['error_CI'] else None,m['within_three_points'])
