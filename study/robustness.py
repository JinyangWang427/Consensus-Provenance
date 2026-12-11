"""Secondary tests: change the assignment of whole workers and audit a small budget."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from estimation import source_hist, panel_draws, analytic_rules
from forecast import split
from prepare import binary_benchmarks, check_inputs


@lru_cache(maxsize=None)
def expected(n_total, n_yes):
    hist=source_hist((n_total,n_yes),5)
    pred=hist@analytic_rules(5)['minimax_counts']
    vote_b=panel_draws(n_total,n_yes,5)[3:].sum()
    return pred,vote_b


def worker_sensitivity(data):
    pools=defaultdict(list)
    for d,g,k,votes in binary_benchmarks(data):
        if split(g) and len(votes)>=6:pools[d].append((g,votes))
    result={}
    for d in ['Reddit','CoVal','DICES-350','DICES-990']:
        rows=pools[d]
        ids=sorted({w for _,vs in rows for w in vs}); ix={s:i for i,s in enumerate(ids)}
        groups,gid=np.unique([g for g,_ in rows],return_inverse=True)
        ri=[];ci=[];choice=[]
        for i,(_,vs) in enumerate(rows):
            for w,v in vs.items():
                ri.append(i);ci.append(ix[w]);choice.append(v)
        shape=(len(rows),len(ids))
        ratings=csr_matrix((choice,(ri,ci)),shape=shape)
        participation=csr_matrix((np.ones(len(ri),dtype=int),(ri,ci)),shape=shape)
        totals=np.diff(participation.indptr); y=ratings.sum(axis=1).A1
        errors=[];num=[]
        for s in range(200):
            source=(np.random.default_rng(827412+s).uniform(size=len(ids))>=1/3).astype(int)
            counts=participation@source; positives=ratings@source
            eligible=(counts>=5)&(totals>counts)
            if not np.any(eligible):continue
            pred,maj=np.array([expected(int(a),int(b)) for a,b in zip(counts[eligible],positives[eligible])]).T
            yout=(y[eligible]-positives[eligible])/(totals[eligible]-counts[eligible])
            truth=maj*yout+(1-maj)*(1-yout)
            g=gid[eligible]; n=np.bincount(g,minlength=len(groups))
            bygroup=np.bincount(g,weights=pred-truth,minlength=len(groups))[n>0]/n[n>0]
            errors.append(bygroup.mean());num.append(len(bygroup))
        result[d]={'partitions':len(errors),'worker_count':len(ids),
                   'test_prompts_range':[min(num),max(num)],
                   'error_quantiles':np.quantile(errors,[.025,.5,.975]).tolist(),
                   'fraction_abs_error_le_three_pp':float(np.mean(np.abs(errors)<=.03))}
    return result


def audit_budget(rows,hidden,forecasts):
    # Given a realized five-ballot panel per item, estimate the target-pool
    # average from a simple random sample of prompts and one external ballot each.
    results={}
    for d,mode in [('Reddit','reserved'),('CoVal','reserved'),('DICES-350','reserved'),
                   ('DICES-990','reserved'),('SummEval-4','crowd-to-expert')]:
        s=forecasts[f'{d}/{mode}/5']
        box=defaultdict(list)
        weights=np.array(s['weights']['CoVal_count'])
        analytic=np.array(s['weights']['minimax_counts'])
        for r in rows:
            if r['dataset']!=d or r['mode']!=mode or r['source'][0]<5 or not split(r['group']):continue
            # Randomization uses the item hash independently of the audit label.
            rng=np.random.default_rng(int(r['item'][:16],16))
            k=rng.choice(6,p=panel_draws(*r['source'],5));minor=min(k,5-k)
            a,b=hidden[r['item']];prob=b/a if k>=3 else 1-b/a
            box[r['group']].append([prob,0,1-minor/5,weights[minor],analytic[minor]])
        matrix=np.stack([np.mean(v,axis=0) for v in box.values()])
        mu=matrix[:,0]; N=len(mu)
        methods=['audit_only','vote_share_control','CoVal_count_control','minimax_control']
        budgets={}
        for b in (24,48,96):
            if b>N:continue
            budgets[b]={}
            for h,method in zip(matrix[:,1:].T,methods):
                var=((1-b/N)*np.var(mu-h,ddof=1)+np.mean(mu*(1-mu)))/b
                budgets[b][method]={'design_RMSE':float(np.sqrt(var))}
        results[d]={'test_prompts':N,'fixed_panel_truth':float(mu.mean()),'minimax_without_target_audit':float(matrix[:,-1].mean()),'budgets':budgets}
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','source','audit','forecasts','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();check_inputs(a.data)
    rows=[json.loads(l) for l in a.source.read_text().splitlines()]
    forecasts=json.loads(a.forecasts.read_text())['cohorts'];held=json.loads(a.audit.read_text())
    out={'worker_partitions':worker_sensitivity(a.data),'probability_sample_audit':audit_budget(rows,held,forecasts)}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
