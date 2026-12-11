"""Grade the precomputed release forecasts on separate worker ballots."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from estimation import margin_statistics, panel_draws
from forecast import split
from prepare import binary_benchmarks, check_inputs
from retention_forecast import rule
from panel_size import split_hash


def realized_batches(records, audit, replicates=2000):
    """One panel, independent release coin and one reserved ballot for each comparison."""
    accept,score=rule(5)
    sizes=Counter(r['group'] for r in records)
    total=np.zeros(replicates)
    predicted=np.zeros(replicates)
    observed=np.zeros(replicates)
    rng=np.random.default_rng(284107)
    for r in sorted(records,key=lambda row:row['item']):
        panel=rng.choice(6,size=replicates,p=panel_draws(*r['source'],5))
        j=np.minimum(panel,5-panel)
        included=rng.random(replicates)<accept[j]
        held_n,held_yes=audit[r['item']]
        supports=(rng.random(replicates)<held_yes/held_n)==(panel>2)
        weight=1/(len(sizes)*sizes[r['group']])
        total+=weight*included
        predicted+=weight*included*score[j]
        observed+=weight*included*supports
    good=total>0
    error=(predicted[good]-observed[good])/total[good]
    return {'replicates':replicates,'nonempty':int(good.sum()),
            'signed_error_conditional_archive_percentiles':np.quantile(error,[.025,.975]).tolist(),
            'median_realized_coverage':float(np.median(total)),
            'scope':'Conditional on archived items and voter pools. Items independently draw an auditor from the reserved pool.'}


def cohort(records, audit, forecast):
    a, score = rule(5)
    prompts = defaultdict(list)
    for r in records:
        h, y = margin_statistics(r['source'],5,audit[r['item']])
        prompts[r['group']].append([h@a, h@(a*score), y@a, y.sum()])
    x = np.stack([np.mean(prompts[g],axis=0) for g in sorted(prompts)])
    def metrics(values):
        d, predicted, observed, raw = values.T
        return np.stack([d,predicted/d,observed/d,(predicted-observed)/d,raw,observed/d-raw],axis=-1)
    point = metrics(x.mean(axis=0))
    if not np.allclose(point[:2],[forecast['coverage'],forecast['forecast']]) or len(prompts)!=forecast['prompts'] or len(records)!=forecast['pairs']:
        raise ValueError("Released predictions differ from sealed source-only inputs")
    rng = np.random.default_rng(493702)
    intervals = np.quantile(metrics(x[rng.integers(len(x),size=(3000,len(x)))].mean(axis=1)), [.025,.975],axis=0)
    names = ('coverage','forecast','observed','signed_error','uniform_thinning_observed','gain_vs_uniform_thinning')
    return {**forecast, 'point':dict(zip(names,point.tolist())),
            'prompt_95pct':dict(zip(names,intervals.T.tolist())) if len(x)>1 else None,
            'single_panel_coin_auditor':realized_batches(records,audit)}


def crossed(rows):
    """Fix source workers, reweight target workers and prompts in the retained-set ratio."""
    a, sc = rule(5)
    workers = sorted({w for _,_,vs in rows for w in vs})
    wid = {w:i for i,w in enumerate(workers)}
    groups = sorted({g for g,_,_ in rows})
    gix = {g:i for i,g in enumerate(groups)}
    ri,ci,votes,idx = [],[],[],[]
    mass, prediction, base, slope = [],[],[],[]
    k = np.arange(6)
    minority = np.minimum(k,5-k)
    for i,(g,source,vs) in enumerate(rows):
        idx.append(gix[g])
        pa = panel_draws(*source,5)*a[minority]
        mass.append(pa.sum())
        prediction.append(pa@sc[minority])
        base.append(pa[:3].sum())
        slope.append(pa[3:].sum()-pa[:3].sum())
        for w,v in vs.items():
            ri.append(i);ci.append(wid[w]);votes.append(v)
    shape=(len(rows),len(workers))
    y=csr_matrix((votes,(ri,ci)),shape=shape)
    count=csr_matrix((np.ones(len(ri)),(ri,ci)),shape=shape)
    group=csr_matrix((1/np.bincount(idx)[idx],(idx,range(len(idx)))),shape=(len(groups),len(rows)))
    base=np.array(base)[:,None];slope=np.array(slope)[:,None]
    mass=group@np.array(mass)[:,None];prediction=group@np.array(prediction)[:,None]
    def error(ww,pw):
        agreement=group@(base+slope*(y@ww)/(count@ww))
        return (pw*(prediction-agreement)).sum(axis=0)/(pw*mass).sum(axis=0)
    rng=np.random.default_rng(973511)
    result=[]
    for _ in range(30):
        result.extend(error(rng.exponential(size=(len(workers),100)),rng.exponential(size=(len(groups),100))))
    return {'target_workers':len(workers),'signed_error':float(error(np.ones((len(workers),1)),np.ones((len(groups),1)))[0]),
            'crossed_prompt_target_worker_95pct':np.quantile(result,[.025,.975]).tolist()}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','audit','forecasts','data','out'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    forecasts=json.loads(args.forecasts.read_text())
    audits=json.loads(args.audit.read_text())
    blocks=defaultdict(list)
    for line in args.source.read_text().splitlines():
        r=json.loads(line)
        key=f"{r['dataset']}/{r['mode']}/fold{split(r['group'])}"
        if key in forecasts and r['source'][0]>=5:blocks[key].append(r)
    result={key:cohort(blocks[key],audits,f) for key,f in forecasts.items()}
    check_inputs(args.data)
    reddit=defaultdict(list)
    for dataset,g,_,vs in binary_benchmarks(args.data):
        if dataset!='Reddit':continue
        source=[v for w,v in vs.items() if split_hash('reserved-worker:'+w)%3!=0]
        held={w:v for w,v in vs.items() if split_hash('reserved-worker:'+w)%3==0}
        if len(source)>=5 and held:reddit[split(g)].append((g,(len(source),sum(source)),held))
    for fold,rows in reddit.items():
        r=result[f'Reddit/reserved/fold{fold}']
        r['worker_sensitivity']=crossed(rows)
        if not np.isclose(r['point']['signed_error'],r['worker_sensitivity']['signed_error']):
            raise ValueError("Worker-level replay disagrees with the audit counts")
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
