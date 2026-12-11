"""Grade fixed text judges on the five-rater release, with a source-only sealing mode."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from estimation import panel_draws
from reddit_evaluate import read_scores
from retention_forecast import rule

MODELS = ('qwen', 'sky')
METHODS = ('majority', 'raw_fraction', 'hidden_ballot')


@dataclass
class Item:
    prompt: str
    key: str
    coverage: float
    choices: np.ndarray
    grades: np.ndarray


def source_item(row, margins):
    """Three integrated grade numerators for each judge, before conditioning on retention."""
    accept, decoder = rule(5)
    count = np.arange(6)
    j = np.minimum(count, 5-count)
    mass = panel_draws(*row['source'], 5) * accept[j]
    choices = (1 + np.sign(margins))/2
    match = np.where(count >= 3, choices[:,None], 1-choices[:,None])
    def grade(fraction):
        return (1 - match + (2*match-1)*fraction) @ mass
    grades = np.stack([grade(1.), grade(1-j/5), grade(decoder[j])], axis=1)
    return Item(row['group'], row['item'], float(mass.sum()), choices, grades)


def collect(source, score_dir):
    scores = {}
    for fold, prefix in [(0, 'reddit-fold0-'), (1, 'reddit-')]:
        scores[fold] = [read_scores(score_dir/(prefix+name+'.jsonl.gz')) for name in MODELS]
    folds = defaultdict(list)
    eligible = Counter()
    for line in source.read_text().splitlines():
        r = json.loads(line)
        if r.keys() != {'item','group','dataset','mode','source'} or r['mode']=='all':
            raise ValueError('Only unpooled, source-only records are accepted')
        if r['dataset']!='Reddit' or r['mode']!='reserved' or r['source'][0]<5:
            continue
        fold = int(r['group'][:16],16)%2
        eligible[fold] += 1
        if all(r['item'] in per_model for per_model in scores[fold]):
            margins=np.array([per_model[r['item']] for per_model in scores[fold]])
            if not np.isfinite(margins).all():
                raise ValueError('Non-finite text score')
            folds[fold].append(source_item(r,margins))
    return folds, eligible


def prompt_rows(items, audit=None):
    grouped = defaultdict(list)
    for item in items:
        cols = [item.coverage,*item.grades.ravel()]
        if audit is not None:
            n,b = audit[item.key]
            if not 0 <= b <= n or n <= 0:
                raise ValueError('Invalid reserved ballot count')
            agreement = 1-item.choices + (2*item.choices-1)*b/n
            cols.extend(item.coverage*agreement)
        grouped[item.prompt].append(cols)
    return np.stack([np.mean(grouped[g],axis=0) for g in sorted(grouped)])


def seal(folds, eligible):
    out={}
    for k,items in sorted(folds.items()):
        rows=prompt_rows(items)
        avg=rows.mean(0)
        out[str(k)]={'eligible':eligible[k],'matched':len(items),'prompts':len(rows),'coverage':avg[0],
                     'grades':{name:dict(zip(METHODS,avg[1+3*i:4+3*i]/avg[0])) for i,name in enumerate(MODELS)}}
    return out


def metrics(avg):
    """Works for a point estimate or many resampled prompt distributions."""
    vs=avg[...,1:]/avg[...,0,None]
    out={}
    for i,m in enumerate(MODELS):
        reference=vs[...,6+i]
        out[m+'_reserved']=reference
        errors=[]
        for j,name in enumerate(METHODS):
            grade=vs[...,3*i+j]
            errors.append(grade-reference)
            out[m+'_'+name]=grade
            out[m+'_'+name+'_error']=errors[-1]
        for j,name in enumerate(METHODS[:2]):
            out[m+'_abs_error_reduction_over_'+name]=abs(errors[j])-abs(errors[2])
    for j,name in enumerate(METHODS):
        out['qwen_minus_sky_'+name]=vs[...,j]-vs[...,3+j]
    out['qwen_minus_sky_reserved']=vs[...,6]-vs[...,7]
    return out


def evaluate(folds, held):
    out={}
    for fold,items in sorted(folds.items()):
        rows=prompt_rows(items,held)
        point=metrics(rows.mean(0))
        rng=np.random.default_rng(685313+fold)
        sample=rows[rng.integers(len(rows),size=(3000,len(rows)))].mean(axis=1)
        boot=metrics(sample)
        out[str(fold)]={name:{'estimate':float(v),'prompt_95pct':np.quantile(boot[name],[.025,.975]).tolist()}
                        for name,v in point.items()}
    return out


def crossed_intervals(items, ballots, reference):
    from scipy.sparse import csr_matrix

    workers=sorted({w for item in items for w in ballots[item.key]})
    prompts=sorted({item.prompt for item in items})
    wi={w:i for i,w in enumerate(workers)}
    gi={g:i for i,g in enumerate(prompts)}
    gids=np.array([gi[item.prompt] for item in items])
    group=csr_matrix((1/np.bincount(gids)[gids],(gids,np.arange(len(items)))),
                     shape=(len(prompts),len(items)))
    iids,wids,values=[],[],[]
    for i,item in enumerate(items):
        for w,v in ballots[item.key].items():
            iids.append(i);wids.append(wi[w]);values.append(v)
    shape=(len(items),len(workers))
    yes=csr_matrix((values,(iids,wids)),shape=shape)
    count=csr_matrix((np.ones(len(wids)),(iids,wids)),shape=shape)
    choices=np.stack([item.choices for item in items])
    mass=np.array([item.coverage for item in items])[:,None]
    source=group@np.stack([np.r_[item.coverage,item.grades.ravel()] for item in items])

    def batch(ww,pw):
        b=(yes@ww)/(count@ww)
        target=[]
        for model in range(len(MODELS)):
            c=choices[:,model,None]
            target.append(np.sum(pw*(group@(mass*(1-c+(2*c-1)*b))),axis=0))
        return metrics(np.column_stack([pw.T@source,*target]))

    point=batch(np.ones((len(workers),1)),np.ones((len(prompts),1)))
    for name,value in point.items():
        if not np.isclose(value[0],reference[name]['estimate']):
            raise ValueError('Worker records disagree with pooled reserved totals')
    rng=np.random.default_rng(539711)
    estimates=defaultdict(list)
    for _ in range(30):
        vals=batch(rng.exponential(size=(len(workers),100)),rng.exponential(size=(len(prompts),100)))
        for name,v in vals.items():estimates[name].extend(v)
    return len(workers), {name:np.quantile(v,[.025,.975]).tolist() for name,v in estimates.items()}


def attach_worker_sensitivity(result,folds,data):
    from prepare import binary_benchmarks,check_inputs,digest,split_hash

    check_inputs(data)
    lookup={}
    needed={item.key for items in folds.values() for item in items}
    for ds,_,key,votes in binary_benchmarks(data):
        if ds=='Reddit':
            uid=digest('Reddit'+chr(0)+'reserved'+chr(0)+key)
            if uid in needed:lookup[uid]={w:v for w,v in votes.items() if split_hash('reserved-worker:'+w)%3==0}
    if set(lookup)!=needed:raise ValueError('Missing individual reserved votes')
    for fold,items in folds.items():
        summary=result[str(fold)]
        nworkers,intervals=crossed_intervals(items,lookup,summary)
        for name,ci in intervals.items():summary[name]['crossed_worker_prompt_95pct']=ci
        summary['target_workers']=nworkers


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('seal','audit'))
    for k in ('source','scores','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--audit',type=Path)
    p.add_argument('--sealed',type=Path)
    p.add_argument('--worker-data',type=Path)
    a=p.parse_args()
    folds,eligible=collect(a.source,a.scores)
    forecast=seal(folds,eligible)
    if a.stage=='seal':
        if a.audit or a.sealed or a.worker_data:p.error('The forecaster takes source data and text scores only')
        result=forecast
    else:
        if not a.audit or not a.sealed or not a.worker_data:p.error('Evaluation requires forecasts, reserved totals and worker records')
        if json.loads(a.sealed.read_text())!=forecast:raise ValueError('Sealed forecast does not match')
        result=evaluate(folds,json.loads(a.audit.read_text()))
        attach_worker_sensitivity(result,folds,a.worker_data)
    a.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
