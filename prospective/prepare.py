"""Generate blinded acquisition tasks and fixed individual predictions for the natural publication study."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'confirmation'))
from disclosure import scores,table_for_item
from disclosure_examples import coval_examples
from panel_size import COVAL_SHA
from panel_checks import load_rows
from score_judge import digest


def fit_text(cv,margin):
    terms=[]
    counts=collections.Counter(r['group'] for r in cv if r['id'] in margin)
    for r in cv:
        if r['id'] not in margin:continue
        for sign,_,c,_,_,n,y in table_for_item(list(r['raters'].values()),None):
            terms.append([sign*margin[r['id']],c,n/counts[r['group']],y/counts[r['group']]])
    x,k,n,y=np.array(terms).T
    scale=max(np.std(x),1e-8)
    knots=np.quantile(x/scale,[.15,.35,.65,.85])
    def design(raw,count,use_count):
        z=np.atleast_1d(raw)/scale
        features=[np.ones_like(z),z,*[np.maximum(z-t,0) for t in knots]]
        if use_count:features.extend([np.atleast_1d(count)==4,np.atleast_1d(count)==5])
        return np.column_stack(features)
    params=[]
    for use in [False,True]:
        X=design(x,k,use)
        def loss(a):
            v=X@a; b=a.copy();b[0]=0
            return (np.dot(n,np.logaddexp(0,v))-np.dot(y,v)+.5*b@b,
                    X.T@(n*expit(v)-y)+b)
        opt=minimize(loss,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,
                     options={'maxiter':500,'ftol':1e-12})
        if not opt.success:raise RuntimeError(opt.message)
        params.append(opt.x)
    def predict(x,k):return [float(expit((design(x,k,use)@params[int(use)])[0])) for use in [False,True]]
    return predict


def build(hs,coval,score_dir,out):
    if hashlib.sha256(coval.read_bytes()).hexdigest()!=COVAL_SHA:raise ValueError('Unexpected CoVal file')
    cv=[r for r in coval_examples(coval) if int(r['group'][:16],16)%2==0]
    calibrators={}; hscore={}
    for name in ('sky','7B'):
        calibrators[name]=fit_text(cv,scores(score_dir/('coval-'+name+'.jsonl.gz')))
        hscore[name]=scores(score_dir/('helpsteer-'+name+'.jsonl.gz'))
    methods=json.loads((ROOT/'results'/'sealed_forecasts.json').read_text())['cohorts']['CoVal/all/5']['weights']
    strata=collections.defaultdict(list)
    for r in load_rows('preference',hs):
        raw=[e['strength'] for e in r['all_preferences_unprocessed']]
        kept=[e['strength'] for e in r['three_most_similar_preferences']]
        gid=digest(r['prompt'])
        if len(raw)!=5 or 0 in raw or len(kept)!=3 or min(kept)<=0<=max(kept) or any(gid not in v for v in hscore.values()):continue
        sign=1 if min(kept)>0 else -1
        count=sum(x*sign>0 for x in raw)
        strata[count].append((digest('blind-population-v1'+gid),r,gid,sign))
    admin={};tasks=[]
    for count in (3,4,5):
        if len(strata[count])<120:raise ValueError('Not enough eligible records')
        for rank,r,gid,sign in sorted(strata[count],key=lambda z:z[0])[:120]:
            if gid in admin:raise ValueError('Duplicate prompt')
            forecasts={k:methods[k][5-count] for k in ['CoVal_constant','CoVal_unanimity_bit','CoVal_count']}
            forecasts['vote_share']=count/5
            for name in calibrators:
                forecasts[name],forecasts[name+'_counts']=calibrators[name](sign*hscore[name][gid],count)
            admin[gid]=dict(count=count,weight=len(strata[count])/120,
                            forecasts=forecasts,assignments={})
            for order in [0,1]:
                task=digest('task-v1'+rank+str(order))[:22]
                admin[gid]['assignments'][task]=('B' if (sign>0)==(order==0) else 'A')
                tasks.append(dict(task_id=task,prompt=r['prompt'],
                    answer_A=r['response_'+str(1+order)],answer_B=r['response_'+str(2-order)]))
    if len({x['task_id'] for x in tasks})!=len(tasks):raise ValueError('Task ID collision')
    out.mkdir(exist_ok=False,parents=True)
    (out/'admin.json').write_text(json.dumps(admin,sort_keys=True))
    (out/'tasks.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sorted(tasks,key=lambda t:t['task_id'])))
    print(json.dumps({'frame':{k:len(v) for k,v in strata.items()},'distinct_prompts':len(admin),'tasks':len(tasks),
       'admin_sha256':hashlib.sha256((out/'admin.json').read_bytes()).hexdigest(),
       'tasks_sha256':hashlib.sha256((out/'tasks.jsonl').read_bytes()).hexdigest()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['helpsteer','coval','scores','out']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();build(a.helpsteer,a.coval,a.scores,a.out)
