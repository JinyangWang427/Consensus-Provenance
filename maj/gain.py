"""Unbiased MSE difference from *observed* raw and corrected scores.
Diagnostic only. Picking a score using its own estimated risk changes its bias.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from itertools import product
from math import prod
import json
import numpy as np
from . import price_transfer as pt, holdout
from .price_checks import inputs
from .size_effect import measure, ROOT

D=ROOT/'results/maj'
SEED=613005
REPS=4096

def estimate(difference):
    """Input is a vector of observed changes in prompt scores. Unit is score squared."""
    d=np.asarray(difference,dtype=float)
    if not d.ndim or not d.shape[-1] or not np.isfinite(d).all():
        raise ValueError('Expected at least one finite difference on the final axis')
    return (d.sum(axis=-1)**2-2*(d*d).sum(axis=-1))/d.shape[-1]**2

def check():
    # Direct independent enumeration with positive, negative and impossible completion.
    cases=[[(.2,1,1),(.5,0,0),(.3,1,8/3)],[(.4,1,1),(.6,0,-2/3)],[(1.,0,0)]]
    observed=target=0.
    for events in product(*cases):
        probs,raw,cor=np.array(events).T
        wt=prod(probs)
        observed+=wt*estimate(raw-cor)
        target+=wt*((raw.mean()-1/3)**2-(cor.mean()-1/3)**2)
    assert abs(observed-target)<1.e-14
    return observed

def replay(mat,rng,raw,corrected):
    _,q,b,r,u,*_=mat.T
    n=len(q)
    truth=(raw**2-corrected**2)
    direct=(b.sum()**2-b@b-u.sum())*1e4/n**2
    assert abs(truth-direct)<1.e-10
    # Terminal distribution is known in replay. Only completed paths with nonzero
    # residual contribute a change. The other differences are identically zero.
    nz=(b!=0)
    assert (q[nz]>0).all()
    delta=(rng.random((REPS,nz.sum()))<q[nz])*(b[nz]/q[nz])
    # Keep zero observations in the denominator.
    if nz.any():
        est=1.e4*estimate(delta)*(nz.sum()/n)**2
    else:
        est=np.zeros(REPS)
    se=est.std(ddof=1)/np.sqrt(REPS)
    assert abs(est.mean()-direct)<7*se+1.e-10
    return dict(delta_mse_pp2=truth,mean_estimated_pp2=est.mean(),mc_se_pp2=se,
       predict_gain=float((est>1.e-12).mean()),predict_loss=float((est< -1.e-12).mean()),
       predict_tie=float((abs(est)<=1.e-12).mean()),sd_pp2=est.std(ddof=1))

def main(args):
    rng=np.random.default_rng(SEED)
    report=dict(seed=SEED,draws_per_condition=REPS,enumerated=check(),sources={},
        scope='Exploratory diagnostic of expected raw minus corrected MSE. Values in squared percentage points. '
        'Repeated draws of terminal events, conditional on the same fixed pools. No adaptive score selection.')
    for name in ('price','lite','trace'):
        cells=[]
        if name=='price':
            loc,_=pt.paths(args)
            ids,_=pt.indices(loc)
            ref=json.loads((D/'size_effect.json').read_text())
            for model in pt.MODELS:
                g,y,t,_=inputs(loc[model],ids[pt.CAL:])
                for start in (0,32):
                    sl=slice(start,start+32)
                    m=measure(g[:,sl],y[:,sl],t[:,sl])
                    for a,c in zip(m.reshape(-1,500,7),ref['models'][model][f'{start}_32']['blocks'],strict=True):
                        cells.append(replay(a,rng,c['raw'],c['corrected']))
        else:
            args.source=name
            lite=name=='lite'
            parse=holdout.option_parser(args) if lite else None
            size=500 if lite else 30
            ref=json.loads((D/f'holdout_{name}.json').read_text())['conditions']['published']
            for (model,task),paths in holdout.source_files(args):
                bank,_,_=holdout.read(paths,task,model,parse)
                ids=sorted(bank,key=(lambda x:sha256(x.encode()).hexdigest()) if lite else int)
                for start in (0,32):
                    for i in range(0,len(ids)//size*size,size):
                        c=ref[len(cells)]
                        assert (c['model'],c['task'],c['start'],c['group'])==(model,task,start,i//size)
                        a=np.array([[x[0] for x in bank[j][start:start+32]] for j in ids[i:i+size]])
                        m=measure(*a.transpose(2,0,1))
                        cells.append(replay(m,rng,c['methods']['raw']['rmse_pp'],c['methods']['combined']['rmse_pp']))
        true=np.array([c['delta_mse_pp2'] for c in cells])
        win=np.array([c['predict_gain'] for c in cells])
        lose=np.array([c['predict_loss'] for c in cells])
        agg=dict(conditions=len(cells),truth_pp2=true.mean(),
            estimated_pp2=float(np.mean([c['mean_estimated_pp2'] for c in cells])),
            mean_within_sd_pp2=float(np.mean([c['sd_pp2'] for c in cells])),
            mean_mc_se_pp2=np.linalg.norm([c['mc_se_pp2'] for c in cells])/len(cells),
            correct_sign=float(np.mean(np.where(true>0,win,lose))),
            abstain=float(1.-(win+lose).mean()),positive_truth=int((true>0).sum()),
            majority_sign_accuracy=max(float((true>0).mean()),float((true<0).mean())))
        print(name,agg,flush=True)
        report['sources'][name]=dict(summary=agg,cells=cells)
    args.out.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--out',type=Path,default=D/'gain.json')
    main(p.parse_args())
