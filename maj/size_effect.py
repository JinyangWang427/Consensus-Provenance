"""Post hoc diagnostic: when does removing bias pay for its variance?
Run from the repo root with python3 -m maj.size_effect [--cache PATH --offline].
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from . import price_transfer as pt, screen
from .price_checks import inputs, target
from .evaluate import ROOT

SIZES=(1,10,25,50,64,100,150,250,500,1000,2000,4000,6000)

def measure(g,y,t):
    k=g.shape[1]
    stats=[]
    for votes,grades,cost in zip(g,y,t,strict=True):
        p=screen.design(votes,grades,cost,k//2,'combined')
        assert abs(float(p.target)-target(votes.tolist(),grades.tolist()))<1e-12
        q=1-p.early
        assert q or not p.bias
        uplift=p.bias**2/q if q else 0
        stats.append((p.target,q,p.bias,p.risk,uplift,p.tokens,sum(cost)))
    return np.array(stats,dtype=float)

def analyze(rows):
    n=len(rows)
    Y,q,b,R,u,t,T=rows.T
    pair=(b.sum()**2-b@b)/(n*(n-1))
    # Expected MSE over s-subsets is (Rbar + (s-1)*pair)/s for raw scoring.
    def subset(s):
        raw=(R.mean()+(s-1)*pair)/s
        cor=(R+u).mean()/s
        # Independent derivation via the finite population variance of mean bias.
        check=(R-b*b).mean()/s + b.mean()**2 + b.var(ddof=1)*(1/s-1/n)
        assert abs(raw-check)<1e-14
        return dict(raw=100*np.sqrt(raw),corrected=100*np.sqrt(cor))
    return dict(n=n,target_pct=100*Y.mean(),saving_pct=100*(1-t.sum()/T.sum()),
        bias_pp=100*b.mean(),mean_R=R.mean(),mean_penalty=u.mean(),pair=pair,
        crossover=float(1+u.mean()/pair) if pair>0 else None,
        never_complete=int(np.count_nonzero(q==0)),completion_pct=100*q.mean(),
        subsets={s:subset(s) for s in SIZES if s<=n})

def run(args):
    loc,files=pt.paths(args)
    ids,split=pt.indices(loc)
    ref=json.loads((ROOT/'results/maj/price_transfer.json').read_text())
    assert files==ref['files'] and split==ref['split']
    out=dict(scope='Post hoc uniform subsets from 6000 held-out PRICE prompts per model and slot block. '
        'Risk to the FULL SCORE ON THE SUBSET. Checkpoint K/2. Shared prompts. Costs use total tokens.',
        split=split,models={})
    for model in pt.MODELS:
        g,y,t,_=inputs(loc[model],ids[pt.CAL:])
        rec=out['models'][model]={}
        for start in (0,32):
            for k in (16,24,32):
                sl=slice(start,start+k)
                rows=measure(g[:,sl],y[:,sl],t[:,sl])
                obj=rec[f'{start}_{k}']=analyze(rows)
                if k==32:
                    blocks=[]
                    for j,A in enumerate(rows.reshape(-1,pt.SIZE,7)):
                        refrow=ref['models'][model]['blocks']['original'+str(start)]['cells'][j]
                        full,q,b,R,u,paid,tot=A.T
                        raw=100*np.sqrt(((R-b*b).sum()+b.sum()**2)/pt.SIZE**2)
                        cor=100*np.sqrt((R+u).sum()/pt.SIZE**2)
                        saving=100*(1-paid.sum()/tot.sum())
                        base=refrow['methods']['combined']
                        np.testing.assert_allclose([full.mean()*100,tot.sum(),saving,cor],
                           [refrow['target_pct'],refrow['full_tokens'],base['saving_pct'],base['rmse_pp']],
                           rtol=0,atol=1.e-9)
                        blocks.append(dict(raw=raw,corrected=cor,saving_pct=saving,
                            bias_pp=100*b.mean(),variance_cost_pp2=1.e4*(u+b*b).sum()/pt.SIZE**2))
                    obj['blocks']=blocks
                print(model,start,k,obj['crossover'],obj['subsets'][500],obj['saving_pct'],flush=True)
    groups=np.array([[row['raw']**2,row['corrected']**2] for records in out['models'].values()
        for rec in records.values() if 'blocks' in rec for row in rec['blocks']]).reshape(4,12,2)
    draws=np.random.default_rng(18291).integers(0,12,size=(10000,12))
    rmse=np.sqrt(groups.mean(0)[draws].mean(axis=1))
    pairs=np.sqrt(groups.mean((0,1)))
    out['paired']=dict(raw=pairs[0],corrected=pairs[1],reduction=pairs[0]-pairs[1],
        lower=int((groups[...,0]>groups[...,1]).sum()),
        bootstrap_95=np.quantile(rmse[:,0]-rmse[:,1],[.025,.975]).tolist(),
        unit='12 groups, keeping both models and both repeats together, 10000 draws, seed 18291')
    print(out['paired'])
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/size_effect.json')
    run(p.parse_args())
