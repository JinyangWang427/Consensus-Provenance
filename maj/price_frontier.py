"""Hindsight stress test of the fixed (uncalibrated) combined screen.

Give the comparator each test panel's exact error curve and allow a mixture of
two raw stopping rules. A different coin is drawn for each prompt. Compare
also the same combined rule with its correction removed at identical cost.
"""
from argparse import ArgumentParser
from itertools import combinations
import json
from math import sqrt
from pathlib import Path

import numpy as np

from . import price_transfer as price, score, screen
from .evaluate import ROOT
from .open_baseline import Engine
from .price_checks import inputs

NAMES=('full','f2r')+tuple(f'asc{i}' for i in range(80,100))


def validate_thresholds(engine):
    count=0
    for level in range(80,100):
        rule=engine.asc.AC(max_gens=32,
            stop_criteria=engine.asc.BetaStoppingCriteria(conf_thresh=level/100))
        for a in range(1,33):
            for b in range(min(a,32-a)+1):
                tokens=['A']*a+['B']*b
                native=rule.should_stop(tokens,return_dict=True)
                assert bool(native['stop'])==score.trigger('asc'+str(level),a,b)
                count+=1
    return count


def optimize(names,b,r,c,t,limit):
    """MSE(x) in score fractions is x'Qx + d'x, including random arm assignment."""
    n=len(t)
    mu=b.mean(0)
    q=np.outer(mu,mu)-(b.T@b)/(n*n)
    d=r.sum(0)/(n*n)
    saved=100*(1-c.sum(0)/t.sum())
    loss=np.diag(q)+d
    assert saved[0]==loss[0]==0.
    budget=(limit/100)**2
    feasible=loss<=budget+1.e-16
    fixed=int(np.argmax(np.where(feasible,saved,-1)))
    best,i,j,w=saved[fixed],fixed,fixed,1.
    for l,h in combinations(range(len(names)),2):
        if max(saved[l],saved[h])<=best:
            continue
        # Candidate optima are endpoints or real roots of the quadratic.
        a=q[l,l]+q[h,h]-2*q[l,h]
        u=2*(q[l,h]-q[h,h])+d[l]-d[h]
        v=loss[h]-budget
        for root in np.roots([a,u,v]):
            if not np.isreal(root) or not 0<root.real<1:
                continue
            f=float(root.real)
            z=f*saved[l]+(1-f)*saved[h]
            if z>best:
                best,i,j,w=z,l,h,f
    bx=b[:,i]*w+b[:,j]*(1-w)
    rx=r[:,i]*w+r[:,j]*(1-w)
    rmse=100*sqrt(max(0,bx.mean()**2+np.sum(rx-bx**2)/(n*n)))
    assert rmse<=limit+1.e-8 and best>=saved[fixed]
    return dict(saving_pct=float(best),rmse_pp=rmse,arms=[names[i],names[j]],first_weight=w,
                best_single=names[fixed],single_saving_pct=float(saved[fixed]))


def evaluate(rows,reference):
    n=len(rows[0])
    assert n==500
    t=rows[2].sum(1)
    b,r,c=np.zeros((3,n,len(NAMES)))
    c[:,0]=t
    for j,key in enumerate(NAMES[1:],1):
        for i,item in enumerate(zip(*rows)):
            p=score.panel(*item,key)
            b[i,j],r[i,j],c[i,j]=p.bias,p.risk,p.tokens
        if key in reference:
            assert abs(100*(1-c[:,j].sum()/t.sum())-reference[key]['saving_pct'])<1.e-9
            check=100*sqrt(b[:,j].mean()**2+(r[:,j]-b[:,j]**2).sum()/n**2)
            assert abs(check-reference[key]['rmse_pp'])<1.e-9
    raw=[screen.design(*item,16,'combined') for item in zip(*rows)]
    bias,risk=np.array([(z.bias,z.risk) for z in raw],float).T
    cf=reference['combined']
    assert abs(100*(1-sum(float(z.tokens) for z in raw)/t.sum())-cf['saving_pct'])<1.e-8
    raw_err=100*sqrt(bias.mean()**2+(risk-bias**2).sum()/n**2)
    return dict(combined=cf,uncorrected_rmse_pp=raw_err,uncorrected_bias_pp=float(100*bias.mean()),
                matched=optimize(NAMES,b,r,c,t,cf['rmse_pp']),
                half=optimize(NAMES,b,r,c,t,.5))


def summarize(cells):
    rows=list(cells)
    values=np.array([[x['combined']['saving_pct'],x['combined']['rmse_pp'],
                      x['uncorrected_rmse_pp'],x['matched']['saving_pct'],x['half']['saving_pct']]
                     for x in rows])
    s,err,raw,m,h=values.T
    return dict(blocks=len(rows),mean_saving_pct=float(s.mean()),
                rms_pp=float(np.sqrt((err**2).mean())),raw_rms_pp=float(np.sqrt((raw**2).mean())),
                raw_passed=int(np.sum((raw<=.5)&(s>=25))),
                correction_lower_rmse=int(np.sum(err<raw)),
                matched_gain_pp=float(np.mean(s-m)),matched_cheaper=int(np.sum(s>m+1.e-8)),
                half_gain_pp=float(np.mean(s-h)),half_cheaper=int(np.sum(s>h+1.e-8)))


def run(args):
    reference=json.loads(args.reference.read_text())
    loc,_=price.paths(args)
    ids,split=price.indices(loc)
    assert split==reference['split']
    engine=Engine(args.data,args.cache,args.offline)
    out=dict(threshold_checks=validate_thresholds(engine),scope='Post hoc PRICE. Holdout oracle among '
             'two-arm raw ASC80..99 integer percent, F2R, full. Each prompt has an independent coin. '
             'No claim of global optimality. Fixed combined has no calibration cost.',models={})
    all_rows=[]
    for model in price.MODELS:
        g,y,t,_=inputs(loc[model],ids[price.CAL:])
        obj=out['models'][model]=dict(cells=[])
        for offset in (0,32):
            blocks=reference['models'][model]['blocks']['original'+str(offset)]['cells']
            for index,cell in enumerate(blocks):
                rows=[x[index*500:index*500+500,offset:offset+32] for x in (g,y,t)]
                row=evaluate(rows,cell['methods'])
                obj['cells'].append(dict(start=offset,index=index,**row))
                print(model,offset,index,round(row['combined']['saving_pct']-row['matched']['saving_pct'],2),flush=True)
        obj['summary']=summarize(obj['cells'])
        all_rows.extend(obj['cells'])
    out['summary']=summarize(all_rows)
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=ROOT/'results/maj/price_transfer.json')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--cache',type=Path)
    p.add_argument('--data',type=Path,default=price.data.DEFAULT)
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/price_frontier.json')
    args=p.parse_args()
    res=run(args)
    print(res['summary'])
    args.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
