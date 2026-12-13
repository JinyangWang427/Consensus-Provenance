"""Conditional error tails and variation between archived 32-slot blocks.

This is a post hoc diagnostic. It makes no claim about model ranking or
confidence coverage for independently generated completions.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from . import price_transfer as pt, score, screen
from .evaluate import ROOT
from .price_checks import inputs

TRIALS, SEED=10000, 351720
METHODS=('combined','asc90')


def draw(g,y,c,method,ref,rng):
    ps=[screen.design(*z,16,'combined') if method=='combined' else score.panel(*z,method)
        for z in zip(g,y,c)]
    truth,early,one,done=np.array([[p.target,p.early,p.bias+p.early*p.target,
        p.complete(0) if method=='combined' else p.target] for p in ps],float).T
    error=np.zeros(TRIALS)
    # Roll the terminal distribution, avoiding any ordering approximation.
    mask=(early>0)&((truth>0)|(one>0))
    for lo in range(0,TRIALS,500):
        u=rng.random((500,int(mask.sum())))
        z=np.where(u<early[mask],(u<one[mask]).astype(float),done[mask])
        error[lo:lo+500]=100*(z-truth[mask]).mean(axis=1)*mask.mean() if mask.any() else 0.
    exact=ref['methods'][method]
    b=exact['bias_pp']
    v=max(0,exact['rmse_pp']**2-b*b)
    assert abs(100*truth.mean()-ref['target_pct'])<1.e-10
    assert abs(error.mean()-b)<7*np.sqrt(v/TRIALS)+1.e-10
    mse=error**2
    assert abs(mse.mean()-exact['rmse_pp']**2)<8*mse.std()/np.sqrt(TRIALS)+1.e-8
    return error


def summary(errors):
    a=abs(np.array(errors))
    return dict(rms_pp=float(np.sqrt((a**2).mean())),
                exceed_half=float(np.mean(a>.5+1.e-10)),exceed_one=float(np.mean(a>1.+1.e-10)),
                abs_p95_pp=float(np.quantile(a,.95)),abs_p99_pp=float(np.quantile(a,.99)))


def main(args):
    ref=json.loads(args.reference.read_text())
    loc,_=pt.paths(args)
    ids,split=pt.indices(loc)
    assert split==ref['split']
    rng=np.random.default_rng(SEED)
    out=dict(seed=SEED,trials=TRIALS,scope='Post hoc. Simulated terminal events given the archived '
             'panels and independent prompt orders. Equal-weight cells. No resampling of prompts or training.',
             models={})
    combined={k:[] for k in METHODS}
    for model in pt.MODELS:
        g,y,c,_=inputs(loc[model],ids[pt.CAL:])
        blocks=ref['models'][model]['blocks']
        result=out['models'][model]=dict(cells=[],summary={})
        gaps=[abs(a['target_pct']-b['target_pct']) for a,b in zip(
            blocks['original0']['cells'],blocks['original32']['cells'],strict=True)]
        result['full_repeat_abs_gap_pp']=gaps
        errors={k:[] for k in METHODS}
        for start in (0,32):
            for j,item in enumerate(blocks['original'+str(start)]['cells']):
                row=dict(start=start,group=j)
                for key in METHODS:
                    e=draw(*(a[j*500:j*500+500,start:start+32] for a in (g,y,c)),key,item,rng)
                    row[key]=summary(e)
                    errors[key].append(e)
                    combined[key].append(e)
                result['cells'].append(row)
        result['summary']={k:summary(e) for k,e in errors.items()}
    out['summary']={k:summary(e) for k,e in combined.items()}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=ROOT/'results/maj/price_transfer.json')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--cache',type=Path)
    p.add_argument('--data',type=Path,default=pt.data.DEFAULT)
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/price_risk.json')
    args=p.parse_args()
    out=main(args)
    print(out['summary'])
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
