"""Uniform sampling of complete questions. Post hoc PRICE fixed-panel control.

From repo root:
  python3 -B -m maj.price_srs --offline --cache ../exp_idea4_gp_condorcet/data

Draw m distinct questions uniformly. On each selected question, read all K=32
slots and use the same score as the proposed method. The unweighted sample mean
is unbiased for every fixed benchmark. Conditional on m, variance of that mean
is S_Y^2(1/m - 1/N), with denominator N-1 in S_Y^2. Since each question has the
same inclusion probability, expected token cost relative to full = E[m]/N even
if lengths are correlated with scores. This is expected-cost matching only.
"""
import argparse
from hashlib import sha256
import json
from math import floor, sqrt
from pathlib import Path
import numpy as np

from . import price_transfer as pt
from .price_checks import inputs, target

ROOT=Path(__file__).resolve().parents[1]


def cell(values,ref):
    n=len(values)
    assert n==500 and abs(100*values.mean()-ref['target_pct'])<1.e-9
    variance=float(values.var(ddof=1))
    ours=ref['methods']['combined']
    expected=n*(1-ours['saving_pct']/100)
    lower=floor(expected)
    frac=expected-lower
    assert 1<=lower<n
    def mse(m):
        return 1.e4*variance*(1./m-1./n)
    risk=(1-frac)*mse(lower)+frac*mse(lower+1)
    # Mixture probability of the larger integer is chosen independently of scores.
    assert abs(100*(1-(lower+frac)/n)-ours['saving_pct'])<1.e-9
    at_half=next(m for m in range(1,n+1) if mse(m)<=.5**2+1.e-14)
    return dict(n=n,full_pct=ref['target_pct'],full_tokens=ref['full_tokens'],
                variance_Y=variance,expected_draws=expected,m_lower=lower,
                probability_upper=frac,saving_pct=ours['saving_pct'],
                srs_rmse_pp=sqrt(risk),combined_rmse_pp=ours['rmse_pp'],
                min_fixed_m_at_half=at_half,srs_saving_pct_at_half=100*(1-at_half/n))


def summary(cells):
    def mean(k):
        return sum(c[k] for c in cells)/len(cells)
    def rms(k):
        return sqrt(sum(c[k]**2 for c in cells)/len(cells))
    return dict(conditions=len(cells),mean_draws=mean('expected_draws'),
                mean_saving_pct=mean('saving_pct'),srs_rms_pp=rms('srs_rmse_pp'),
                combined_rms_pp=rms('combined_rmse_pp'),
                srs_mean_saving_pct_at_half=mean('srs_saving_pct_at_half'),
                srs_mean_fixed_m_at_half=mean('min_fixed_m_at_half'),
                combined_lower_rmse=sum(c['combined_rmse_pp']<c['srs_rmse_pp'] for c in cells))


def main(args):
    src=args.reference.read_bytes()
    ref=json.loads(src)
    loc,files=pt.paths(args)
    ids,split=pt.indices(loc)
    assert split==ref['split'] and ref['files']==files
    out=dict(scope='Post hoc uniform simple random sampling without replacement (SRSWOR). '
             'Complete all 32 slots of each selected question. Randomized floor/ceiling '
             'to match expected generation tokens of fixed combined per condition. '
             'At 0.5 pp choose integer sample size using true panel variance in hindsight. '
             'No inference timing claim. Conditions reuse 12 groups of 500 prompts.',
             reference_sha256=sha256(src).hexdigest(),split=split,models={})
    all_cells=[]
    for name in pt.MODELS:
        g,y,t,_=inputs(loc[name],ids[pt.CAL:])
        cells=[]
        for start in (0,32):
            sl=slice(start,start+32)
            for i,s in enumerate(ref['models'][name]['blocks']['original'+str(start)]['cells']):
                x=slice(500*i,500*i+500)
                assert t[x,sl].sum()==s['full_tokens']
                Y=np.array([target(v.tolist(),a.tolist()) for v,a in zip(g[x,sl],y[x,sl],strict=True)])
                cells.append(dict(start=start,index=i,**cell(Y,s)))
        assert len(cells)==24
        out['models'][name]=dict(summary=summary(cells),cells=cells)
        all_cells.extend(cells)
    out['summary']=summary(all_cells)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--reference',type=Path,default=ROOT/'results/maj/price_transfer.json')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/price_srs.json')
    args=p.parse_args()
    report=main(args)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['summary'])
