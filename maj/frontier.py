"""Hindsight minimum cost at a given conditional RMSE for two audit families.

The diagnostic rate domain is [1e-7,1]. A menu can randomize independently per question over both policies and
rates. The same mixture applies to all questions in the benchmark. No
choice depends on individual question outcomes. Hindsight uses whole
archive expectations to choose the common mixture. Not a deployable policy.
"""
import argparse
import json
from pathlib import Path
from math import sqrt

import numpy as np
from scipy.optimize import linprog


def curve(s,method):
    # Write variance in squared percentage points as A/r + B + C*r.
    R=s['audits']['0.1']['ipw']['rmse_pp']**2 / 9.
    B=(s['audits']['0.1']['independent']['rmse_pp']**2-.9*R)/8.1
    assert -1.e-11 <= B <= R+1.e-11
    B=min(R,max(B,0.))
    abc=(R,-R,0.) if method=='ipw' else (B,R-2*B,B-R)
    for k,x in s['audits'].items():
        if float(k):
            r=float(k)
            np.testing.assert_allclose(abc[0]/r+abc[1]+abc[2]*r,
                                       x[method]['rmse_pp']**2,atol=1.e-9)
    return (*abc,s['raw']['cost_pct'])


def optimize(menu,limit):
    """Support-line dual with an independent dense linear-program check."""
    def minimizer(price):
        points=[]
        for name,(A,B,C,base) in menu.items():
            slope=100-base+price*C
            r=1. if slope<=0 else max(1.e-7,min(1.,sqrt(price*A/slope)))
            v=(A/r if r else 0.)+B+C*r
            cost=base+(100-base)*r
            points.append((cost+price*(v-limit),v,cost,name,r))
        return min(points)
    lo,hi=0.,1.
    while minimizer(hi)[1]>limit:
        hi*=2
    for _ in range(85):
        m=(lo+hi)/2
        if minimizer(m)[1]>limit:
            lo=m
        else:
            hi=m
    a,b=minimizer(lo),minimizer(hi)
    w=0. if a[1]<=limit or a[1]==b[1] else (limit-b[1])/(a[1]-b[1])
    w=max(0.,min(1.,w))
    value=w*a[2]+(1-w)*b[2]
    assert abs(value-b[0])<1.e-7
    grid=np.geomspace(1.e-7,1.,500)
    # Include optimal rates so the finite LP verifiably sandwiches the dual.
    grid=np.unique(np.r_[grid,max(1e-12,a[4]),max(1e-12,b[4])])
    costs,variances=[],[]
    for A,B,C,c in menu.values():
        costs.extend(c+grid*(100-c))
        variances.extend(A/grid+B+C*grid)
    keep=np.asarray(variances)<=max(10000,limit*1.e4)
    cc,vv=np.asarray(costs)[keep],np.asarray(variances)[keep]
    lp=linprog(cc,A_ub=[vv],b_ub=[limit],A_eq=[np.ones(len(cc))],b_eq=[1.],bounds=(0,None))
    if not lp.success or abs(lp.fun-value)>1.e-4:
        raise ArithmeticError((lp.message,lp.fun,value))
    mix=[dict(rule=p[3],audit=p[4],weight=mass) for p,mass in ((a,w),(b,1-w)) if mass>1.e-9]
    return dict(cost_pct=value,dual=b[0],lp=lp.fun,mix=mix)


def main(directory):
    d=json.loads((directory/'scores.json').read_text())
    ans={}
    for k,entry in d.items():
        rules=entry['rules']
        v=rules['veto3']['audits']['0.0']['pooled']
        if entry['K']==16:
            continue
        row=dict(veto3=v)
        for method in ('ipw','independent'):
            menu={name:curve(s,method) for name,s in rules.items()}
            for suffix,subset in [('existing',{name:x for name,x in menu.items()
                                      if name.startswith('asc') or name=='f2r'}),('all',menu)]:
                row[method+'_'+suffix]=dict(at_veto3=optimize(subset,v['rmse_pp']**2),
                                            at_half=optimize(subset,.25))
        ans[k]=row
        fmt=lambda x: '%.2f'%x
        print(k,fmt(v['cost_pct']),'vs IPW, independent, independent-all at matched error',
              *(fmt(row[z]['at_veto3']['cost_pct']) for z in
                ('ipw_existing','independent_existing','independent_all')),flush=True)
    return ans


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    args=p.parse_args()
    (args.results/'frontier.json').write_text(json.dumps(main(args.results),indent=2)+'\n')
