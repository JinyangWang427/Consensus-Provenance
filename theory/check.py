"""Validate analytic identities and minimax certificates independently of the human data."""
import json
from itertools import combinations
from math import comb
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'study'))
from estimation import analytic_rules,margin_statistics


def basis(p,n):
    p=np.atleast_1d(p)
    k=np.arange(n+1)
    mass=np.stack([comb(n,j)*p**j*(1-p)**(n-j) for j in k],axis=1)
    hist = mass[:,:n//2+1]+mass[:,n//2+1:][:,::-1]
    target = (mass*np.where(k[None,:]>n//2,p[:,None],1-p[:,None])).sum(1)
    return hist,target


def linear_minimax(rows,target):
    n=rows.shape[1]; ones=np.ones(len(rows))
    a=np.column_stack([np.r_[rows,-rows],-np.r_[ones,ones]])
    fit=linprog(np.r_[np.zeros(n),1],A_ub=a,b_ub=np.r_[target,-target],bounds=[(None,None)]*n+[(0,None)],method='highs')
    if not fit.success:raise ArithmeticError(fit.message)
    return fit.x[:-1],fit.x[-1]


def verify():
    records={}
    for n in (1,3,5,7,9):
        m=n//2
        z=(1-np.cos(np.linspace(0,np.pi,m+2)))/8
        p=(1-np.sqrt(1-4*z))/2
        B,g=basis(p,n)
        w=np.array([1/np.prod(zi-np.delete(z,i)) for i,zi in enumerate(z)])
        plus=np.maximum(w,0); plus/=plus.sum()
        minus=np.maximum(-w,0); minus/=minus.sum()
        np.testing.assert_allclose(plus@B,minus@B,atol=1e-10)
        eps=comb(2*m,m)/2**(4*m+2)
        np.testing.assert_allclose(abs(plus@g-minus@g),2*eps,atol=1e-12)
        weights,err=linear_minimax(B,g)
        np.testing.assert_allclose(err,eps,atol=1e-10)
        grid=np.linspace(0,1,20001)
        b,h=basis(grid,n)
        assert np.max(abs(b@weights-h))<eps+1e-10
        if n in (3,5):np.testing.assert_allclose(weights,analytic_rules(n)['minimax_counts'],atol=1e-10)
        records[str(n)]=dict(radius=eps,weights=weights.tolist())
    grid=np.linspace(0,.5,30001);hist,g=basis(grid,5); onebit={}
    rules=analytic_rules(5)
    for name,j in [('all',0),('middle',1),('close',2)]:
        B=np.column_stack([hist[:,j],1-hist[:,j]])
        weights,rad=linear_minimax(B,g)
        onebit[name]={'radius':rad,'coefficients':[float(x) for x in weights]}
        if name!='middle':assert np.max(abs(hist@rules['one_bit_'+name]-g))<=rad+1.e-7
    finite={}
    for N in [6,7,8,10,12,20,25,40,60,100,200,500]:
        a=[];g=[]
        for k in range(N//2+1):
            h,y=margin_statistics([N,k],5); a.append(h);g.append(sum(y))
        coeff,rad=linear_minimax(np.array(a),np.array(g))
        finite[str(N)]={'radius':float(rad),'weights':coeff.tolist()}
    np.testing.assert_allclose(finite['6']['radius'],3/16)
    for ballots in [[1,1,1,1,0,0,0],[0,0,0,1,1,1],[1,1,1,1,1,1]]:
        h,y=margin_statistics((len(ballots),sum(ballots)),5)
        enum=[]
        for c in combinations(range(len(ballots)),5):
            k=sum(ballots[i] for i in c); j=min(k,5-k)
            odds=np.eye(3)[j]
            truth=np.mean([(ballots[i]==(k>=3)) for i in range(len(ballots)) if i not in c])
            enum.append(np.r_[odds,truth*odds])
        np.testing.assert_allclose(np.r_[h,y],np.mean(enum,axis=0))
    return {'population':records,'single_bit':onebit,'fixed_finite_population':finite}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.write_text(json.dumps(verify(),indent=2)+'\n')
