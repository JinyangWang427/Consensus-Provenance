"""Pick an opening size and a discrete prior using only the observation model."""
import argparse
import json
import numpy as np
from scipy.optimize import minimize
from pathlib import Path
from flip_audit import ROOT
from theory.flip_batches import leaves, bound


def design(B,n,threshold=0):
    grid=np.linspace(0.,1.,33)
    H=np.vstack([float(count)*(grid/3)**a*(1-grid)**d*(1-2*grid/3)**f
                 for (a,d,f),count in leaves(B,n,threshold).items()])
    np.testing.assert_allclose(H.sum(0),1.,atol=1.e-13,rtol=0)
    def loss(prior):
        pred=H@(grid*prior)/(H@prior)
        err=((pred*pred)@H-2*grid*(pred@H)+grid**2)/9
        return -1.e4*(prior@err),-1.e4*err
    res=minimize(loss,np.ones(33)/33,jac=True,bounds=[(1.e-11,1.)]*33,method='SLSQP',
        constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(33))],
        options=dict(maxiter=800,ftol=1.e-11))
    weights=[max(1,round(x*1.e12)) for x in res.x/res.x.sum()]
    return (bound(B,n,weights,threshold),n,weights)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budget',type=int,nargs='+',default=[58])
    p.add_argument('--out',type=Path)
    p.add_argument('--threshold',type=int,default=0)
    args=p.parse_args()
    for b in args.budget:
        results=[design(b,n,args.threshold) for n in range(b//2,3*b//4+1)]
        risk,n,prior=min(results)
        print(b,n,100*float(risk)**.5,flush=True)
        if args.out:
            assert len(args.budget)==1
            out=dict(budget=b,opening=n,prior=prior,
                     search={i:100*float(x)**.5 for x,i,_ in results})
            if args.threshold:
                out.update(threshold=args.threshold)
            args.out.write_text(json.dumps(out,indent=2)+'\n')
