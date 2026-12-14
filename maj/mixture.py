"""Choose sampling policies on completed calibration prompts, then freeze them.

All solvers use fractions of full cost and per-question MSE. No outcome is
read from the target questions to choose a transfer mixture.
"""
from pathlib import Path
import argparse
import json
from math import sqrt
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

if __package__:
    from .evaluate import RULES, ROOT, load
    from .score import slot, panel, run
else:
    from evaluate import RULES, ROOT, load
    from score import slot, panel, run

METHODS=('pooled','independent','ipw')
FLOOR=.001
TARGET=.0045
OLD=tuple(r for r in RULES if r.startswith('asc') or r=='f2r')


@dataclass
class Data:
    e: np.ndarray
    b: np.ndarray
    R: np.ndarray
    c: np.ndarray
    t: np.ndarray
    y: np.ndarray
    names: tuple=RULES

    def __len__(self):
        return len(self.y)

    def select(self,ix):
        return Data(self.e[ix],self.b[ix],self.R[ix],self.c[ix],
                    self.t[ix],self.y[ix],self.names)

    def subset(self,names):
        ix=[self.names.index(name) for name in names]
        return Data(self.e[:,ix],self.b[:,ix],self.R[:,ix],self.c[:,ix],self.t,self.y,names)

    def savings(self):
        return 1-self.c.sum(0)/self.t.sum()


def extract(data,source):
    g,y,c,_,_=load(data,source,32)
    out=np.empty((len(g),len(RULES),5))
    for j,rule in enumerate(RULES):
        for i,rows in enumerate(zip(g,y,c)):
            p=panel(*rows,rule)
            out[i,j]=p.early,p.bias,p.risk,p.tokens,p.target
    assert (out[:,:,4]==out[:,0:1,4]).all()
    return Data(*(out[:,:,j] for j in range(4)),c.sum(1).astype(float),out[:,0,4])


def pack(names,p):
    return {k:float(v) for k,v in zip(names,p) if v>0}


def unpack(d,mix):
    return np.array([mix.get(k,0.) for k in d.names])


def optimize_pool(d,limit):
    """Maximize savings on the simplex subject to a convex variance constraint."""
    s=d.savings()
    E,B,R=d.e,d.b,d.R.mean(0)
    def value(x):
        q=1-E@x
        z=(B@x)/np.maximum(q,1.e-13)
        return x@R+(q@(z*z))/len(d),R+(2*z@B+(z*z)@E)/len(d)
    def safe(x):
        x=np.maximum(x,0.)
        x*=min(1.,(1-FLOOR)/max(1.e-14,x.sum()))
        v=value(x)[0]
        if v>limit:
            x*=limit/v  # star-convexity through zero
        return x
    def certify(x):
        # A feasible y obeys grad(x) @ y <= b by convexity. Maximize
        # s @ y on that halfspace intersected with the smaller simplex.
        # Its dual is piecewise linear; search pairwise intersections.
        v,g=value(x)
        b=limit-v+g@x
        sg=np.r_[s,0.]
        gg=np.r_[g,0.]
        i,j=np.triu_indices(len(gg),1)
        den=gg[i]-gg[j]
        prices=np.divide(sg[i]-sg[j],den,out=np.zeros(len(i)),where=abs(den)>1.e-16)
        prices=np.r_[0.,prices[prices>0]]
        upper=np.min(b*prices+(1-FLOOR)*(sg-prices[:,None]*gg).max(1))
        if upper<x@s-1.e-9:
            raise ArithmeticError('support bound')
        return max(0.,upper-x@s)
    best=np.zeros(len(s))
    for init in (best,safe(np.ones(len(s))/len(s)),safe(np.eye(len(s))[np.argmax(s)])):
        opt=minimize(lambda x:-s@x,init,method='SLSQP',jac=lambda x:-s,
            bounds=[(0.,1-FLOOR)]*len(s),
            constraints=[dict(type='ineq',fun=lambda x:1-FLOOR-x.sum(),jac=lambda x:-np.ones_like(s)),
                         dict(type='ineq',fun=lambda x:1-value(x)[0]/limit,jac=lambda x:-value(x)[1]/limit)],
            options={'ftol':1.e-12,'maxiter':300})
        x=safe(opt.x)
        if x@s>best@s:
            best=x
        if certify(best)<1.e-7:
            break
    return dict(method='pooled',weights=pack(d.names,best),full=float(1-best.sum()),
                cost_gap_pp=100*certify(best))


def optimize_control(d,limit,method):
    """All mixtures of rules with an independently chosen audit rate per rule."""
    R=d.R.mean(0)
    H=R if method=='ipw' else (d.b**2).mean(0)
    s=d.savings()
    def best(lam):
        slope=s-lam*(R-H)
        r=np.sqrt(np.divide(lam*H,slope,out=np.ones_like(slope),where=slope>0)).clip(FLOOR,1.)
        v=(1-r)*R+(1-r)**2*H/r
        cost=1-(1-r)*s
        val=cost+lam*(v-limit)
        i=int(val.argmin())
        return v[i],i,r[i],cost[i],val[i]
    lo,hi=0.,1.
    while best(hi)[0]>limit:
        hi*=2
    for _ in range(70):
        m=(lo+hi)/2
        if best(m)[0]>limit:
            lo=m
        else:
            hi=m
    a,b=best(lo),best(hi)
    mass=np.clip((limit-b[0])/(a[0]-b[0]),0.,1.) if a[0]>limit else 0.
    mix=[dict(rule=d.names[p[1]],audit=float(p[2]),weight=float(w)) for w,p in
         ((mass,a),(1-mass,b)) if w>0]
    gap=mass*a[3]+(1-mass)*b[3]-b[-1]
    assert abs(gap)<1.e-7
    return dict(method=method,mix=mix,cost_gap_pp=100*max(0.,gap))


def fit(d,limit,method):
    if limit<=0:
        raise ValueError('positive MSE limit needed')
    ans=optimize_pool(d,limit) if method=='pooled' else optimize_control(d,limit,method)
    actual=evaluate(d,ans)
    assert actual['per_item_mse']<=limit+1.e-9
    ans.update(calibration=actual,limit=limit)
    return ans


def evaluate(d,design):
    s=d.savings()
    if design['method']=='pooled':
        x=unpack(d,design['weights'])
        q=1-d.e@x
        assert np.min(q)>0 and abs(x.sum()+design['full']-1)<1.e-10
        v=d.R@x+(d.b@x)**2/q
        saved=s@x
    else:
        v=np.zeros(len(d))
        saved=0.
        for a in design['mix']:
            j=d.names.index(a['rule'])
            r,w=a['audit'],a['weight']
            v+=w*(1-r)*(d.R[:,j]+(1-r)/r*(d.b[:,j]**2 if design['method']=='independent' else d.R[:,j]))
            saved+=w*(1-r)*s[j]
    return dict(rmse_pp=100*sqrt(v.mean()/len(d)),per_item_mse=float(v.mean()),
                cost_pct=100*(1-float(saved)))


def online(K,read,rng,design):
    """Input is a stream of fresh slots (or independent random permutation).

    Only the inexpensive rule's score is emitted on early exit. Fully paid
    panels use all stopping-rule profiles, including those not selected.
    """
    if design['method']!='pooled':
        options=design['mix']
        j=rng.choice(len(options),p=[v['weight'] for v in options])
        a=options[j]
        return run(K,a['rule'],read,rng,a['audit'],method=design['method'])[:3]
    names=list(design['weights'])
    p=[design['weights'][k] for k in names]+[design['full']]
    i=rng.choice(len(p),p=p)
    rows=[]
    def consume():
        rows.append(slot(*read()))
        return rows[-1]
    if i<len(names):
        z,t,c,hit=run(K,names[i],consume,rng,0,method='raw')
        if hit:
            return z,t,c
    else:
        for _ in range(K):
            consume()
    votes,grades,fees=zip(*rows)
    q=1.
    b=0.
    for key in names:
        h=panel(votes,grades,fees,key)
        q-=design['weights'][key]*float(h.early)
        b+=design['weights'][key]*float(h.bias)
    if not names:
        h=panel(votes,grades,fees,'veto3')
    return float(h.target)-b/q,K,sum(fees)


def freeze(data,out,n):
    d=extract(data,'gsm')
    design={k:fit(d,TARGET**2*n,k) for k in METHODS}
    out.write_text(json.dumps(dict(n=n,design=design),indent=2)+'\n')
    print(out.read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--target-size',type=int,default=483)
    a=p.parse_args()
    freeze(a.data,a.out,a.target_size)
