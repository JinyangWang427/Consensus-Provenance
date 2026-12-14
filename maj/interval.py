"""Observable finite-sample intervals for a fixed 32-vote benchmark.

Fix the variant, tilt and alpha before looking at a release. Intersecting
multiple intervals selected after seeing results is not covered.
"""
import argparse
from fractions import Fraction as F
from pathlib import Path
from math import exp, log
import json
import numpy as np

if __package__:
    from .evaluate import ROOT,load
    from .score import slot, profile,panel,run
    from .worst import partitions
else:
    from evaluate import ROOT,load
    from score import slot, profile,panel,run
    from worst import partitions

RHO=F(3197,6300)
K=32
NREP=5000
SOURCES=('qwen','llama','hard','gsm','gsm_new')


def certificate():
    bound=F(0)
    count=0
    for n in range(K+1):
        for h in partitions(n,n):
            wins,_=profile('veto3',K,h)
            e=sum((wins[x] for x in h),F(0))
            a=h.count(h[0])*wins[h[0]] if h else F(0)
            q,w=1-e,e-a
            t=a/4 if h and h.count(h[0])>1 else F(0)
            if t+w>q*RHO:
                raise ArithmeticError(('coefficient bound',h))
            if q:
                bound=max(bound,(t+w)/q)
            count+=1
    assert bound==RHO and count==43820
    assert (exp(1.)-1)*float(bound)<1
    assert .9*max(exp(.85**2/8),exp(.85)*float(bound/(1+bound)))<1
    return dict(histograms=count,rho=str(bound),tilts=[1.,.85])


def penalty(p,audit):
    """Only evaluated on a fully observed item. Both signs are predeclared."""
    r=F(str(audit))
    if r not in (0,F(1,10)):
        raise ValueError('unsupported rate')
    tilt=.85 if r else 1.
    u=1-r
    q=1-u*p.early
    if not q:
        if p.risk:
            raise ArithmeticError('homogeneous-grade condition violated')
        return np.zeros(2)
    y=float(p.target)
    a=u*(p.bias+p.early*p.target)
    ans=[]
    for lam in (tilt,-tilt):
        A=float(a)*exp(lam*(1-y))+float(u*p.early-a)*exp(-lam*y)
        if not A<1:
            raise ArithmeticError('tilt domain')
        c=lam*float(p.complete(r)-p.target)+log(float(q)/(1-A))
        if c< -1.e-10:
            raise ArithmeticError('Jensen bound')
        ans.append(max(0.,c))
    return np.array(ans)


def observe(read,rng,*,homogeneous):
    """One stream, one score and two penalties. Caller fixes grade contract."""
    rows=[]
    def take():
        rows.append(slot(*read()))
        return rows[-1]
    rate=0. if homogeneous else .1
    x,t,c,_=run(K,'veto3',take,rng,rate)
    paid=penalty(panel(*zip(*rows),'veto3'),rate) if t==K else np.zeros(2)
    return x,paid,t,c


def interval(scores,penalties,*,homogeneous,alpha=.05):
    """Unclipped endpoints in [unit-score] coordinates; may go outside [0,1]."""
    if not 0<alpha<1 or len(scores)!=len(penalties) or not len(scores):
        raise ValueError('interval arguments')
    tilt=1. if homogeneous else .85
    radii=(np.sum(penalties,0)+log(2/alpha))/(len(scores)*tilt)
    return np.mean(scores)-radii[0],np.mean(scores)+radii[1]


def sample(groups,grades,costs,homogeneous):
    n=len(groups)
    rate=0. if homogeneous else .1
    rng=np.random.default_rng(171931)
    live=np.random.default_rng(6465)
    above=np.zeros(NREP)
    penalty_sum=np.zeros((NREP,2))
    exact=np.zeros(2)
    scores,observed=[],[]
    tokens=0.
    for x,g,c in zip(groups,grades,costs):
        p=panel(x,g,c,'veto3')
        adj=penalty(p,rate)
        y=float(p.target)
        early=(1-rate)*float(p.early)
        one=(1-rate)*float(p.bias+p.target*p.early)
        q=1-early
        final=float(p.complete(rate))
        random=rng.random(NREP)
        above+=np.where(random<early,(random<one).astype(float),final)-y
        penalty_sum+=(random>=early)[:,None]*adj
        exact+=q*adj
        tokens+=rate*p.full_tokens+(1-rate)*float(p.tokens)
        order=live.permutation(K)
        read=iter(zip(x[order],g[order],c[order])).__next__
        score,obs,t,_=observe(read,live,homogeneous=homogeneous)
        if t==K:
            np.testing.assert_allclose(obs,adj)
        else:
            assert score in (0.,1.) and (obs==0.).all()
        scores.append(score)
        observed.append(obs)
    lam=1. if homogeneous else .85
    rad=(log(40)+penalty_sum)/lam
    coverage=np.mean((above<=rad[:,0])&(-above<=rad[:,1]))
    return dict(mean_unclipped_half_width_pp=100*(log(40)+exact.mean())/lam/n,
                empirical_coverage=float(coverage),expected_cost_pct=100*tokens/costs.sum(),
                first_live_interval_pp=[100*x for x in interval(scores,observed,homogeneous=homogeneous)])


def study(data):
    out=dict(scope='Post hoc uncertainty analysis, pointwise two-sided 95% coverage '
                   'for a fixed panel collection with independent permutation and audit draws. '
                   'Homogeneous mode requires ex ante deterministic class grades. '
                   'Do not select a mode by inspecting an early sample.',
             simulation_repeats=NREP,certificate=certificate(),sources={})
    for name in SOURCES:
        g,y,c,_,_=load(data,name,K)
        mixed=sum(any(len(set(b[a==v]))>1 for v in set(a) if v>=0) for a,b in zip(g,y))
        row=dict(n=len(g),mixed=mixed,all_grades=sample(g,y,c,False))
        if not mixed:
            row.update(homogeneous=sample(g,y,c,True))
        out['sources'][name]=row
        print(name,mixed,[(key, round(v['mean_unclipped_half_width_pp'],4),
                            v['empirical_coverage']) for key,v in row.items() if type(v)==dict])
    return out


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--data',type=Path,default=ROOT/'data/maj')
    arg.add_argument('--out',type=Path,required=True)
    cfg=arg.parse_args()
    cfg.out.write_text(json.dumps(study(cfg.data),indent=2,allow_nan=False)+'\n')
