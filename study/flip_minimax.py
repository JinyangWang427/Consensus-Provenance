"""A fixed-horizon flip experiment, with a lower bound for adaptive strategies.

Parameter p=3*beta in [0,1]. A fresh objection has probability 2p/3.
If the first voter agrees, following up discovers an objection with conditional
probability p/(3-2p). The elementary OR protocol finishes the pending record
before opening the next one. An unfinished final record is retained.
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom

from flip_audit import ROOT, close, read


def leaves(B):
    """Number of 1 (immediate success), 01, 00 and final unfinished 0 paths."""
    rows=[]
    for f in (0,1):
        for k in range((B-f)//2+1):
            for d in range((B-f)//2-k+1):
                y=B-2*(k+d)-f
                rows.append((y,k,d,f,comb(y+k+d,d)*comb(y+k,k)))
    return np.array(rows,dtype=float).T


def terminal(B,t,r):
    """Each I column is a repetition of an independent budget experiment.
    t=P(Y=1), r=P(Y=1 or Z=1); the evaluator can use off-model values.
    """
    y,k,d,f,m=leaves(B)
    t,r=np.atleast_1d(t),np.atleast_1d(r)
    G=(m[:,None]*t**y[:,None]*(r-t)**k[:,None]*
       (1-r)**d[:,None]*(1-t)**f[:,None])
    close(G.sum(axis=0),1)
    return G


def design(B,kind,grid):
    if kind=='follow':
        return terminal(B,2*grid/3,grid)
    if kind=='mixed':
        assert B%2==1
        return (design(B-1,'paired_or',grid)[:,None,:]*
                design(1,'single',grid)[None,:,:]).reshape(-1,len(grid))
    n,k={'single':(B,2/3),'paired_or':(B//2,1.),'paired_direct':(B//2,1/3)}[kind]
    return binom.pmf(np.arange(n+1)[:,None],n,grid*k)


def risk(G,x,p):
    return ((x*x)@G-2*p*(x@G)+p*p)/9


def fit(B,kind):
    # Auxiliary finite prior optimized for the fixed observation policy.
    # Every choice of prior is valid for the lower bound.
    p=np.linspace(0.,1.,33)
    G=design(B,kind,p)
    def posterior(pr):
        num=G@(pr*p)
        den=G@pr
        return np.divide(num,den,out=np.full(len(num),.5),where=den>0)
    def objective(pr):
        x=posterior(pr)
        v=risk(G,x,p)
        return -1.e4*pr@v,-1.e4*v
    init=np.ones(len(p))/len(p)
    opt=minimize(objective,init,jac=True,bounds=[(1e-11,1.)]*len(p),method='SLSQP',
                 constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(len(p)))],
                 options={'maxiter':800,'ftol':1e-11})
    prior=np.maximum(opt.x,1e-11)
    prior/=prior.sum()
    x=posterior(prior)
    v=risk(G,x,p)
    # No reliance on optimizer convergence. Bound any residual max-risk gap.
    return p,prior,x,float(prior@v)


def upper_risk(B,kind,x):
    """Bound the supremum with cosine-grid interpolation for degree <= B+2.

    R((1+cos u)/2) is a trigonometric polynomial. At a maximum the first
    derivative is zero, and the Bernstein inequality for its second derivative
    bounds it by (B+2)^2*sup R. Rounding in floating arithmetic is not enclosed.
    """
    M=8192
    g=.5+.5*np.cos(np.pi*np.arange(M+1)/M)
    m=0.
    for p in np.array_split(g,65):
        m=max(m,float(risk(design(B,kind,p),x,p).max()))
    return m,m/(1-((B+2)*np.pi/M)**2/8)


def dynamic_bayes(B,p,prior):
    """Bayes optimum allowing interleaved follow-ups, using positive likelihoods.

    a records with an objection, d complete zeros, f pending zero first votes.
    W[a,d,f] integrates p^a(1-p)^d(1-2p/3)^f over the prior. Action constants
    cancel out of the posterior, and multiply continuation losses below.
    """
    s=B+3
    W=np.zeros((s,s,s))
    P=p[None,:]**np.arange(s)[:,None]
    Q=(1-p[None,:])**np.arange(s)[:,None]
    W[:,:,0]=(P*prior)@Q.T
    for f in range(1,s):
        r=s-f
        W[:r,:r,f]=W[1:r+1,:r,f-1]/3+W[:r,1:r+1,f-1]
    # Terminal unnormalized posterior variance. Only reachable entries used.
    current=np.zeros_like(W)
    np.divide(W[1:-1]**2,W[:-2],out=current[:-2],where=W[:-2]>0)
    current[:-2]=np.maximum(0,W[2:]-current[:-2])/9
    # At round h, cost equals a + 2d + f + (successes after a follow-up).
    for h in range(B-1,-1,-1):
        for d in range(h//2+1):
            r=h-2*d+1
            layer=current[:r,d,:r]
            fresh=(2/3)*current[1:r+1,d,:r]+current[:r,d,1:r+1]
            follow=current[1:r+1,d,:r-1]/3+current[:r,d+1,:r-1]
            fresh[:,1:]=np.minimum(fresh[:,1:],follow)
            # increasing d means d and d+1 on RHS are from the next round
            layer[:]=fresh
    return current[0,0,0]


def replay(B,x,t,g):
    """Risk of the fixed-workflow estimator on the actual table."""
    w=terminal(B,t,2*t-g).ravel()
    return dict(bias=float(w@x/3-g),rmse=float(np.sqrt(w@((x/3-g)**2))))


def deploy(B,x,take):
    """One vote per callback, with the final single vote included."""
    lookup={tuple(map(int,z[:4])):v/3 for z,v in zip(leaves(B).T,x)}
    b,y,k,d,f=B,0,0,0,0
    while b:
        first,second=take()
        b-=1
        if first:
            y+=1
        elif b:
            if second():
                k+=1
            else:
                d+=1
            b-=1
        else:
            f=1
    return lookup[y,k,d,f]


def create_priors():
    # Solver variability can give different witnesses. Accept a new set only
    # if the integer certificate succeeds.
    priors={}
    for key,kind,b in [('adaptive','follow',53),('adaptive','follow',54),
                       ('single','single',77),('single','single',78),
                       ('adaptive','follow',64),('fixed','paired_or',64),('fixed','mixed',65)]:
        weights=fit(b,kind)[1]
        priors[key+str(b)]=[max(1,round(float(v)*10**12)) for v in weights]
    return dict(priors=priors)


def curve_priors():
    # Tolerances 2/2.5/3/4/5 pp. Each value is a proposed construction or
    # Bayes witness. The proof checker does not rely on how they were found.
    priors={}
    for b in (58,9,10,16,17,34,35,89,91):
        weights=fit(b,'follow')[1]
        priors['adaptive'+str(b)]=[max(1,round(float(v)*10**12)) for v in weights]
    for b in (11,12,20,21,41,42,107,108):
        weights=fit(b,'mixed' if b%2 else 'paired_or')[1]
        priors['fixed'+str(b)]=[max(1,round(float(v)*10**12)) for v in weights]
    return dict(priors=priors)


def run(results):
    archive=read(results/'flip_audit.json')['cohorts']
    table={}
    for B in (8,16,32,64,128):
        rows={}
        for kind in ('single','paired_direct','paired_or','follow'):
            p,prior,x,lb=fit(B,kind)
            mx,ub=upper_risk(B,kind,x)
            assert lb<=mx+1.e-12
            record=dict(fixed_policy_bayes_mse=lb,grid_max_mse=mx,upper_mse=ub,
                        worst_rmse_upper=np.sqrt(ub),worst_rmse_lower=np.sqrt(lb))
            if kind=='follow':
                lower=dynamic_bayes(B,p,prior)
                assert 0<lower<=lb+1.e-12
                record.update(adaptive_mse_lower=lower,adaptive_rmse_lower=np.sqrt(lower),
                              max_relative_rmse_gap=np.sqrt(ub/lower)-1,
                              prior_grid=p.tolist(),prior_weights=prior.tolist(),
                              archive={k:replay(B,x,row['theta'],row['flip'])
                                       for k,row in archive.items()})
            rows[kind]=record
        table[str(B)]=rows
        print(B,[round(100*r['worst_rmse_upper'],4) for r in rows.values()],
              round(100*rows['follow']['adaptive_rmse_lower'],4),flush=True)
    return dict(scope='Additional analysis designed after integrated risks. Known q=(1,3,3)/7, '
                      'independent fresh draws by minority count, margin-only information, '
                      'seven-vote exchangeability. Flip risk conditional on 3-2. The lower bound '
                      'permits biased and adaptive procedures, both other margins, interleaving '
                      'and early stops. No worker shift, prompt text, training labels or reuse. '
                      'Numerical bounds use floating arithmetic. Units are fractions.',
                model='p=3*P(two objections | 3-2). 00 has mass 1-p and each other ordered '
                      'outcome p/3. Full archive flip probability multiplies by q2. Full '
                      'joint rejection is q2*(0.1+0.4p) under the model. Only the follow '
                      'estimator is evaluated on off-model archive tables.',
                algorithm='Use a fresh record when the previous one resolves, follow a first '
                          'agreement, stop on any objection. Use the saved discrete prior and '
                          'posterior mean of p divided by 3 after exactly B votes. The prior '
                          'optimizes a robust design numerically and uses no held-out labels.',
                budgets=table)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--results',type=Path,default=ROOT/'results')
    args.add_argument('--out',type=Path,default=ROOT/'results/flip_minimax.json')
    args.add_argument('--design-out',type=Path,help='Optionally regenerate design witnesses')
    args.add_argument('--curve-out',type=Path,help='Optionally regenerate additional witnesses')
    p=args.parse_args()
    if p.curve_out:
        p.curve_out.write_text(json.dumps(curve_priors(),indent=2)+'\n')
    if p.design_out:
        p.design_out.write_text(json.dumps(create_priors(),indent=2)+'\n')
    p.out.write_text(json.dumps(run(p.results),indent=2,allow_nan=False)+'\n')
