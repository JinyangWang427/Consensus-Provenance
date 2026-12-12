"""Hard-budget re-audits of the majority. No text or worker identifiers are output.

The evaluator sees joint tables. The deployable sequential strategy only sees
the next first label, and optionally a second. All rates in JSON are fractions.
"""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import binom

from curve_replay import ROOT, close, read
from mixture_replay import condition, likelihood

ALPHA_URL = ('https://huggingface.co/datasets/earino/chaosnli/resolve/'
             'eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b/raw/chaosNLI_alphanli.jsonl')
ALPHA_HASH = 'f55817ecc11a02ba3030cd7d2c567d23843456809020723abad53f4fde024c9e'
BUDGETS = (16,32,64,128,256)
DESIGN = .2
LIMIT = 512
ALPHA = 'ChaosNLI/alpha'
FOCUS = ('Reddit/official/validation','Wikimedia/all',ALPHA)


def alpha_votes(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ALPHA_HASH:
        raise ValueError('Unexpected ChaosNLI alpha input')
    data=[json.loads(line) for line in path.read_text().splitlines()]
    assert len({row['uid'] for row in data})==len(data)==1532
    votes=np.array([row['label_count'] for row in data],int)
    assert votes.shape==(1532,2) and (votes.sum(1)==100).all()
    return votes[:,0]


def alpha_joint(votes):
    """Exact finite-population law without replacement. All 7 positions symmetric."""
    law=np.zeros((3,3))
    for y in votes:
        for k in range(6):
            prob=comb(y,k)*comb(100-y,5-k)/comb(100,5)
            if prob==0:
                continue
            opponents=y-k if k<=2 else 95-(y-k)
            law[min(k,5-k)] += prob*np.array(
                [comb(opponents,h)*comb(95-opponents,2-h)/comb(95,2) for h in range(3)])
    law/=len(votes)
    close(law.sum(),1.)
    close(law[2,1],2*law[2,2])
    return law


def weights(cap=LIMIT,structural=True,design=DESIGN):
    """Predictable linear weights. The design point never comes from the test."""
    stop=2*design if structural else 1-2*design
    unit=design*(1/3-design if structural else 1-design)
    v=np.zeros(cap+1)
    w=np.ones(cap+1)
    v[1]=design*(.5-design)
    v[2:]=unit
    for b in range(3 if structural else 4,cap+1):
        right=stop*v[b-1]+(1-stop)*v[b-2]
        w[b]=right/(unit+right)
        v[b]=w[b]*unit
    return w


def query(budget, take, *, structural=True):
    """Live interface. take() returns (first objection, thunk for the second).
    Each call draws a fresh 3-2 record. A callback can fetch real labels.
    """
    if budget<2:
        raise ValueError('Use a budget of at least two extra votes')
    w=weights(budget,structural)
    b,result,mass=budget,0.,1.
    while mass>0:
        first, fetch_second=take()
        b-=1
        if first not in (0,1):
            raise ValueError('Need a binary first ballot')
        if b==0:
            assert structural
            result+=mass*first/2
            break
        k=b+1
        if structural:
            value=1/3 if first else fetch_second()/3
            b-=int(not first)
        else:
            value=fetch_second() if first else 0
            b-=int(first)
        result+=mass*w[k]*value
        mass*=1-w[k]
    return result,budget-b


def recursive(t,g,structural=True,cap=LIMIT):
    """Exact first two moments for all hard budgets including model violation.

    P(11)=g, P(10)=P(01)=t-g, P(00)=1-2t+g. Entries are observations,
    their probabilities and costs under the live policy. At b=2 (or b=3 for
    direct early stopping) a unit weight permits discarding unused ballots.
    """
    if structural:
        transitions=((1/3,t,1),(1/3,t-g,2),(0,1-2*t+g,2))
    else:
        transitions=((0,1-t,1),(1,g,2),(0,t-g,2))
    w=weights(cap,structural)
    mu,m2,cost=np.zeros((3,cap+1))
    if structural:
        mu[1],m2[1],cost[1]=t/2,t/4,1.
    for b in range(2,cap+1):
        a=w[b]
        for value,p,l in transitions:
            new=a*value
            mu[b]+=p*(new+(1-a)*mu[b-l])
            m2[b]+=p*(new**2+2*new*(1-a)*mu[b-l]+(1-a)**2*m2[b-l])
            cost[b]+=p*(l+(1-a!=0)*cost[b-l])
    assert np.all(cost[2:]<=np.arange(2,cap+1)+1.e-8)
    if not structural or abs(2*g-t)<1e-12:
        close(mu[2:],g)
    return mu,np.maximum(m2-mu**2,0),cost


def naive(t,g,b,structural):
    """Exact law when one simply averages finished jobs until <2 votes remain."""
    n=np.arange(b//2,b)
    z,m,m2,cost=0.,0.,0.,0.
    # Only the final two total costs (b-1,b) can stop a trajectory.
    for used in (b-1,b):
        k=used-n
        p=binom.pmf(k,n,1-t if structural else t)
        if used==b:
            p=p*k/n  # the final jump must have cost two
        prob=((t-g)/(1-t) if t<1 else 0.) if structural else (g/t if t>0 else 0.)
        scale=1/3 if structural else 1.
        mean=scale*((n-k if structural else 0)+k*prob)/n
        var=scale**2*k*prob*(1-prob)/n**2
        m+=p@mean
        m2+=p@(mean**2+var)
        cost+=used*p.sum()
        z+=p.sum()
    close(z,1)
    return m,max(m2-m*m,0.),cost


def full_from_close(q,beta):
    return q[2]*(.1+1.2*beta)


def zero(q,meta=None,alpha=None):
    """No additional test calls. Values estimate the flip rate conditional on J=2."""
    y,w=q[1:]
    m1=.2*y+.3*w
    m2=w/10
    def beta(c,upper):
        return float(np.clip((c/w-.1)/1.2,0.,upper))
    linear=1-(509/512-37*y/320-463*w/640)-m1
    out={'constant':DESIGN,'iid_uniform':beta(linear,.25)}
    feasible=condition(q,np.array([1.,0.,0.]))
    for tag,info in feasible.items():
        out[tag+'_mid']=beta(info['predicted'][2],1/3)
    if meta:
        for name,params in meta.items():
            p,pi=map(np.array,[params['p'],params['weights']])
            post=likelihood(p)[2]*pi
            out[name]=post@(p*p)/post.sum()
    if alpha is not None:
        out['beta']=(2+alpha)*(3+alpha)/((5+2*alpha)*(6+2*alpha))
    return out


def risk(mu,var,cost,g,q,full):
    return dict(mean=mu,bias=mu-g,sd=np.sqrt(var),rmse=np.sqrt(var+(mu-g)**2),
                cost=cost,all_flip_rmse=q[2]*np.sqrt(var+(mu-g)**2),
                full_joint_via_identity_rmse=np.sqrt((1.2*q[2])**2*var+(full_from_close(q,mu)-full)**2))


def examine(law,pred):
    q=law.sum(1)
    close(q.sum(),1.)
    prob=law[2]/q[2]
    g,t=prob[2],prob[2]+.5*prob[1]
    r=prob[1]+g
    full=law[:,2].sum()
    audit=recursive(t,g)
    direct=recursive(t,g,False)
    no_more={k:risk(v,0.,0,g,q,full) for k,v in pred.items()}
    out={}
    for b in BUDGETS:
        n=b//2
        candidates={'paired':(g,g*(1-g)/n,2*n),
                    'early':tuple(x[b] for x in direct),
                    'early_naive':naive(t,g,b,False),
                    'single':(t/2,t*(1-t)/(4*b),b),
                    'two_collapsed':(r/3,r*(1-r)/(9*n),2*n),
                    'stop_naive':naive(t,g,b,True),
                    'stop':tuple(x[b] for x in audit)}
        score={k:risk(*v,g,q,full) for k,v in candidates.items()}
        for rival in ('early','early_naive','single'):
            ok=np.where(audit[1]+(audit[0]-g)**2<=score[rival]['rmse']**2)[0]
            good=ok[ok>=2]
            score['stop']['match_'+rival]=int(good[0]) if len(good) else None
        out[str(b)]=score
    best=min(no_more,key=lambda k:no_more[k]['rmse'])
    return dict(histogram=q.tolist(),conditional=prob.tolist(),theta=t,flip=g,
                all_flip=q[2]*g,full_joint=full,local_defect=g-prob[1]/2,
                dual_dominance_condition=bool(q[1]>=q[2] and q[0]>=.4*q[1]-q[2]/15),
                zero=no_more,best_zero_hindsight=best,budget=out)


def run(path,results):
    diagnostics=read(results/'panel_diagnostic.json')['cohorts']
    mixture=read(results/'mixture_replay.json')['cohorts']
    original=read(results/'curve_replay.json')['cohorts']
    out={}
    for k,d in diagnostics.items():
        law=np.array(d['joint'])
        pred=zero(law.sum(1),mixture[k]['fitted'],original[k]['beta_alpha'])
        out[k]=examine(law,pred)
    law=alpha_joint(alpha_votes(path))
    out[ALPHA]=examine(law,zero(law.sum(1)))
    main={}
    for k in FOCUS:
        r=out[k]
        b=r['budget']['64']
        main[k]=dict(beats_single=bool(b['stop']['rmse']<b['single']['rmse']),
                     beats_direct_both=bool(b['stop']['rmse']<min(b[m]['rmse'] for m in ('early','early_naive'))),
                     beats_zero=bool(b['stop']['rmse']<min(y['rmse'] for y in r['zero'].values())))
    return dict(scope='Analytic risk on the empirical law of independent draws with replacement, '
                      'conditional on J=2. Hard budgets count incremental ballots. No new raters. '
                      'All errors and rates are fractions. EM and Beta use prior training items. '
                      'Best zero cost chosen in hindsight is a diagnostic only. Full joint mapped '
                      'from a flip estimate assumes exchangeability. Alternative direct estimators '
                      'for full joint are evaluated separately. Prior cohorts overlap.',
                design=DESIGN,budgets=BUDGETS,primary_budget=64,checks=main,
                alpha_source=ALPHA_URL,alpha_sha256=ALPHA_HASH,cohorts=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alpha',type=Path,default=ROOT/'data/chaosNLI_alphanli.jsonl')
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'results/flip_audit.json')
    args=p.parse_args()
    args.out.write_text(json.dumps(run(args.alpha,args.results),indent=2,allow_nan=False)+'\n')
