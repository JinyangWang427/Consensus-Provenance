"""Retrospective mixture, fixed-histogram and finite-batch comparisons.

Adapt only the EM fit of model M (Liu et al., HCOMP 2019, section 3.2).
Symmetrize directions, fit to five-vote train margins, then forecast two
new binary votes by conditioning each mixture on the test margin.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from curve_replay import (DRAWS, FOCUS, ROOT, aggregate, close, grouped, panels,
                          predictors, prompt_joint, read, rows)
from full_panel import project
from panel_diagnostic import exchangeable_laws

BATCH_SEED = 32719
EXACT = np.array([1., .4, .1])
SCALAR = np.array([1., .6, 0.])
J=np.arange(6)
C=np.array([1,5,10,10,5,1])
def likelihood(p):
    return C[:,None]*p[None,:]**J[:,None]*(1-p[None,:])**(5-J[:,None])

def fit(q,k):
    # Equally spaced initial probabilities, equal weights. Reflect each EM
    # update to preserve symmetry in the presence of floating point noise.
    r=np.r_[q,q[::-1]]/2
    p=(np.arange(k)+.5)/k
    pi=np.full(k,1/k)
    for i in range(30000):
        old=np.r_[p,pi]
        joint=likelihood(p)*pi
        responsibilities=joint/joint.sum(axis=1,keepdims=True)
        u=responsibilities*r[:,None]
        pi=u.sum(axis=0)
        p=(J@u)/(5*pi)
        p=(p+1-p[::-1])/2
        pi=(pi+pi[::-1])/2
        if np.max(np.abs(old-np.r_[p,pi]))<1e-11:
            break
    else:
        raise RuntimeError('EM failed to converge')
    joint=likelihood(p)*pi
    post=joint/joint.sum(1,keepdims=True)
    future=np.column_stack([(1-p)**2,2*p*(1-p),p*p])
    conditional=post[:3]@future
    close(conditional,post[5:2:-1]@future[:,::-1])
    return conditional,dict(components=k,steps=i+1,p=p.tolist(),weights=pi.tolist(),
         fitted_margins=(2*joint[:3].sum(1)).tolist())


def condition(q, target):
    """Extremal indistinguishable populations under both models at full retention."""
    _, y, w = q
    b = .25
    m1, m2 = .2*y+.3*w, w/10
    split = 2*m1
    out = {}
    def record(lo, hi):
        mid = (lo+hi)/2
        pred = np.array([1-split-mid,split,mid])
        close(pred.sum(),1.)
        assert min(pred)>-1e-10 and hi>=lo-1e-10
        return dict(c_interval=[lo,hi],predicted=pred.tolist(),radius=(hi-lo)/2,
                    tv=np.abs(pred-target).sum()/2)
    if 0 <= m1 <= b and m1*m1 <= m2 <= b*m1:
        L = m2*m2/m1 if m1 else 0.
        U = b*m2-(b*m1-m2)**2/(b-m1) if m1<b else b**3
        out['iid'] = record(m2+12*L,m2+12*U)
        # Direct integration against both discrete mixing distributions in z.
        for (u,v),c in zip([(0.,m2/m1 if m1 else 0.),
                            ((b*m1-m2)/(b-m1) if m1<b else b,b)],
                           out['iid']['c_interval']):
            a = (v-m1)/(v-u) if u<v else 1.
            p = (1-np.sqrt(np.maximum(0,1-4*np.array([u,v]))))/2
            pmf = likelihood(p)
            source = pmf[:3]+pmf[5:2:-1]
            new = np.column_stack([(1-p)**2,2*p*(1-p),p*p])
            joint = ((pmf[:3]*[a,1-a])@new + (pmf[5:2:-1]*[a,1-a])@new[:,::-1])
            close(source@[a,1-a],q)
            close(joint.sum(0),[1-split-c,split,c])
            close(EXACT@joint,EXACT*q)
            close(SCALAR@joint[:,2],w/10)
    lo, hi = max(0.,1.4*(w-y)), min(7*w/6,5-7*y-3.5*w)
    if lo<=hi:
        out['exchangeable'] = record(w/10+12*lo/35,w/10+12*hi/35)
        for t in (lo,hi):
            pi = np.array([1-1.4*y-.7*w-.2*t,1.4*(y-w)+t,2.1*w-1.8*t,t])
            assert min(pi)>-1e-10
            joint = np.einsum('i,ijk->jk',pi,exchangeable_laws())
            close(joint.sum(1),q)
            close(joint.sum(0)[2],w/10+12*t/35)
            close(EXACT@joint,EXACT*q)
            close(SCALAR@joint[:,2],w/10)
    return out


def scalar_test(mass):
    q, joint = mass[:,:,0], mass[:,:,1:]
    d = q@SCALAR
    obs = joint[:,:,2]@SCALAR/d
    pred = q[:,2]/10/d
    result = dict(coverage=d[0],extra_coverage=d[0]-q[0]@EXACT,
                  observed=obs[0],predicted=pred[0],error=pred[0]-obs[0])
    if len(mass)>1:
        result['signed_95'] = np.quantile((pred-obs)[1:],[.025,.975]).tolist()
    return result


def errors(mass, rule, models, *, subset=False):
    q, joint = mass[:,:,0], mass[:,:,1:]
    s = np.array(rule['policy'])
    d = (q@s)[:,None]
    obs = (s@joint)/d
    forecast = project((q@rule['decoder'])/d)
    pool = {'formula':forecast}
    pool.update({k:((q*s)@cond)/d for k,cond in models.items()})
    err = {k:np.abs(p-obs).sum(1)/2 for k,p in pool.items()}
    for p in pool.values():
        close(p.sum(1),1.)
    if subset:
        return dict(mean_tv={k:e.mean() for k,e in err.items()},
                    fraction_formula_lower={k:float((err['formula']<e).mean())
                                            for k,e in err.items() if k!='formula'})
    results = {}
    for k,e in err.items():
        r = dict(tv=e[0],predicted=pool[k][0].tolist())
        if len(e)>1 and k!='formula':
            r['formula_minus_model_95'] = np.quantile(
                (err['formula']-e)[1:],[.025,.975]).tolist()
        results[k] = r
    return results


def run(data,dpo,packets,wiki,results):
    refs = read(results/'curve_replay.json')
    policies = {k:refs['policies'][k] for k in ('exact','full')}
    out = {}
    for key,test,train,held,_ in rows(data,dpo,packets,wiki):
        items = [r for r in test if held[r['item']][0]>=2]
        if not items:
            continue
        if {r['group'] for r in train} & {r['group'] for r in test}:
            raise ValueError('Training and test prompts overlap')
        src = panels(*np.asarray([r['source'] for r in train]).T)
        hist = grouped((r['group'],p[:3]+p[5:2:-1]) for r,p in zip(train,src))
        train_hist = hist.mean(0)
        ref = refs['cohorts'][key]
        models = {'beta':predictors(ref['beta_alpha'])['fitted_beta']}
        fitted = {}
        for k in (3,5,9):
            name = f'EM{k}'
            models[name],fitted[name] = fit(train_hist,k)
            # Every symmetric model must recover its own retained histogram.
            h = np.array(fitted[name]['fitted_margins'])
            close((EXACT*h)@models[name],EXACT*h)
        prompts = prompt_joint(items,held)
        mass = aggregate(prompts,DRAWS if key in FOCUS else 0)
        close(mass[0,:,0],ref['histogram'])
        score = {}
        for k,r in policies.items():
            score[k] = errors(mass,r,models)
            close(score[k]['formula']['tv'],ref['rules'][k]['tv'])
            close(score[k]['beta']['tv'],ref['rules'][k]['beta_tv'])
        batches = {}
        if key in (FOCUS[0],FOCUS[3]):
            rng = np.random.default_rng(BATCH_SEED)
            for n in (25,100):
                small = np.stack([prompts[rng.choice(len(prompts),n,replace=False)].mean(0)
                                  for _ in range(DRAWS)])
                batches[str(n)] = {k:errors(small,r,models,subset=True)
                                   for k,r in policies.items()}
        out[key] = dict(train_prompts=len(hist),train_items=len(train),
                        train_hist=train_hist.tolist(),fitted=fitted,policies=score,
                        full_conditional=condition(mass[0,:,0],ref['rules']['full']['observed']),
                        only_joint=scalar_test(mass),batches=batches)
    if set(out)!=set(refs['cohorts']):
        raise ValueError('Unexpected cohorts')
    return dict(scope='Post hoc. All values are probabilities. Cohorts overlap. EM is a '
                      'binary adaptation of Liu et al. 2019 model M, fitting stage only. '
                      'No selection by test performance. Conditional intervals are included '
                      'only when the corresponding model can match the empirical histogram.',
                sampling='Equal prompts then equal eligible items, integrate panels, coins and pairs. '
                         'Paired central 95% ranges resample test prompts at fixed fits and workers '
                         'using curve_replay. Subsets sample prompts without replacement within '
                         'each draw and overlap across draws. No population inference from win rates.',
                batch_seed=BATCH_SEED,draws=DRAWS,scalar_rule=SCALAR.tolist(),cohorts=out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/acl-selection-replay')
    parser.add_argument('--dpo',type=Path,default=ROOT/'data/dpo')
    parser.add_argument('--packets',type=Path,default=ROOT/'data/community-transfer/packets')
    parser.add_argument('--wiki',type=Path,default=ROOT/'data/wiki')
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--out',type=Path,default=ROOT/'results/mixture_replay.json')
    args = parser.parse_args()
    report = run(args.data,args.dpo,args.packets,args.wiki,args.results)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
