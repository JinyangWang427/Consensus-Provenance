"""Cross-check PRICE two-phase archives, GLIDE and the fitted stopping paths.

Uses independent counters and root solving. Reads the reference phase2 archive
without importing the implementation it audits. See cost_opt.md.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import cost_opt as co
from .cost_opt import ROOT, K, R, SIZE, pt, inputs


def match_glide(sampler):
    """Independently evaluate Proposition 2 on discrete covariate sets."""
    rng=np.random.default_rng(15432)
    max_diff=0.
    for trial in range(20):
        y=rng.binomial(1,.5,700)
        u=rng.choice(np.array([.001,.025,.108,.252,.317,.501,.850]),size=500)
        cg=1+trial
        ch=K-cg
        p,_=sampler.fit(y).sample(u,ch,cg,len(u)*K,random_seed=trial)
        values=np.unique(u)
        variance=y.var(ddof=1)
        options=[]
        for tau in values:
            confident=(u<=tau)
            diff=variance-(u[confident]@u[confident])/len(u)
            scale=1./tau
            if diff>0:
                scale=min(scale, np.sqrt((cg/ch+1.-confident.mean())/diff))
            prob=np.ones(len(u))
            prob[confident]=scale*u[confident]
            objective=(cg+ch*prob.mean())*(variance+np.mean(u**2*(1./prob-1.)))
            options.append((objective,prob))
        predicted=min(options,key=lambda row:row[0])[1]
        max_diff=max(max_diff,abs(p-predicted).max())
    assert max_diff<1.e-12
    return float(max_diff)


def check_path(x,g,y,t,seed,fit,plans,choices):
    # Generate the actual order again, then read one slot at a time until stop.
    # The scalar callback sees only prefix tags, grades and current token counts.
    rng=np.random.default_rng(seed)
    order=rng.permuted(np.broadcast_to(np.arange(K,dtype=np.int32),(len(g),R,K)),axis=2)
    checked=0
    for design in choices.values():
        stop=plans[:,:,design['step']]
        h,w,bill,depth=co.terminal(x,fit,stop)
        p=co.audit(design['scale'],w)
        for i in range(len(g)):
            for rep in (0,1):
                v=i*R+rep
                c=[{},{}]
                paid=0
                for j,slot in enumerate(order[i,rep]):
                    tag=g[i,slot]
                    grade=int(y[i,slot])
                    if tag>=0:
                        c[grade][tag]=c[grade].get(tag,0)+1
                    st=max(c[1].values(),default=0)*(K+1)+max(c[0].values(),default=0)
                    paid+=t[i,slot]
                    if stop[j,st]:
                        break
                assert j==depth[v] and paid==bill[v]
                if j<K-1:
                    assert h[v]==fit.h[j,st]
                    ip=design['scale']*(fit.mse[j,st]/fit.cost[j,st])**.5
                    assert abs(p[v]-min(1.,max(.001,ip)))<1.e-12
                else:
                    assert p[v]==1. and h[v]==x.ans[v]
                checked+=1
    return checked


def phase_metrics(x,fit,k,scale):
    j=k-1
    loc=j,x.state[j]
    p=np.clip(scale*np.sqrt(fit.mse[loc]/fit.cost[loc]),.001,1.)
    # Integrate the two outcomes without calling the variance helper.
    low=fit.h[loc]
    high=low+(x.ans-low)/p
    var=((1-p)*np.square(low-x.ans)+p*np.square(high-x.ans)).mean()
    price=((1-p)*x.bill[j]+p*x.bill[-1]).sum()/x.bill[-1].sum()
    return price,100*np.sqrt(var/SIZE)


def audit_phase2(model,ref,g,y,t):
    seed=ref['seed']
    rec=ref['models'][pt.MODELS[model]]
    sl=slice(None,pt.CAL),slice(None,K)
    x=co.replay(g[sl],y[sl],t[sl],[seed,model,0])
    fit=co.learn(x.subset(0,co.TRAIN))
    val=x.subset(co.TRAIN,pt.CAL)
    errors=[]
    scales={}
    for trial in rec['trials']:
        k=trial['k']
        goal=trial['objective']
        pos,cap=(0,.4) if goal=='budget40' else (1,.45)
        scale=brentq(lambda s:phase_metrics(val,fit,k,s)[pos]-cap,0.,1.e8,xtol=1.e-12)
        cost,rmse=phase_metrics(val,fit,k,scale)
        errors.extend([100*abs(cost-trial['val_cost']),abs(rmse-trial['val_rmse_pp'])])
        scales[k,goal]=scale
    for goal,chosen in rec['chosen'].items():
        candidates=[trial for trial in rec['trials'] if trial['objective']==goal]
        key='val_rmse_pp' if goal=='budget40' else 'val_cost'
        assert chosen==min(candidates,key=lambda v:v[key])
    for cell in rec['cells']:
        start,b=cell['start'],cell['index']
        i=pt.CAL+b*SIZE
        sl=slice(i,i+SIZE),slice(start,start+K)
        x=co.replay(g[sl],y[sl],t[sl],[seed,model,start+1,b])
        for goal,chosen in rec['chosen'].items():
            k=chosen['k']
            cost,rmse=phase_metrics(x,fit,k,scales[k,goal])
            errors.extend([abs(100*(1-cost)-cell[goal]['saving_pct']),abs(rmse-cell[goal]['rmse_pp'])])
    assert max(errors)<1.e-8
    return float(max(errors))


def paired(a,b):
    # Resample whole prompt blocks, preserving the model and slot pairing.
    def arrays(src,method):
        v=[]
        for model in pt.MODELS:
            m=src['models'][model]
            if 'cells' in m:
                cells=m['cells']
            else:
                cells=sum([m['blocks']['original'+str(start)]['cells'] for start in (0,K)],[])
            assert len(cells)==24
            v.extend([[c['methods'][method]['saving_pct'],c['methods'][method]['rmse_pp']**2] for c in cells])
        return np.array(v).reshape(4,12,2).mean(0)
    def f(v):
        return np.stack([v[...,0],np.sqrt(v[...,1])],axis=-1)
    ix=np.random.default_rng(103906).integers(0,12,(10000,12))
    out={}
    for arm in ('adaptive','glide'):
        for goal in co.GOALS:
            name=arm+'_'+goal
            left=arrays(a,'combined')
            right=arrays(b,name)
            point=f(left.mean(0))-f(right.mean(0))
            diff=f(left[ix].mean(1))-f(right[ix].mean(1))
            ci=np.percentile(diff,[2.5,97.5],axis=0)
            out[name]={k:dict(delta_pp=point[j],percentile95_pp=ci[:,j].tolist())
                       for j,k in enumerate(('saving','rmse'))}
    return out


def main(args):
    sampler,_=co.check_wheel(args.wheel)
    def read(name):
        return (ROOT/'results/maj'/name).read_bytes()
    primary,active,phase=[read(name) for name in ('price_transfer.json','cost_opt.json','price_phase2.json')]
    ref,other,prior=map(json.loads,[primary,active,phase])
    loc,files=pt.paths(args)
    ids,split=pt.indices(loc)
    assert split==ref['split']==prior['split']==other['split'] and files==ref['files']
    assert sha256(primary).hexdigest()==prior['reference_sha256']==other['reference_sha256']
    results=dict(cost_opt_sha256=sha256(active).hexdigest(),price_phase2_sha256=sha256(phase).hexdigest(),
                 glide_max_abs_diff=match_glide(sampler),scalar_adaptive_paths=0,phase2_max_diff_pp={},
                 paired_note='Fixed combined minus comparison, 10000 paired resamples of 12 prompt groups, seed 103906. Conditional on fitted policies, observed answer pools and simulated prefixes. No simultaneous coverage.',
                 paired=paired(ref,other))
    for m,model in enumerate(pt.MODELS):
        obj=other['models'][model]
        g,y,t,_=inputs(loc[model],ids)
        results['phase2_max_diff_pp'][model]=audit_phase2(m,prior,g,y,t)
        sl=slice(None,pt.CAL),slice(None,K)
        x=co.replay(g[sl],y[sl],t[sl],[co.SEED,m,0])
        tr=x.subset(0,co.TRAIN)
        fit=co.learn(tr)
        plans=co.schedules(tr,fit)
        for start in (0,K):
            for b in range(12):
                i=pt.CAL+b*SIZE
                seed=[co.SEED,m,2,start,b]
                sl=slice(i,i+SIZE),slice(start,start+K)
                x=co.replay(g[sl],y[sl],t[sl],seed)
                results['scalar_adaptive_paths']+=check_path(x,g[sl],y[sl],t[sl],seed,fit,plans,obj['chosen']['adaptive'])
        print(model,results['phase2_max_diff_pp'][model],flush=True)
    print(results,flush=True)
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--wheel',type=Path,default=ROOT/'data/maj/cost_opt'/co.WHEEL)
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/cost_opt_checks.json')
    main(p.parse_args())
