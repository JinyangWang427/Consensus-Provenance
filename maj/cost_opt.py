"""Unmodified GLIDE sampling and an adaptive fixed-population control.

See cost_opt.md for the offline command, adaptations, and study limitations.
All fit and model-selection decisions use the first 1000 PRICE prompts, slots
1-32 only. The comparison was added after reading existing PRICE results.
"""
import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import scipy

from . import price_transfer as pt
from .price_checks import inputs, target

ROOT = Path(__file__).resolve().parents[1]
WHEEL = 'glide_py-0.7.0-py3-none-any.whl'
GLIDE_SHA = '48333c827748681a52349272842620770f6b0fa47ccee3dd55b6ca2722b99b98'
R, TRAIN, SEED = 128, 700, 793913
K, SIZE = pt.K, pt.SIZE
S = (K+1)**2
FIXED = (2,4,6,8,10,12,14,16,20,24,28)
GOALS = ('budget40','error045')
PRICE_GRID = np.geomspace(.003, 10., 25)


def check_wheel(path):
    if sha256(path.read_bytes()).hexdigest()!=GLIDE_SHA:
        raise ValueError('Unexpected glide-py wheel')
    sys.path.insert(0,str(path.resolve()))
    import glide
    from glide.estimators import ASIMeanEstimator
    from glide.samplers import CostOptimalSampler
    assert str(path.resolve()) in glide.__file__
    return CostOptimalSampler(), ASIMeanEstimator()


@dataclass
class Replay:
    # Rows ordered by question and then by independent random permutation.
    state: np.ndarray
    bill: np.ndarray
    ans: np.ndarray
    n: int

    def subset(self,start,end):
        ix = slice(start*R,end*R)
        return Replay(self.state[:,ix], self.bill[:,ix], self.ans[ix], end-start)


def replay(g,y,t,seed):
    """Precompute prefix features without using class numbers as values."""
    n=len(g)
    assert g.shape==t.shape==y.shape==(n,K)
    assert np.all((g>=-1)&(g<64)) and not y[g<0].any()
    rng=np.random.default_rng(seed)
    order=rng.permuted(np.broadcast_to(np.arange(K,dtype=np.int32),(n,R,K)),axis=2)
    # Max multiplicity by grade. An invalid response contributes only to spend.
    def read(a):
        return np.take_along_axis(a[:,None,:],order,axis=2).reshape(-1,K).T.copy()
    groups,good,fees=read(g),read(y),read(t)
    counters=np.zeros((n*R,2,65),dtype=np.uint8)
    top=np.zeros((2,n*R),dtype=np.int32)
    state=np.empty((K,n*R),dtype=np.int32)
    row=np.arange(n*R)
    for j in range(K):
        mark=good[j].astype(int)
        tag=(row,mark,groups[j]+1)
        counters[tag]+=1
        count=np.where(groups[j]<0,0,counters[tag])
        top[mark,row]=np.maximum(top[mark,row],count)
        state[j]=top[1]*(K+1)+top[0]
    bill=np.cumsum(fees,axis=0,dtype=np.int32)
    totals=counters[:,:,1:].sum(1)
    winners=(totals==totals.max(1,keepdims=True))
    positive=(winners*counters[:,1,1:]).sum(1)
    ans=positive/np.maximum(1,(totals*winners).sum(1))
    exact=np.array([target(x.tolist(),z.tolist()) for x,z in zip(g,y,strict=True)])
    assert np.array_equal(ans,np.repeat(exact,R))
    assert np.array_equal(bill[-1],np.repeat(t.sum(1),R))
    return Replay(state,bill,ans,n)


@dataclass
class Fit:
    h: np.ndarray
    mse: np.ndarray
    cost: np.ndarray
    freq: np.ndarray
    normalizer: float


def learn(x):
    """Use the same one-prompt regularizer as price_phase2."""
    rows=[]
    for j in range(K-1):
        state=x.state[j]
        def group(v):
            return np.bincount(state,weights=v,minlength=S)/R
        mass=group(None)
        h=(group(x.ans)+.5)/(mass+1)
        mse=(group((x.ans-h[state])**2)+.025)/(mass+1)
        rem=x.bill[-1]-x.bill[j]
        cost=(group(rem)+rem.mean())/(mass+1)
        rows.append([h,mse,cost,mass])
    return Fit(*np.stack(rows,axis=1), x.bill[-1].mean())


def schedules(x,fit):
    """Fitted backward recursion. Freeze a map from each prefix state to stop/read.
    Reading one more slot costs its observed length on the training split.
    The full score is available after all 32 slots with zero residual variance.
    """
    from scipy.sparse import csr_matrix
    # Each transition increments one maximum by one, or neither.
    lam=PRICE_GRID[None,:]
    nxt=np.zeros((S,len(PRICE_GRID)))
    stop=np.zeros((K,S,len(PRICE_GRID)),dtype=bool)
    stop[-1]=True
    for j in reversed(range(K-1)):
        a,b=x.state[j:j+2]
        weights=np.ones(len(a))/R
        transitions=csr_matrix((weights,(a,b)),shape=(S,S))
        mass=fit.freq[j,:,None]
        next_cost=np.bincount(a,weights=x.bill[j+1]-x.bill[j],minlength=S)/R
        cont=(transitions@nxt + lam*next_cost[:,None]/fit.normalizer)/np.maximum(mass,1.e-12)
        u=fit.mse[j,:,None]
        c=fit.cost[j,:,None]/fit.normalizer
        p=np.clip(np.sqrt(u/(lam*c)),.001,1.)
        now=u*(1./p-1.)+lam*p*c
        # A state never seen at training time defaults to reading one more.
        stop[j]=(mass>0)&(now<cont)&(p<1.)
        nxt=np.where(stop[j],now,cont)
    return stop


def select_stop(x,stop):
    """First true state on each path. Last column is always eligible."""
    idx=np.arange(x.state.shape[1])
    depth=np.argmax(stop[np.arange(K)[:,None],x.state],axis=0)
    return depth,x.state[depth,idx],x.bill[depth,idx]


def terminal(x,fit,stop):
    j,a,bill=select_stop(x,stop)
    early=j<K-1
    h=x.ans.copy()
    weight=np.zeros(len(h))
    loc=j[early],a[early]
    h[early]=fit.h[loc]
    weight[early]=np.sqrt(fit.mse[loc]/fit.cost[loc])
    return h,weight,bill,j


def audit(scale,w):
    # w=0 iff the terminal state already read all 32 responses.
    return np.where(w>0,np.clip(scale*w,.001,1.),1.)


def tune_dp(x,fit,policies):
    """Choose stopping schedule and audit scale by validation risk/cost."""
    trials=[]
    chosen={}
    for i,penalty in enumerate(PRICE_GRID):
        stop=policies[:,:,i]
        h,w,bill,j=terminal(x,fit,stop)
        # Compress repeated prefix states for one-dimensional searches.
        weights,idx=np.unique(w,return_inverse=True)
        remaining=np.bincount(idx,weights=x.bill[-1]-bill)
        squared=np.bincount(idx,weights=(h-x.ans)**2)
        def measure(scale):
            p=audit(scale,weights)
            return (bill.sum()+remaining@p)/x.bill[-1].sum(), squared@(1./p-1.)/len(h)
        for key in GOALS:
            if key=='budget40' and measure(0.)[0]>.4:
                continue
            lo,hi=0.,2./weights[weights>0].min() if np.any(weights) else 1.
            for _ in range(55):
                mid=(lo+hi)/2.
                cost,var=measure(mid)
                if (cost<.4 if key=='budget40' else var>pt.LIMIT):
                    lo=mid
                else:
                    hi=mid
            cost,var=measure(hi)
            rank=var if key=='budget40' else cost
            record=dict(goal=key,penalty=float(penalty),step=i,scale=hi,
                        val_cost=cost,val_rmse_pp=100*np.sqrt(var/SIZE))
            trials.append(record)
            if key not in chosen or rank<chosen[key][0]:
                chosen[key]=(rank,record)
    assert set(chosen)==set(GOALS)
    return {k:v[1] for k,v in chosen.items()},trials


def native(x,fit,sampler,k,reps,seed):
    """Call GLIDE independently for each finite group and prefix permutation."""
    a=x.state[k-1].reshape(x.n,R)[:,:reps]
    u=np.sqrt(fit.mse[k-1,a])
    p,xi=np.empty_like(u),np.empty_like(u)
    for r in range(reps):
        # A nonbinding ceiling keeps all questions in the fixed population.
        # Uniform orders make k : (32-k) the ex ante expected cost ratio.
        p[:,r],xi[:,r]=sampler.sample(u[:,r],y_true_cost=K-k,y_proxy_cost=k,
                                      max_cost=x.n*K,random_seed=[*seed,r,k])
    assert np.isfinite(xi).all() and np.all((p>0)&(p<=1))
    return fit.h[k-1,a],p,xi


def tune_native(x,fit,sampler,seed):
    trials=[]
    # The sampler chooses its own probability scale. Select only the depth.
    m=16
    def first(a):
        return a.reshape(x.n,R)[:,:m]
    for k in FIXED:
        h,p,_=native(x,fit,sampler,k,m,seed)
        v=((first(x.ans)-h)**2*(1./p-1.)).mean()
        cost=(first(x.bill[k-1])+p*first(x.bill[-1]-x.bill[k-1])).sum()/first(x.bill[-1]).sum()
        trials.append(dict(k=k,val_cost=cost,val_rmse_pp=100*np.sqrt(v/SIZE)))
    affordable=[t for t in trials if t['val_cost']<=.4]
    accurate=[t for t in trials if t['val_rmse_pp']<=.45]
    # Include full scoring as a fallback when no pilot meets the risk cap.
    assert affordable
    selected=dict(budget40=min(affordable,key=lambda t:t['val_rmse_pp']),
                  error045=min(accurate+[dict(k=K,val_cost=1.,val_rmse_pp=0.)],key=lambda t:t['val_cost']))
    return selected,trials


def evaluate(x,fit,sampler,estimator,policies,choices,seed):
    out={}
    for arm in ('glide','adaptive'):
        for goal,selection in choices[arm].items():
            if arm=='adaptive':
                h,w,bill,j=terminal(x,fit,policies[:,:,selection['step']])
                p=audit(selection['scale'],w)
                xi=(np.random.default_rng(seed).random(len(p))<p).astype(float)
            else:
                k=selection['k']
                j=np.full(len(x.ans),k-1,dtype=int)
                bill=x.bill[k-1]
                if k<K:
                    h,p,xi=[u.ravel() for u in native(x,fit,sampler,k,R,seed)]
                else:
                    h=x.ans.copy()
                    p=xi=np.ones_like(h)
            v=(x.ans-h)**2*(1./p-1.)
            z=h+(x.ans-h)/p
            assert np.allclose((1.-p)*h+p*z,x.ans,rtol=0.,atol=1.e-12)
            assert np.allclose((1.-p)*(h-x.ans)**2+p*(z-x.ans)**2,v,rtol=0.,atol=1.e-10)
            first=slice(None,None,R)
            max_delta=None
            if np.any(p[first]<1.):
                observed=np.where(xi[first]>0,x.ans[first],np.nan)
                result=estimator.estimate(observed,h[first],p[first],power_tuning=False)
                empirical=np.where(xi[first]>0,z[first],h[first])
                max_delta=abs(result.mean-empirical.mean())
                assert max_delta<1.e-12
            price=bill+p*(x.bill[-1]-bill)
            repvar=v.reshape(x.n,R).mean(0)
            repcost=price.reshape(x.n,R).mean(0)/x.bill[-1].mean()
            out[arm+'_'+goal]=dict(saving_pct=100*(1.-repcost.mean()),rmse_pp=100*np.sqrt(repvar.mean()/SIZE),
                                      mean_prefix=(j+1).mean(),mean_full_rate=p.mean(),min_probability=p.min(),
                                      asi_abs_diff=max_delta,repvar=repvar,repcost=repcost)
    return out


def aggregate(cells):
    out={}
    for name in cells[0]['methods']:
        rows=[c['methods'][name] for c in cells]
        rv=np.mean([r['repvar'] for r in rows],0)
        rc=np.mean([r['repcost'] for r in rows],0)
        e=100*np.sqrt(rv.mean()/SIZE)
        out[name]=dict(saving_pct=100*(1-rc.mean()),rmse_pp=e,
                       mean_prefix=np.mean([r['mean_prefix'] for r in rows]),
                       full_rate=np.mean([r['mean_full_rate'] for r in rows]),
                       passed=sum(bool(r['saving_pct']>=25 and r['rmse_pp']<=.5) for r in rows),
                       mc_se_saving_pp=100*rc.std(ddof=1)/np.sqrt(R),
                       mc_se_rmse_pp=e*rv.std(ddof=1)/(2*max(rv.mean(),1.e-20)*np.sqrt(R)))
    return out


def main(args):
    sampler,estimator=check_wheel(args.wheel)
    src=(ROOT/'results/maj/price_transfer.json').read_bytes()
    ref=json.loads(src)
    loc,files=pt.paths(args)
    ids,split=pt.indices(loc)
    assert split==ref['split'] and files==ref['files']
    out=dict(reference_sha256=sha256(src).hexdigest(),seed=SEED,prefix_replicates=R,
             numpy=np.__version__,scipy=scipy.__version__,glide_wheel=WHEEL,glide_sha256=GLIDE_SHA,
             split=split,models={},source='https://arxiv.org/abs/2506.07949',
             context='Post hoc on PRICE. GLIDE is a third-party implementation. The adaptive schedule is our fixed-population variant. Headline savings exclude calibration. Prefix MC SE conditional on fit.')
    all_cells=[]
    for m,model in enumerate(pt.MODELS):
        g,y,t,_=inputs(loc[model],ids)
        sl=slice(None,pt.CAL),slice(None,K)
        cal=replay(g[sl],y[sl],t[sl],[SEED,m,0])
        tr,val=cal.subset(0,TRAIN),cal.subset(TRAIN,pt.CAL)
        fit=learn(tr)
        sampler.fit(tr.ans[::R])
        policies=schedules(tr,fit)
        chosen,trials={},{}
        chosen['adaptive'],trials['adaptive']=tune_dp(val,fit,policies)
        chosen['glide'],trials['glide']=tune_native(val,fit,sampler,[SEED,m,1])
        print(model,chosen,flush=True)
        obj=out['models'][model]=dict(chosen=chosen,trials=trials,
            calibrated_sha256=sha256(fit.h.astype('<f8').tobytes()+fit.mse.astype('<f8').tobytes()+
                  fit.cost.astype('<f8').tobytes()+policies.tobytes()).hexdigest(),cells=[])
        cal_t=int(t[sl].sum())
        assert cal_t==ref['models'][model]['calibration_tokens']
        for start in (0,K):
            for b,cell in enumerate(ref['models'][model]['blocks']['original'+str(start)]['cells']):
                i=pt.CAL+b*SIZE
                sl=slice(i,i+SIZE),slice(start,start+K)
                x=replay(g[sl],y[sl],t[sl],[SEED,m,2,start,b])
                assert abs(100*x.ans.mean()-cell['target_pct'])<1.e-9
                assert int(t[sl].sum())==cell['full_tokens']
                methods=evaluate(x,fit,sampler,estimator,policies,chosen,[SEED,m,3,start,b])
                obj['cells'].append(dict(start=start,index=b,full_tokens=cell['full_tokens'],methods=methods))
        obj['summary']=aggregate(obj['cells'])
        first=obj['cells'][:12]
        for name,summary in obj['summary'].items():
            saved=sum(r['methods'][name]['saving_pct']*r['full_tokens'] for r in first)
            summary['net_first6000_saving_pct']=(saved-100*cal_t)/sum(r['full_tokens'] for r in first)
        print(model,obj['summary'],flush=True)
        all_cells.extend(obj['cells'])
    out['summary']=aggregate(all_cells)
    for cell in all_cells:
        for v in cell['methods'].values():
            del v['repvar'],v['repcost']
    print(out['summary'],flush=True)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--wheel',type=Path,default=ROOT/'data/maj/cost_opt'/WHEEL)
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/cost_opt.json')
    main(p.parse_args())
