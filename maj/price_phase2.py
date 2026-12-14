"""Post hoc two-phase control for fixed 32-vote scores, not an official implementation.

Each question receives k uniformly drawn slots without replacement. A lookup table
trained on other questions predicts the full score h and residual second moment M.
Complete with probability p = clip(scale*sqrt(M/remaining cost), .001, 1).
If audited, include the first k votes in the full score, returning h+(Y-h)/p.
Else return h. Conditional on the prefix this has mean Y and variance
(1/p - 1)*(Y-h)^2. Integrate the Bernoulli coin exactly and approximate only
the prefix distribution. Every prefix feature uses only the first k votes.

Run at repo root:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m maj.price_phase2 --offline --cache ../exp_idea4_gp_condorcet/data
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from . import price_transfer as pt
from .price_checks import inputs, target

ROOT=Path(__file__).resolve().parents[1]

KS=(2,4,6,8,10,12,14,16,20,24)
K=32
SEED=1482199
TRAIN=700
R=128
NUM=(K+1)**2
GOALS=('budget40','error045')

def truth(g,y):
    return np.array([target(v.tolist(),a.tolist()) for v,a in zip(g,y,strict=True)])

def features(g,y,t,ans,rng,ks):
    """Stratify by the largest agreeing correct and incorrect vote counts."""
    n=len(g)
    idx=rng.permuted(np.broadcast_to(np.arange(K,dtype=np.int32),(n,R,K)),axis=2)
    def get(a):
        return np.take_along_axis(a[:,None,:],idx,axis=2).reshape(n*R,K)
    G,Y,T=get(g),get(y),get(t)
    total=np.repeat(t.sum(1),R)
    ref=np.repeat(ans,R)
    row=np.arange(n*R)
    counts=np.zeros((n*R,130),dtype=np.uint8)
    c=np.zeros(n*R,dtype=int)
    w=c.copy()
    cost=c.copy()
    for j in range(max(ks)):
        # Class identities matter only for equality. Use a separate bin for missing slots.
        col=np.where(G[:,j]<0,129,G[:,j]+65*Y[:,j])
        counts[row,col]+=1
        v=np.where(G[:,j]>=0,counts[row,col],0)
        np.maximum(c,v,out=c,where=Y[:,j])
        np.maximum(w,v,out=w,where=~Y[:,j])
        cost+=T[:,j]
        if j+1 in ks:
            yield j+1,c*(K+1)+w,ref,cost.copy(),total-cost

def group(a,w):
    return np.bincount(a,weights=w,minlength=NUM)/R

def fit(a,z,rem):
    n=group(a,None)
    u=group(a,z)
    h=(u+.5)/(n+1.)
    mse=(group(a,(z-h[a])**2)+.025)/(n+1.)
    cost=(group(a,rem)+rem.mean())/(n+1.)
    return h,np.sqrt(mse/cost)

def prob(s,w):
    return np.minimum(1.,np.maximum(.001,s*w))

def metrics(a,z,prefix,rem,h):
    return np.array([prefix.sum()/R,rem.sum()/R]),group(a,rem),group(a,(z-h[a])**2)

def score(stats,p,n):
    bill,cost,err=stats
    return float((bill[0]+cost@p)/bill.sum()),float((err@(1./p-1.))/n)

def tune(g,y,t,rng):
    ans=truth(g,y)
    best={}
    trials=[]
    for k,a,z,b,d in features(g,y,t,ans,rng,KS):
        fitq=slice(None,TRAIN*R)
        val=slice(TRAIN*R,None)
        h,w=fit(a[fitq],z[fitq],d[fitq])
        stats=metrics(a[val],z[val],b[val],d[val],h)
        for objective in GOALS:
            if objective=='budget40' and k>=K*.40:
                continue
            lo,hi=0.,2./w.min()
            for _ in range(60):
                mid=(lo+hi)/2
                cost,var=score(stats,prob(mid,w),len(g)-TRAIN)
                if (cost<.40 if objective=='budget40' else var>pt.LIMIT):
                    lo=mid
                else:
                    hi=mid
            p=prob(hi,w)
            cost,var=score(stats,p,len(g)-TRAIN)
            rank=var if objective=='budget40' else cost
            rec=dict(k=k,objective=objective,val_cost=cost,val_rmse_pp=100*np.sqrt(var/pt.SIZE))
            trials.append(rec)
            if objective not in best or rank<best[objective][0]:
                best[objective]=(rank,rec,h,p)
    return best,trials

def evaluate(g,y,t,best,rng,cell):
    ans=truth(g,y)
    assert abs(100*ans.mean()-cell['target_pct'])<1.e-9 and t.sum()==cell['full_tokens']
    result={}
    ks=sorted({item[1]['k'] for item in best.values()})
    for k,a,z,b,d in features(g,y,t,ans,rng,ks):
        for obj,(_,rec,h,p) in best.items():
            if rec['k']!=k:
                continue
            est=h[a]
            pi=p[a]
            corrected=est+(z-est)/pi
            assert np.allclose((1.-pi)*est+pi*corrected,z,atol=1e-11,rtol=0.)
            v=(1.-pi)*(est-z)**2+pi*(corrected-z)**2
            rawcost=(b+pi*d).reshape(-1,R).sum(0)/t.sum()
            rawvar=v.reshape(-1,R).mean(0)
            cost,var=score(metrics(a,z,b,d,h),p,len(g))
            assert np.allclose([cost,var],[rawcost.mean(),rawvar.mean()],atol=1e-9,rtol=0.)
            result[obj]=dict(saving_pct=100*(1-cost),rmse_pp=100*np.sqrt(var/pt.SIZE),
                             tokens=cost*t.sum(),rep_var=rawvar,rep_cost=rawcost)
    return result

def summary(cells):
    out={}
    for key in GOALS:
        items=[row[key] for row in cells]
        repvar=np.mean([row['rep_var'] for row in items],0)
        repcost=np.mean([row['rep_cost'] for row in items],0)
        rmse=100*np.sqrt(repvar.mean()/pt.SIZE)
        out[key]=dict(saving_pct=100*(1-repcost.mean()),rmse_pp=rmse,
           mc_se_saving_pp=100*repcost.std(ddof=1)/np.sqrt(R),
           mc_se_rmse_pp=rmse*repvar.std(ddof=1)/(2*repvar.mean()*np.sqrt(R)),
           passed=sum(bool(row['rmse_pp']<=.5 and row['saving_pct']>=25) for row in items))
    return out

def main(args):
    refbytes=(ROOT/'results/maj/price_transfer.json').read_bytes()
    ref=json.loads(refbytes)
    loc,files=pt.paths(args)
    ids,split=pt.indices(loc)
    assert split==ref['split'] and ref['files']==files
    out=dict(scope=__doc__,split=split,seed=SEED,prefix_draws=R,train=TRAIN,
       reference_sha256=sha256(refbytes).hexdigest(),models={},
       caveats='Post hoc. Headline costs exclude calibration. MC SE covers prefix simulation only, conditional on fitted policies. No wall time inference.')
    allrows=[]
    for ix,model in enumerate(pt.MODELS):
        g,y,t,_=inputs(loc[model],ids)
        cal=(slice(None,pt.CAL),slice(None,K))
        policies,trials=tune(g[cal],y[cal],t[cal],np.random.default_rng([SEED,ix,0]))
        cal_t=int(t[cal].sum())
        assert cal_t==ref['models'][model]['calibration_tokens']
        obj=dict(calibration_tokens=cal_t,trials=trials,chosen={k:m[1] for k,m in policies.items()},cells=[])
        rows=obj['cells']
        for start in (0,K):
            for j,cell in enumerate(ref['models'][model]['blocks']['original'+str(start)]['cells']):
                i=pt.CAL+j*pt.SIZE
                idx=(slice(i,i+pt.SIZE),slice(start,start+K))
                rng=np.random.default_rng([SEED,ix,start+1,j])
                row=evaluate(g[idx],y[idx],t[idx],policies,rng,cell)
                row.update(start=start,index=j,full_tokens=cell['full_tokens'])
                rows.append(row)
        obj['summary']=summary(rows)
        for key in GOALS:
            obj['summary'][key]['net_first6000_saving_pct']=100*(1-(sum(x[key]['tokens'] for x in rows[:12])+cal_t)/sum(x['full_tokens'] for x in rows[:12]))
        print(model,obj['chosen'],obj['summary'],flush=True)
        out['models'][model]=obj
        allrows.extend(rows)
    out['summary']=summary(allrows)
    for row in allrows:
        for key in GOALS:
            del row[key]['rep_cost'],row[key]['rep_var']
    print(out['summary'],flush=True)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/price_phase2.json')
    main(p.parse_args())
