"""Compare sealed panel forecasts to pairs of distinct reserved people."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from wiki_forecast import ONE,TWO,K,J,FOLD,panels,predictors,source,stats,forecast

REPS=2000
SEED=792881
REPARTS=200
LIMIT=.02


def roster(ballots, keys):
    workers=sorted({person for item in keys for person in ballots[item]})
    index={w:i for i,w in enumerate(workers)}
    triples=[(r,index[w],int(b)) for r,k in enumerate(keys) for w,b in ballots[k].items()]
    row,col,yes=map(np.asarray,zip(*triples))
    if not set(yes)<={0,1}:
        raise ValueError('Invalid voter')
    shape=(len(keys),len(workers))
    return (csr_matrix((yes,(row,col)),shape=shape,dtype=float),
            csr_matrix((1-yes,(row,col)),shape=shape,dtype=float))


def reference(yes,no,x):
    # Weighted unordered draws of distinct people. Work with twice the pair mass.
    a,b=yes@x,no@x
    aa=a*a-yes@(x*x)
    bb=b*b-no@(x*x)
    ab=2*a*b
    den=aa+bb+ab
    if np.min(den)<=0:
        raise ValueError('Need two distinct reserved votes')
    return aa/den,ab/den,bb/den,a/(a+b)


def messages(p):
    # Per item each row contains joint masses before normalizing for release.
    def wins(accept):
        return (p[:,:3]@accept, p[:,3:]@accept[::-1])
    a,b=wins(TWO)
    x,y=wins(ONE)
    return a,b,x,y,(p@FOLD)*TWO,(p[:,[0,5]].sum(1)+.8*p[:,[1,4]].sum(1))


def aggregate(msg, votes, weights):
    a,b,x,y,h,one=msg
    aa,ab,bb,p=votes
    # weights has items along axis 0 and independent resamples along axis 1.
    hist=weights.T@h
    den=hist.sum(1)
    def tot(m,u):
        return (weights*u).T@m
    true=np.stack([tot(a,bb)+tot(b,aa),tot(a+b,ab),tot(a,aa)+tot(b,bb)],axis=1)
    delta=weights.T@(one-x)-tot(y-x,p)
    return hist/den[:,None],true/den[:,None],delta/(weights.T@(x+y))


def tv(a,b):
    return .5*np.abs(a-b).sum(axis=-1)


def summary(hist,actual,error,methods):
    r=tv(hist,actual)
    return {'q95_tv':float(np.quantile(r,.95)), 'tv_central':np.quantile(r,[.025,.975]).tolist(),
            'component_error_95':np.quantile(hist-actual,[.025,.975],axis=0).T.tolist(),
            'one_signed_error_95':np.quantile(error,[.025,.975]).tolist(),
            'hidden_minus_baseline_tv_95':{n:np.quantile(r-tv(hist@v,actual),[.025,.975]).tolist()
                                          for n,v in methods.items() if n!='hidden_two'}}


def cohort(rows,held,seal):
    rng=np.random.default_rng(SEED)
    n=len(rows)
    if any(r['held_n']!=len(held[r['item']]) for r in rows):
        raise ValueError('Roster mismatch')
    yes,no=roster(held,[r['item'] for r in rows])
    num=yes.shape[1]
    msg=messages(stats(rows))
    methods=predictors(seal['a'])
    ref=reference(yes,no,np.ones((num,1)))
    h,o,e=aggregate(msg,ref,np.ones((n,1)))
    for k,v in methods.items():
        np.testing.assert_allclose(h[0]@v,seal['predictions'][k],rtol=0,atol=1e-12)
    np.testing.assert_allclose(o.sum(),1.)
    out={'items':n,'workers':num,'coverage':seal['coverage'],'observed':o[0].tolist(),
         'one_observed':float(seal['one_support']-e[0]),'one_signed_error':float(e[0]),
         'tv':{k:float(tv(h[0]@v,o[0])) for k,v in methods.items()}}
    for method in ('comments','crossed'):
        samples=[]
        for _ in range(REPS//25):
            if method=='crossed':
                x=reference(yes,no,rng.exponential(size=(num,25)))
                w=rng.exponential(size=(n,25))
            else:
                x=ref
                draw=rng.integers(0,n,size=(25,n))
                w=np.stack([np.bincount(row,minlength=n) for row in draw],1).astype(float)
            samples.append(aggregate(msg,x,w))
        out[method]=summary(*[np.concatenate(a,axis=0) for a in zip(*samples)],methods)
    out['within_tolerance']=max(out['tv']['hidden_two'],out['comments']['q95_tv'],
                                out['crossed']['q95_tv'])<LIMIT
    return out


def reassign(workers):
    # Re-form source and reserved pools globally for each partition, then re-test eligibility.
    rng=np.random.default_rng(SEED+61)
    yes,no=roster(workers,sorted(workers))
    total=(yes+no)
    n=np.asarray(total.sum(axis=1)).ravel()
    y=np.asarray(yes.sum(axis=1)).ravel()
    results=[]
    for _ in range(REPARTS):
        partition=(rng.random(yes.shape[1])<1/3).astype(float)
        t,u=total@partition,yes@partition
        use=(t>=2)&(n-t>=5)
        m=messages(panels((n-t)[use],(y-u)[use]))
        a,b=u[use,None],(t-u)[use,None]
        d=(a+b)*(a+b-1)
        votes=(a*(a-1)/d,2*a*b/d,b*(b-1)/d,a/(a+b))
        h,o,e=aggregate(m,votes,np.ones((int(use.sum()),1)))
        results.append([float(use.sum()),float(tv(h,o)[0]),float(e[0])])
    vals=np.array(results)
    return {'repetitions':REPARTS,'test_size_range':np.quantile(vals[:,0],[0,1]).tolist(),
            'tv_q025_q50_q95_q975':np.quantile(vals[:,1],[.025,.5,.95,.975]).tolist(),
            'point_below_limit':int((vals[:,1]<LIMIT).sum()),
            'one_signed_error_95':np.quantile(vals[:,2],[.025,.975]).tolist()}


def run(data,path):
    seal=json.loads(path.read_text())
    recomputed=forecast(data/'source.jsonl')
    for name,co in recomputed['cohorts'].items():
        np.testing.assert_allclose(co['predictions']['hidden_two'],
                                   seal['cohorts'][name]['predictions']['hidden_two'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(co['a'],seal['cohorts'][name]['a'],rtol=1e-7)
    if recomputed['source_sha256']!=seal['source_sha256']:
        raise ValueError('Changed source')
    items=[r for r in source(data/'source.jsonl') if r['split']=='test']
    held=json.loads((data/'reserved.json').read_text())
    if set(held)!={r['item'] for r in items}:
        raise ValueError('Incorrect held cohort')
    result={'protocol':'study/panel_protocol.md','seed':SEED,'replicates':REPS,'limit':LIMIT,
            'seal_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'category_order':seal['categories'],'cohorts':{}}
    for cohort_name,info in seal['cohorts'].items():
        group=[r for r in items if cohort_name=='all' or r['sample']==cohort_name]
        v=cohort(group,held,info)
        result['cohorts'][cohort_name]=v
        print(cohort_name,v['observed'],v['tv'],v['comments']['q95_tv'],v['crossed']['q95_tv'],
              v['within_tolerance'],flush=True)
    result['repartitions']=reassign(json.loads((data/'workers.json').read_text()))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--seal',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.write_text(json.dumps(run(args.data,args.seal),indent=2,allow_nan=False)+'\n')
