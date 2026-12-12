"""Run the fixed calibration and transfer experiment. See mix_protocol.md."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
from math import sqrt

import numpy as np

from mixture import ROOT, METHODS, TARGET, OLD, extract, evaluate, fit, unpack

SOURCES=('qwen','llama','hard','gsm','gsm_new')


def single(d,name):
    return dict(weights={name:1.},full=0.,method='pooled')


def zero_audit(d,name):
    k=d.names.index(name)
    q=1-d.e[:,k]
    b=d.b[:,k]
    assert np.all((q>0)|(np.abs(b)<1.e-14))
    v=d.R[:,k]+np.divide(b*b,q,out=np.zeros_like(b),where=q>0)
    return dict(cost_pct=100*(1-d.savings()[k]),rmse_pp=100*sqrt(v.mean()/len(d)))


def naive(d,design):
    x=unpack(d,design['weights'])
    b=d.b@x
    v=d.R@x-b*b
    return dict(cost_pct=100*(1-d.savings()@x),bias_pp=100*b.mean(),
                rmse_pp=100*sqrt(v.mean()/len(d)+b.mean()**2))


def frozen(d,cal_price,record):
    N=len(d)
    assert record['n']==N
    full=d.t.sum()
    ans=dict(n=N,target_pct=100*d.y.mean(),total_calibration_tokens=int(cal_price),
             full_tokens=int(full),veto3=zero_audit(d,'veto3'),
             uncorrected_veto3=naive(d,single(d,'veto3')))
    for name,design in record['design'].items():
        result=evaluate(d,design)
        result.update(total_cost_pct=(100*cal_price+full*result['cost_pct'])/(cal_price+full))
        if name=='pooled':
            ans['uncorrected_pooled']=naive(d,design)
        ans[name]=result
    return ans


def calibration(d,fraction):
    N=len(d)
    m=round(N*fraction)
    rng=np.random.default_rng(75469)
    summary={k:[] for k in METHODS}
    for _ in range(100):
        ix=rng.permutation(N)
        seen,test=d.select(ix[:m]),d.select(ix[m:])
        for k in METHODS:
            fit_result=fit(seen,TARGET**2*N*N/(N-m),k)
            r=evaluate(test,fit_result)
            rmse=r['rmse_pp']*(N-m)/N
            cost=(100*seen.t.sum()+test.t.sum()*r['cost_pct'])/d.t.sum()
            summary[k].append((rmse,cost,fit_result['cost_gap_pp']))
    out={'calibration_size':m}
    for k,arr in summary.items():
        rmse,cost,gap=np.array(arr).T
        out[k]=dict(mean_pct=float(cost.mean()),rms_pp=float(np.mean(rmse**2)**.5),
                    cost_quantiles=np.percentile(cost,[5,50,95]).tolist(),
                    error_quantiles=np.percentile(rmse,[5,50,95]).tolist(),
                    error_pass=float(np.mean(rmse<=.5)),cost_pass=float(np.mean(cost<=75)),
                    both_pass=float(np.mean((cost<=75)&(rmse<=.5))),
                    max_certificate_gap_pp=float(max(gap)))
    return out


def analyze(data,path):
    raw=path.read_bytes()
    chosen=json.loads(raw)
    with np.load(data/'gsm.npz',allow_pickle=False) as a, np.load(data/'gsm_new.npz',allow_pickle=False) as b:
        assert not set(a['ids'])&set(b['ids'])
    out={'frozen_sha256':sha256(raw).hexdigest(),'sources':{}}
    for source in ('gsm','gsm_new','qwen','llama','hard'):
        d=extract(data,source)
        if source=='gsm':
            price=float(d.t.sum())
        if source=='gsm_new':
            out['transfer']=frozen(d,price,chosen)
            print('Held-out',out['transfer'],flush=True)
        row={'n':len(d),'frontier':{},'veto3':zero_audit(d,'veto3')}
        limits={'at_half':.005**2*len(d),'at_veto3':(row['veto3']['rmse_pp']/100)**2*len(d)}
        if source=='gsm_new':
            limits['at_transfer']=out['transfer']['pooled']['per_item_mse']
        for label,current in [('all',d),('existing',d.subset(OLD))]:
            for n,limit in limits.items():
                cell={k:fit(current,limit,k) for k in METHODS}
                row['frontier'][n+'_'+label]=cell
                print(source,n,label,[(k,round(v['calibration']['cost_pct'],3),
                      round(v['cost_gap_pp'],7)) for k,v in cell.items()],flush=True)
        for p in (.10,.20):
            row[str(p)]=calibration(d,p)
            print(source,p,[(k,round(row[str(p)][k]['mean_pct'],3),
                  round(row[str(p)][k]['rms_pp'],4)) for k in METHODS],flush=True)
        out['sources'][source]=row
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--frozen',type=Path,default=ROOT/'results/maj/frozen.json')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.write_text(json.dumps(analyze(args.data,args.frozen),indent=2,allow_nan=False)+'\n')
