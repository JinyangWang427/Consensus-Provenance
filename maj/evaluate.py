"""Exact order-integrated evaluation conditional on each finite archive."""
import argparse
from pathlib import Path
import json
import numpy as np

if __package__:
    from .score import panel, words, profile
else:
    from score import panel, words, profile

ROOT=Path(__file__).resolve().parents[1]
RATES=(.01,.05,.1,.25)
RULES=('asc95','asc99','f2r','four','veto2','veto3','veto4','veto5','asc80','asc85','asc90')
FILES=('qwen','llama','hard','asc-codex','asc-vicuna','gsm','gsm-explicit',
       'qwen@32','qwen@64','qwen@96','llama@32','llama@64','llama@96','hard@32')


def load(data,source,K):
    split=source.split('@')
    start=int(split[1]) if len(split)>1 else 0
    base=split[0].split('-explicit')[0]
    with np.load(data/(base+'.npz'),allow_pickle=False) as f:
        g,y,c=(f[key][:,start:start+K] for key in ('group','grade','tokens'))
        if '-explicit' in source:
            explicit=f['explicit'][:,start:start+K]
            g=np.where(explicit,g,-1)
            y=y & explicit
        task=f['task'].astype(str) if 'task' in f else np.repeat('all',len(g))
        seed=f['seed'].astype(str) if 'seed' in f else np.repeat('0',len(g))
        assert g.shape==y.shape==c.shape==(len(f['ids']),K)
        assert np.isin(y,[0,1]).all() and (c>=0).all()
        return g,y,c,task,seed


def summarize(rows,K,rule):
    Y,e,b,R,c,t,T,first,cost1=rows.T
    N=len(Y)
    def score(bias,var,calls,fees):
        mean=np.mean(bias)
        v=np.sum(var)/N**2
        return dict(bias_pp=100*mean,sd_pp=100*np.sqrt(max(0,v)),
                    rmse_pp=100*np.sqrt(max(0,v)+mean**2),
                    mean_calls=float(np.mean(calls)),cost_pct=100*float(np.sum(fees))/T.sum(),
                    mean_tokens=float(np.mean(fees)))
    zero=np.zeros(N)
    base={'full':score(zero,zero,K,T),
          'constant50':score(.5-Y,zero,0,zero),
          'one':score(first-Y,first*(1-first),1,cost1),
          'raw':score(b,R-b*b,c,t)}
    audits={}
    for r in ((0.,)+RATES if rule=='four' or rule.startswith('veto') else RATES):
        u=1-r
        q=1-u*e
        calls=u*c+r*K
        fees=u*t+r*T
        assert np.all((q>0)|(np.abs(b)<1.e-14))
        adj=np.divide(-u*b,q,out=np.zeros_like(q),where=q>0)
        v=u*R+q*adj**2
        if rule=='four':
            s=u*11/32
            assert max(v)<=s*(1-s)/(1-2*s)+1.e-10
            assert max(abs(adj))<=1.1+1.e-10
        pooled=score(zero,v,calls,fees)
        pooled.update(completion_min=float(min((Y+adj)[q>0])) if (q>0).any() else None,
                      completion_max=float(max((Y+adj)[q>0])) if (q>0).any() else None,
                      mean_outside_chance=float(np.mean(q*((Y+adj < -1.e-12)|(Y+adj > 1+1.e-12)))),
                      completion_chance=float(np.mean(q)))
        cell=dict(pooled=pooled,naive=score(u*b,u*R-u*u*b*b,calls,fees))
        if r:
            ipw=u*R/r
            independent=u*R+u*u*b*b/r
            assert np.all(v <= independent+1.e-10) and np.all(independent<=ipw+1.e-10)
            cell.update(ipw=score(zero,ipw,calls,fees),independent=score(zero,independent,calls,fees))
        audits[str(r)]=cell
    return dict(n=N,target_pct=100*Y.mean(),
                raw_early_pct=100*e.mean(),no_overlap_bad=int(((e==1)&(abs(b)>1.e-12)).sum()),
                **base,audits=audits)


def compute(data,source,K):
    g,y,c,task,seed=load(data,source,K)
    task_seed=sorted(set(zip(task.tolist(),seed.tolist())))
    ans=dict(n=len(g),K=K,unit='calls' if source.startswith('asc-') else ('re-encoded tokens' if source.startswith('gsm') else 'completion tokens'),
             invalid_pct=100*float((g<0).mean()),rules={})
    sub={}
    reference=None
    for rule in RULES:
        rows=[]
        for x,z,d in zip(g,y,c):
            p=panel(x,z,d,rule)
            rows.append([p.target,p.early,p.bias,p.risk,p.calls,p.tokens,p.full_tokens,
                         ((x>=0)*z).mean(),d.mean()])
        rows=np.asarray(rows,float)
        if reference is None:
            reference=rows[:,0]
        np.testing.assert_array_equal(rows[:,0],reference)
        s=summarize(rows,K,rule)
        ans['rules'][rule]=s
        r='0.0' if rule=='four' or rule.startswith('veto') else '0.1'
        cell=s['audits'][r]
        metrics=[cell[k]['rmse_pp'] for k in ('pooled','independent','ipw') if k in cell]
        print(source,K,rule,'score %.2f cost %.1f%% raw %.3f'%(
              s['target_pct'], cell['pooled']['cost_pct'],s['raw']['rmse_pp']),
              'pooled/ind/ips',np.round(metrics,4),flush=True)
        if len(task_seed)>1:
            for a,d in task_seed:
                ix=(task==a)&(seed==d)
                rec=summarize(rows[ix],K,rule)
                sub.setdefault(a+'/'+d,{})[rule]=dict(n=int(ix.sum()),target_pct=rec['target_pct'],
                        raw=rec['raw'],**rec['audits'][r])
    return ans,sub


def run(data,sources,out):
    main,subset={},{}
    for source in sources:
        for K in ((40,) if source.startswith('asc-') else ((32,) if '@' in source else (32,16))):
            result,sub=compute(data,source,K)
            name=source+'/'+str(K)
            main[name]=result
            if sub:
                subset[name]=sub
    print('DP',words.cache_info(),profile.cache_info())
    out.mkdir(parents=True,exist_ok=True)
    for tag,result in [('scores',main),('tasks',subset)]:
        if tag == "tasks" and not result:
            continue
        (out/(tag+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--sources',nargs='+',default=FILES)
    a=p.parse_args()
    run(a.data,a.sources,a.out)
