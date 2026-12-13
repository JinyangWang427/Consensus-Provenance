"""Out-of-sample policy selection on PRICE. See price_protocol.md."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import linprog

from . import data, mixture, score, screen
from .evaluate import RULES, ROOT
from .open_baseline import full_score

FILES = {
    'qwen':('qwen25-1.5b','pool',235166503,'42af92136cedca67108c2e5a66cbc755098f7a927418545edf278365f88b18c7'),
    'llama':('llama32-3b','pool',269623685,'854b04e16ca0ad0df728ce3b0d1e12bb3f1d31951c32f681b7a827ef02a58560'),
    'train':('llama32-3b','queries',965256,'7bf6b9325e2d53067cdf8680cc3db167455379ddcb0eadad08eb0af70d370c3c'),
}
K, CAL, SIZE, SEED = 32, 1000, 500, 18291
LIMIT = .0045**2 * SIZE
HORIZONS = tuple('zero'+str(i) for i in range(1,K))
NAMES = RULES+('truncated','combined')+HORIZONS
PRIMARY = ('pooled','active')
MODELS = ('qwen','llama')
P = np.array([[comb(n,l)/comb(K,l) for l in range(1,K)] for n in range(K+1)])


def paths(args):
    loc,files = {},{}
    for name in ('questions','problems'):
        loc[name],files[name]=data.get(name,args.cache,args.data,args.offline)
    rev=data.REV[data.PRICE]
    for k,(model,part,n,sha) in FILES.items():
        key=f'cells/{model}_mathtrain/pools/{part}.parquet'
        rel=Path('phase3/price')/rev/key
        loc[k],files[k]=data.fetch(args.data/'raw'/rel,
            f'https://huggingface.co/datasets/{data.PRICE}/resolve/{rev}/{key}',n,sha,args.offline,
            args.cache/rel if args.cache else None)
    return loc,files


def indices(loc):
    hard,_=data.split(loc)
    seen={data.normalized(q) for q in pq.read_table(loc['questions'],columns=['question'])['question'].to_pylist()}
    for r in pq.read_table(loc['problems'],columns=['unique_id','problem']).to_pylist():
        if r['unique_id'] in hard:
            seen.add(data.normalized(r['problem']))
    assert len(seen)==2775
    ids=[]
    for i,r in enumerate(pq.read_table(loc['train'],columns=['query_id','question']).to_pylist()):
        assert i==r['query_id']
        s=data.normalized(r['question'])
        if s not in seen:
            ids.append((sha256(s.encode()).hexdigest(),i))
        seen.add(s)
    ids.sort()
    n=CAL+SIZE*((len(ids)-CAL)//SIZE)
    assert n>CAL and len(ids)==len(set(k for k,_ in ids))
    order=np.array([i for _,i in ids[:n]])
    summary=dict(calibration=CAL,block_size=SIZE,blocks=(n-CAL)//SIZE,excluded=7425-len(ids),
                 leftover=len(ids)-n,order_sha256=sha256(order.astype('<i4').tobytes()).hexdigest())
    return order,summary


def read_pool(path):
    fields=['query_id','rollout_id','answer_canonical','correct','ell_tokens','finish_reason','seed','text']
    n=7425
    shape=(n,64)
    g,y,t,ended=(np.empty(shape,dtype=dt) for dt in ('i2','?','i4','?'))
    matches=np.zeros(64,dtype='i8')
    seeds=set()
    idx=0
    for b in pq.ParquetFile(path).iter_batches(batch_size=64*32,columns=fields,use_threads=False):
        assert len(b)%64==0
        for j in range(0,len(b),64):
            items=b.slice(j,64).to_pydict()
            assert items['query_id']==[idx]*64 and items['rollout_id']==list(range(64))
            assert len(set(items['seed']))==1
            seeds.add(items['seed'][0])
            classes={}
            g[idx]=[classes.setdefault(s,len(classes)) if s and s.strip() and s!='<none>' else -1
                    for s in items['answer_canonical']]
            assert all(type(v) is bool for v in items['correct'])
            assert all(type(v) is int and 0<v<=2048 for v in items['ell_tokens'])
            assert set(items['finish_reason']) <= {'stop','length'}
            y[idx],t[idx]=items['correct'],items['ell_tokens']
            ended[idx]=[v=='stop' for v in items['finish_reason']]
            text=items['text']
            assert all(type(s) is str for s in text)
            groups={}
            for pos,s in enumerate(text):
                for prev in groups.setdefault(s,[]):
                    matches[pos-prev]+=1
                groups[s].append(pos)
            idx+=1
    assert idx==n
    summary=dict(rows=n,slots=n*64,missing=int((g<0).sum()),masked_positive=int(y[g<0].sum()),
                 shard_seeds=len(seeds),length=int((~ended).sum()),length_valid=int(((~ended)&(g>=0)).sum()),
                 within_prompt_equal_text_by_lag=matches[1:].tolist(),
                 by_lag_pairs=[n*(64-i) for i in range(1,64)])
    return g,y&(g>=0),t,ended,summary


def extract(g,y,t,prior=None):
    n=len(g)
    if not np.isin(y,[0,1]).all():
        raise ValueError('Non-binary grades')
    y=np.asarray(y,dtype=bool)
    assert g.shape==y.shape==t.shape==(n,K) and not y[g<0].any()
    base=len(RULES)+2
    vals=np.empty((n,len(NAMES),4))
    target=np.empty(n)
    if prior is not None:
        ref,changed=prior
        vals[:,:base]=np.stack((ref.e,ref.b,ref.R,ref.c),axis=-1)[:,:base]
        target[:]=ref.y
    else:
        changed=np.ones(n,dtype=bool)
    for i in np.flatnonzero(changed):
        row=g[i],y[i],t[i]
        target[i]=full_score(list(zip(g[i].tolist(),y[i].tolist(),t[i].tolist())))
        for j,key in enumerate(NAMES[:base]):
            p=score.panel(*row,key) if key in RULES else screen.design(*row,16,key)
            assert float(p.target)==target[i]
            vals[i,j]=p.early,p.bias,p.risk,p.tokens
    # Exact all-negative screen. On exit only the L negative prefix is billed.
    total=t.sum(1).astype(float)
    neg=(~y).sum(1)
    avg=(t*(~y)).sum(1)/np.maximum(1,neg)
    prob=P[neg]
    vals[:,base:,0]=prob
    vals[:,base:,1]=-prob*target[:,None]
    vals[:,base:,2]=prob*target[:,None]**2
    vals[:,base:,3]=total[:,None]*(1-prob)+prob*avg[:,None]*np.arange(1,K)
    assert np.isfinite(vals).all() and (vals[:,:,3]>=0).all()
    return mixture.Data(*(vals[:,:,j] for j in range(4)),total,target,NAMES)


def metric(d,weights,policy='pooled',*,size=SIZE):
    x=mixture.unpack(d,weights)
    assert np.min(x)>=0 and x.sum()<=1+1.e-10
    bias=d.b@x
    v=d.R@x
    if policy=='raw':
        v=v-bias**2
    elif policy=='separate':
        v+=np.divide(d.b**2,1-d.e,where=d.e<1,out=np.zeros_like(d.b))@x
        assert np.all((d.e<1)|(d.b==0)|(x==0))
    else:
        q=(1-d.e@x) if policy=='pooled' else np.full(len(d),1-x.sum())
        assert np.all((q>0)|(abs(bias)<1.e-13))
        v+=np.divide(bias**2,q,where=q>0,out=np.zeros_like(q))
    assert np.min(v)>-1.e-10
    b=100*bias.mean() if policy=='raw' else 0.
    saved=float(100*d.savings()@x)
    return dict(saving_pct=saved,bias_pp=float(b),
                rmse_pp=float(np.sqrt(max(0,v.mean())*1.e4/size+b*b)))


def calibrate(d,*,size=SIZE,cal_size=CAL):
    # Only this function selects weights. No target rows are passed in.
    assert len(d)==cal_size
    limit=.0045**2*size
    designs={k:('raw',{k:1.}) for k in mixture.OLD}
    designs.update({k:('pooled',{k:1.}) for k in ('veto3','zero16','combined')})
    choices=[(metric(d,{k:1.},'raw',size=size),k) for k in mixture.OLD]
    best=max([(0.,'full')]+[(s['saving_pct'],k) for s,k in choices if s['rmse_pp']<=.45])
    designs['tuned_raw']=('raw',{} if best[1]=='full' else {best[1]:1.})
    z=d.subset(HORIZONS)
    var=z.R+np.divide(z.b**2,1-z.e,where=z.e<1,out=np.zeros_like(z.b))
    opt=linprog(-z.savings(),A_ub=[var.mean(0),np.ones(len(HORIZONS))],
                b_ub=[limit,1],bounds=(0,None),method='highs')
    assert opt.success
    designs['zero_lp']=('separate',mixture.pack(z.names,opt.x))
    gaps={}
    for key,bank in [('asc_f2r_pool',d.subset(mixture.OLD)),('active',d),('pooled',d)]:
        if key=='active':
            bank=mixture.Data(np.ones_like(d.e),d.b,d.R,d.c,d.t,d.y,d.names)
        solution=mixture.fit(bank,limit,'pooled')
        designs[key]=('active' if key=='active' else 'pooled',solution['weights'])
        gaps[key]=solution['cost_gap_pp']
    report={}
    for name,(kind,weights) in designs.items():
        m=metric(d,weights,kind,size=size)
        if name in ('zero_lp','tuned_raw',*gaps):
            assert m['rmse_pp']<=.45001
        report[name]=dict(kind=kind,weights=weights,full=1-sum(weights.values()),calibration=m)
    return report,gaps


def evaluate(d,designs,*,size=SIZE):
    assert len(d)==size
    results={k:metric(d,s['weights'],s['kind'],size=size) for k,s in designs.items()}
    return dict(target_pct=float(100*d.y.mean()),full_tokens=int(d.t.sum()),methods=results)


def aggregate(cells,cal_tokens):
    result={}
    for k in cells[0]['methods']:
        rows=[r['methods'][k] for r in cells]
        rmse=np.array([r['rmse_pp'] for r in rows])
        saved=np.array([r['saving_pct'] for r in rows])
        bills=np.array([r['full_tokens'] for r in cells])
        paid=cal_tokens if k in ('pooled','active','asc_f2r_pool','tuned_raw','zero_lp') else 0.
        result[k]=dict(mean_saving_pct=float(saved.mean()),rms_pp=float(np.sqrt((rmse**2).mean())),
                       passed=int(((rmse<=.5)&(saved>=25)).sum()),blocks=len(cells),
                       net_saving_pct=float((saved@bills-100*paid)/bills.sum()))
    return result


def run(args):
    loc,files=paths(args)
    ids,summary=indices(loc)
    print('Split',summary,flush=True)
    out=dict(split=summary,files=files,scope='Conditional fixed-panel replay. Size 500. Calibration charged '
             'once per model in net_saving_pct. Repetitions share prompts. No online speed claim.',
             attribution='zach-wang/PRICE-rollouts, CC BY 4.0, built with Llama',models={})
    for name in MODELS:
        g,y,t,ended,summary=read_pool(loc[name])
        print(name,summary['length'],summary['missing'],flush=True)
        g,y,t,ended=(a[ids] for a in (g,y,t,ended))
        cal=extract(*(a[:CAL,:K] for a in (g,y,t)))
        policies,gaps=calibrate(cal)
        print(name,'calibration',policies['pooled'],gaps,flush=True)
        obj=out['models'][name]=dict(input=summary,design=policies,solver_gap_pp=gaps,
                                     calibration_tokens=int(cal.t.sum()),blocks={})
        for start in (0,32):
            sl=slice(start,start+K)
            rows=[a[CAL:,sl] for a in (g,y,t)]
            ok=ended[CAL:,sl]
            src=extract(*rows)
            strict=extract(np.where(ok,rows[0],-1),rows[1]&ok,rows[2],
                           prior=(src,((~ok)&(rows[0]>=0)).any(1)))
            for kind,d in [('original',src),('finished',strict)]:
                cells=[evaluate(d.select(slice(i,i+SIZE)),policies) for i in range(0,len(d),SIZE)]
                obj['blocks'][kind+str(start)]=dict(cells=cells,summary=aggregate(cells,cal.t.sum()))
                print(name,kind,start,'pooled',aggregate(cells,cal.t.sum())['pooled'],flush=True)
    rng=np.random.default_rng(SEED)
    draws=rng.integers(out['split']['blocks'],size=(10000,out['split']['blocks']))
    for kind in ('original','finished'):
        pairs=[]
        for model in MODELS:
            for start in (0,32):
                cells=out['models'][model]['blocks'][kind+str(start)]['cells']
                pairs.append([r['methods']['pooled']['saving_pct']-r['methods']['active']['saving_pct'] for r in cells])
        diffs=np.mean(pairs,axis=0)
        lo,hi=np.quantile(diffs[draws].mean(1),[.025,.975])
        out[kind]=dict(mean_gain_pp=float(diffs.mean()),paired_95_pct=[float(lo),float(hi)],
                       per_group_gain_pp=diffs.tolist(),seed=SEED)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path)
    p.add_argument('--data',type=Path,default=data.DEFAULT)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/price_transfer.json')
    args=p.parse_args()
    args.out.write_text(json.dumps(run(args),indent=2,allow_nan=False)+'\n')
