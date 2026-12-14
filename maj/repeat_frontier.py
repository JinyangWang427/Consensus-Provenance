"""Post hoc MATH-train comparison with the wider F2R family on a 32-slot target.

Run python3 -B -m maj.repeat_frontier after preparing the PRICE inputs.
This compares aggregate-score error, not F2R's own answer selection objective.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from . import price_transfer as pt, price_frontier as pf, score
from .evaluate import ROOT
from .open_baseline import Engine
from .price_checks import inputs

REPEATS=tuple(f'repeat{m}' for m in range(2,11))
RULES=('full',)+REPEATS+pf.NAMES[2:]
SEED=687143


def table(arrays):
    """Aggregate the exact rational inclusion and win probabilities by class size."""
    g,y,t=arrays
    n,k=g.shape
    assert k==32 and not y[g<0].any()
    lengths=t.sum(1)
    # Column 0 holds non-answers. Other columns index a class's final count.
    multiplicity,positive,fees=np.zeros((3,n,k+1))
    target=np.zeros(n)
    hists={}
    for i in range(n):
        ok=g[i]>=0
        counts=np.bincount(g[i,ok])
        h=tuple(sorted((int(v) for v in counts if v),reverse=True))
        hists.setdefault(h,[]).append(i)
        if h:
            rates=np.bincount(g[i,ok],weights=y[i,ok])/np.maximum(counts,1)
            target[i]=rates[counts==h[0]].mean()
            multiplicity[i]=np.bincount(counts,minlength=k+1)
            multiplicity[i,0]=0
            positive[i]=np.bincount(counts,weights=rates,minlength=k+1)
            fees[i]=np.bincount(counts[g[i,ok]],weights=t[i,ok],minlength=k+1)
        fees[i,0]=t[i,~ok].sum()
    assert np.array_equal(fees.sum(1),lengths)
    b,r,c=np.zeros((3,n,len(RULES)))
    c[:,0]=lengths
    # Keep one rule's dynamic program hot while traversing all histograms.
    for j,rule in enumerate(RULES[1:],1):
        wins=np.zeros_like(multiplicity)
        charges=np.zeros_like(multiplicity)
        for h,idx in hists.items():
            w,u=score.profile(rule,k,h)
            for x,v in w.items():
                wins[idx,x]=float(v)
            for x,v in u.items():
                charges[idx,x]=float(v)
        a=(positive*wins).sum(1)
        e=(multiplicity*wins).sum(1)
        b[:,j]=a-e*target
        r[:,j]=a*(1-target)**2+(e-a)*target**2
        c[:,j]=(fees*charges).sum(1)
        score.words.cache_clear()
    assert np.min(r)>-1.e-12 and np.min(c)>=0 and np.max(c-lengths[:,None])<1.e-7
    return b,r,c,lengths,target


def raw(b,r,c,t):
    v=(r-b*b).sum(0)/len(b)**2+b.mean(0)**2
    return {k:dict(saving_pct=float(s),rmse_pp=float(100*np.sqrt(max(0,z))))
            for k,s,z in zip(RULES,100*(1-c.sum(0)/t.sum()),v,strict=True)}


def check_native(engine,rows,rng):
    values=list(zip(*(v.tolist() for v in rows)))
    rng.shuffle(values)
    keys=[None if x<0 else str(x) for x,_,_ in values]
    for rule in REPEATS:
        m=int(rule[6:])
        ans,used=engine.f2r.m_repeat(keys,m)
        got,n,paid,hit=score.run(32,rule,iter(values).__next__,rng,0.,method='raw')
        assert n==used and paid==sum(t for _,_,t in values[:used])
        if hit:
            assert n<32 and got==values[keys.index(ans)][1]
    return len(REPEATS)


def summarize(cells):
    results={}
    for name in REPEATS+('combined',):
        s,e=np.array([[v['raw'][name]['saving_pct'],v['raw'][name]['rmse_pp']] for v in cells]).T
        results[name]=dict(saving_pct=float(s.mean()),rms_pp=float(np.sqrt((e**2).mean())),
                           passed=int(np.sum((s>=25)&(e<=.5))))
    for key in ('repeat_matched','all_matched','all_half'):
        delta=np.array([v['raw']['combined']['saving_pct']-v[key]['saving_pct'] for v in cells])
        results[key]=dict(mean_gain_pp=float(delta.mean()),cheaper=int(sum(delta>1.e-8)))
    return results


def main(args):
    src=json.loads((args.reference/'price_transfer.json').read_text())
    old=json.loads((args.reference/'price_frontier.json').read_text())
    loc,_=pt.paths(args)
    ids,split=pt.indices(loc)
    assert split==src['split']
    rng=np.random.default_rng(SEED)
    engine=Engine(args.data,args.cache,args.offline)
    out=dict(scope='Post hoc PRICE, fixed 32-vote aggregate score, averaged terminal ties, '
             'no grader cost. Raw F2R m=2..10. Hindsight mix of at most two listed arms per cell.',
             seed=SEED,native_checks=0,models={})
    all_cells=[]
    panels={}
    for model in pt.MODELS:
        g,y,t,_=inputs(loc[model],ids[pt.CAL:])
        for start in (0,32):
            panels[model,start]=[x[:,start:start+32] for x in (g,y,t)]
    bank=table([np.vstack(v) for v in zip(*panels.values())])
    for model in pt.MODELS:
        cells=[]
        for start in (0,32):
            a=panels[model,start]
            begin=list(panels).index((model,start))*len(a[0])
            b,r,c,lens,truth=[x[begin:begin+len(a[0])] for x in bank]
            for j,ref in enumerate(src['models'][model]['blocks']['original'+str(start)]['cells']):
                sl=slice(500*j,500*j+500)
                data=b[sl],r[sl],c[sl],lens[sl]
                assert abs(100*truth[sl].mean()-ref['target_pct'])<1.e-8
                values=raw(*data)
                for key in ('repeat2','asc80','asc85','asc90','asc95','asc99'):
                    base=ref['methods']['f2r' if key=='repeat2' else key]
                    for k,v in values[key].items():
                        assert abs(v-base[k])<1.e-8
                for i in range(sl.start,sl.start+16):
                    row=tuple(x[i] for x in a)
                    out['native_checks']+=check_native(engine,row,rng)
                    for h,key in enumerate(REPEATS,1):
                        p=score.panel(*row,key)
                        np.testing.assert_allclose([b[i,h],r[i,h],c[i,h]],list(map(float,(p.bias,p.risk,p.tokens))),atol=1.e-8,rtol=0)
                match=ref['methods']['combined']
                limit=match['rmse_pp']
                values['combined']=match
                def mix(indices,budget):
                    return pf.optimize(tuple(RULES[i] for i in indices),*(u[:,indices] for u in data[:3]),data[3],budget)
                original=mix([0,1]+list(range(10,len(RULES))),limit)
                assert abs(original['saving_pct']-old['models'][model]['cells'][len(cells)]['matched']['saving_pct'])<1.e-7
                cells.append(dict(start=start,index=j,raw=values,repeat_matched=mix(list(range(10)),limit),
                                  all_matched=mix(list(range(len(RULES))),limit),all_half=mix(list(range(len(RULES))),.5)))
            print(model,start,summarize(cells),flush=True)
        out['models'][model]=dict(cells=cells,summary=summarize(cells))
        all_cells+=cells
    out['summary']=summarize(all_cells)
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=pt.data.DEFAULT)
    p.add_argument('--reference',type=Path,default=ROOT/'results/maj')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--cache',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/repeat_frontier.json')
    args=p.parse_args()
    result=main(args)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['summary'])
