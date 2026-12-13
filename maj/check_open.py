"""Check the open streaming engine against released routines and past results.

Replay one published order per panel, then an independent random order solely
for regression testing. Keep all ties and failures. Never interpret an error of
one realized order as an expected RMSE.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import check_upstream as upstream, score, screen
from .evaluate import ROOT,load
from .open_baseline import Engine, full_score

METHODS=('full','majority','asc95','f2r','m5','esc2','zeros','veto3','combined')
POOLS=('qwen','llama','hard','gsm','gsm_new','gsm_new-explicit')
SEED=919242


def check(engine,method,rows,rng):
    k=len(rows)
    used=[]
    def read():
        used.append(rows[len(used)])
        return used[-1]
    val=engine.run(method,read)
    assert len(used)==val.calls and val.tokens==sum(x[2] for x in used)
    keys=[None if x<0 else str(x) for x,_,_ in rows]
    if method in engine.repeat:
        answer,n=engine.repeat[method](keys)
        assert n==val.calls and (None if answer is None else int(answer))==val.answer_class
    if method in ('full','asc95','veto3','combined','zeros','f2r'):
        it=iter(rows)
        if method in ('combined','zeros'):
            ref=screen.run(it.__next__,variant=method)
        elif method=='full':
            ref=(upstream.full(keys,[x[1] for x in rows])[0],k,sum(x[2] for x in rows),False)
        else:
            ref=score.run(k,method,it.__next__,rng,audit=0.,
                          method='pooled' if method=='veto3' else 'raw')
        assert (val.score,val.calls,val.tokens,val.calls<k)==ref,(method,val,ref)
    if val.reason=='vote':
        freq=Counter(v for v,_,_ in used if v>=0)
        if method=='esc2':
            # An agreed last window need not be the plurality of all past votes.
            assert len(used)%2==0 and used[-1][0]==used[-2][0]==val.answer_class
        else:
            assert freq[val.answer_class]==max(freq.values()),(method,freq,val)
        assert val.raw==rows[keys.index(str(val.answer_class))][1]
    elif val.reason=='complete':
        assert val.raw==full_score(rows)
    else:
        assert val.reason=='no_positive' and val.raw==0 and all(not g for _,g,_ in used)
    return val


def summarize(engine, arrays):
    g,y,t=arrays
    n=len(g)
    rng=np.random.default_rng(SEED)
    out={name:Counter() for name in METHODS}
    diff=ties=conflicts=invalid=0
    for i in range(n):
        rows=list(zip(g[i].tolist(),y[i].tolist(),t[i].tolist()))
        count=Counter(v for v,_,_ in rows if v>=0)
        ties+=int(bool(count) and list(count.values()).count(max(count.values()))>1)
        conflicts+=int(len({(v,b) for v,b,_ in rows if v>=0})>len(count))
        invalid+=int(not count)
        for j in range(2):
            if j:
                rows=[rows[x] for x in rng.permutation(32)]
            results={k:check(engine,k,rows,rng) for k in METHODS}
            if j:
                continue
            ref=results['full'].score
            diff+=int(results['full'].answer_class!=results['majority'].answer_class)
            assert ref==results['majority'].score
            for k,r in results.items():
                out[k].update(dict(calls=r.calls,tokens=r.tokens,total=r.score,raw=r.raw,
                                   early=int(r.calls<32),changed=int(r.raw!=ref),selected=r.selected_grade or 0))
    sums={}
    for k,a in out.items():
        sums[k]=dict(mean_calls=a['calls']/n,saved_pct=100*(1-a['tokens']/int(t.sum())),
              estimate_pct=100*a['total']/n,raw_pct=100*a['raw']/n,early=a['early'],
              raw_changed=a['changed'],selected_pct=None if conflicts or k in ('zeros','combined')
                  else 100*a['selected']/n)
    return dict(n=n,invalid_panels=invalid,ties=ties,conflicting_grades=conflicts,
                terminal_tie_decision_differences=diff,results=sums)


def regression(engine):
    a=(0,0,3)
    b=(1,1,4)
    m=(-1,0,10)
    c=(0,1,12)
    # Invalid suffix, final crossing, no answers, conflicting class grades,
    # no positive by checkpoint, first seen vs first to final count.
    probes=[[m]*32,[m]*28+[a]*4,[b]*3+[m]*29,[a,b,b,a]+[m]*28,
            [a,c,b,b]+[m]*28,[m]*16+[b]*16,[a,b]*16,[a]*31+[b]]
    rng=np.random.default_rng(99)
    for rows in probes:
        for method in METHODS:
            check(engine,method,rows,rng)
    assert engine.run('full',iter(probes[3]).__next__).answer_class==0
    assert engine.run('majority',iter(probes[3]).__next__).answer_class==1
    return len(probes)*len(METHODS)


def main(args):
    engine=Engine(args.data,args.cache,args.offline)
    tests=regression(engine)
    tables={}
    for name in POOLS:
        tables[name]=summarize(engine,load(args.data,name,32)[:3])
        print(name,tables[name]['n'],flush=True)
    for path in sorted((args.data/'mt').glob('*.npz')):
        with np.load(path,allow_pickle=False) as f:
            tables[path.stem]=summarize(engine,[f[k] for k in ('group','grade','tokens')])
    assert len(tables)==48
    n=sum(v['n'] for v in tables.values())
    return dict(scope='Published first 32 slots. Original order for descriptive tables. Additional '
                'shuffled order for equality checks. Report price in generated or re-encoded tokens. '
                'selected_pct grades the upstream winner on our parsed labels, only for unambiguous '
                'class grades. Native paper replication is separate. Do not treat as conditional RMSE.',
            asc=upstream.asc_data.REV,f2r=upstream.REV,seed=SEED,synthetic=tests,
            panels_with_repeated_conditions=n,stream_checks=2*n*len(METHODS),mismatches=0,sources=tables)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/check_open.json')
    args=p.parse_args()
    report=main(args)
    print('Verified',report['stream_checks'],'real and',report['synthetic'],'synthetic streams.')
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
