"""Sensitivity to repeated target workers, with the realized source pool fixed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix

from estimation import analytic_rules,panel_draws,source_hist
from prepare import binary_benchmarks,check_inputs
from forecast import split
from panel_size import split_hash


def check(rows):
    gname=sorted({r[0] for r in rows}); which={g:i for i,g in enumerate(gname)}
    workers=sorted({w for _,_,vs in rows for w in vs}); ix={w:i for i,w in enumerate(workers)}
    ri=[];ci=[];y=[];b=[];f=[];gid=[]
    for i,(g,source,held) in enumerate(rows):
        gid.append(which[g])
        h=source_hist(source,5)
        b.append(panel_draws(*source,5)[3:].sum())
        f.append(h@analytic_rules(5)['minimax_counts'])
        for w,v in held.items():ri.append(i);ci.append(ix[w]);y.append(v)
    shape=(len(rows),len(workers))
    yes=csr_matrix((y,(ri,ci)),shape=shape)
    avail=csr_matrix((np.ones(len(ri)),(ri,ci)),shape=shape)
    per_group=np.bincount(gid)
    prompt=csr_matrix((1/per_group[gid],(gid,range(len(gid)))),shape=(len(gname),len(rows)))
    forecast=np.array(f)[:,None];majority=np.array(b)[:,None]
    def errors(ww,pw):
        target_b=(yes@ww)/(avail@ww)
        actual=(1-majority)+(2*majority-1)*target_b
        return np.sum(pw*(prompt@(forecast-actual)),axis=0)/pw.sum(axis=0)
    point=float(errors(np.ones((len(workers),1)),np.ones((len(gname),1)))[0])
    rng=np.random.default_rng(314159);all_errors=[]
    for _ in range(30):
        ww=rng.exponential(size=(len(workers),100))
        pw=rng.exponential(size=(len(gname),100))
        all_errors.extend(errors(ww,pw))
    return {'test_prompts':len(gname),'target_workers':len(workers),'signed_error':point,
        'crossed_prompt_target_worker_percentiles':np.quantile(all_errors,[.025,.975]).tolist()}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();check_inputs(a.data);groups=defaultdict(list)
    for d,g,k,vs in binary_benchmarks(a.data):
        if not split(g) or d not in ['Reddit','CoVal','DICES-350','DICES-990']:continue
        source=[v for w,v in vs.items() if split_hash('reserved-worker:'+w)%3!=0]
        held={w:v for w,v in vs.items() if split_hash('reserved-worker:'+w)%3==0}
        if len(source)>=5 and held:groups[d].append((g,(len(source),sum(source)),held))
    result={d:check(rows) for d,rows in sorted(groups.items())}
    a.out.write_text(json.dumps(result,indent=2)+'\n')
