"""Keep upstream ASC unchanged and vary only the correction, on a shared bill."""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
from random import Random

from .evaluate import ROOT,load
from .open_baseline import Engine
from . import score

SEED=351819


class Coin:
    """Fixed test double for checking both audit assignments."""
    def __init__(self,flag):
        self.flag=flag
    def random(self):
        return 0. if self.flag else .99


def main(args):
    engine=Engine(args.data,args.cache,args.offline)
    reference={}
    for name in ('scores','last/scores'):
        reference.update(json.loads((args.results/(name+'.json')).read_text()))
    log=dict(scope='Both potential audit assignments checked on one predetermined random order '
                   'per panel. Expected savings and RMSE are the separate analytic random-order '
                   'results at the original 10% voluntary audit rate, not a simulated score.',
             seed=SEED,threshold=.95,rate=.1,sources={})
    rng=Random(SEED)
    for name in ('qwen','llama','hard','gsm','gsm_new'):
        arrays=load(args.data,name,32)[:3]
        stats=Counter()
        for g,y,t in zip(*arrays):
            rows=list(zip(g.tolist(),y.tolist(),t.tolist()))
            rng.shuffle(rows)
            original=None
            for flag in (False,True):
                paid=[]
                def consume():
                    paid.append(rows[len(paid)])
                    return paid[-1]
                paired=engine.paired_asc(consume,Coin(flag))
                raw=paired['upstream']
                if original is None:
                    original=raw
                assert original==raw and len(paid)==paired['calls']
                assert paired['tokens']==sum(v[2] for v in paid)
                assert len(paid)==(32 if flag else raw.calls)
                for method,z in paired['scores'].items():
                    v,n,c,early=score.run(32,'asc95',iter(rows).__next__,Coin(flag),method=method)
                    assert isclose(v,z,rel_tol=0,abs_tol=1.e-12) and n==paired['calls'] and c==paired['tokens']
                    assert early==(raw.calls<32)
                    stats['score_checks']+=1
                stats['audit_assignments']+=1
            stats['upstream_hits']+=int(original.calls<32)
            stats['rows']+=1
        ref=reference[name+'/32']['rules']['asc95']['audits']['0.1']
        methods=('naive','ipw','independent','pooled')
        assert len({ref[k]['cost_pct'] for k in methods})==1
        log['sources'][name]=dict(stats,expected_saving_pct=100-ref['pooled']['cost_pct'],
                    conditional_rmse_pp={k:ref[k]['rmse_pp'] for k in methods})
        print(name,dict(stats),flush=True)
    log['checks']=sum(v['score_checks'] for v in log['sources'].values())
    return log


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--results',type=Path,default=ROOT/'results/maj')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/asc_ablation.json')
    args=p.parse_args()
    args.out.write_text(json.dumps(main(args),indent=2,allow_nan=False)+'\n')
