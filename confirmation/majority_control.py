"""Direction accuracy on all pairs, including panels that would fail the unanimity gate."""
import argparse
from collections import defaultdict
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path

import numpy as np

from panel_size import GRADES,PANELS,POS_COUNTS,TRIPLES,source_rows,split_hash


def directions(panel):
    # Split mass equally if the signed majority has tied. A neutral outside
    # rater endorses neither direction, as in the main ordinal experiment.
    def b_probability(sign_sum):return .5*(1+np.sign(sign_sum))
    signed=np.sign(panel)
    scores=np.array([b_probability(sum(signed[i] for i in t)) for t in TRIPLES])
    ranges=np.array([max(panel[i] for i in t)-min(panel[i] for i in t) for t in TRIPLES])
    return [scores.mean(),scores[ranges==ranges.min()].mean(),b_probability(signed.sum())]


DIR=np.array([directions(p) for p in PANELS])


@lru_cache(maxsize=12000)
def measure(counts,out):
    n=sum(counts)
    mass=np.array([math.prod(math.comb(a,b) for a,b in zip(counts,c)) for c in POS_COUNTS])/math.comb(n,5)
    if out is None:
        neg=(sum(counts[:2])-POS_COUNTS[:,:2].sum(1))/(n-5)
        pos=(sum(counts[3:])-POS_COUNTS[:,3:].sum(1))/(n-5)
    else:
        neg=np.full(len(DIR),sum(out[:2])/sum(out))
        pos=np.full(len(DIR),sum(out[3:])/sum(out))
    return mass@(pos[:,None]*DIR+neg[:,None]*(1-DIR))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("coval","infinity","output"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args(); groups=defaultdict(lambda:defaultdict(list))
    for name,g,v,o in source_rows(a.coval,a.infinity):
        if split_hash(g)%2!=1:continue
        counts=tuple(v.count(grade) for grade in GRADES)
        oc=tuple(o.count(grade) for grade in GRADES) if o is not None else None
        groups[name][g].append(measure(counts,oc))
    result={}
    for name,blocks in groups.items():
        z=np.array([np.mean(rows,axis=0) for rows in blocks.values()])
        diff=z[:,1]-z[:,0];rng=np.random.default_rng(20261212)
        ci=np.quantile(diff[rng.integers(len(z),size=(3000,len(z)))].mean(1),[.025,.975])
        result[name]={"public_random3_majority":float(z[:,0].mean()),
                      "public_closest3_of_5_majority":float(z[:,1].mean()),
                      "original5_majority":float(z[:,2].mean()),
                      "closest_minus_random3_all_pair_agreement":float(diff.mean()),
                      "prompt_bootstrap_CI":ci.tolist()}
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
