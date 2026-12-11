"""Post-hoc check of judge ranking with the displayed winner vs a reserved human ballot."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from disclosure import scores
from disclosure_examples import coval_examples
from panel_size import COVAL_SHA, GATES, GRADES, POS_COUNTS
from infinity import read_data
from score_judge import digest


@lru_cache(maxsize=None)
def references(counts, rule=1):
    # Expected mass of accepted draws, and expected B endorsement under each reference.
    total = sum(counts)
    mass = np.array([math.prod(math.comb(n, k) for n, k in zip(counts, panel))
                     for panel in POS_COUNTS]) / math.comb(total, 5)
    public = GATES[:, rule, :]
    accepted = public.sum(axis=1)
    rest = np.asarray(counts)-POS_COUNTS
    prob_b = (rest[:, 3:].sum(axis=1)+.5*rest[:, 2])/(total-5)
    return mass @ accepted, mass @ public[:, 1], mass @ (accepted*prob_b)


def check(rows, qwen, sky, rule):
    grouped = defaultdict(list)
    for key, group, votes in rows:
        if int(group[:16], 16)%2 != 1 or key not in qwen or key not in sky:
            continue
        n, public_b, outside_b = references(tuple(votes.count(v) for v in GRADES), rule)
        terms = [n]
        for ref_b in [public_b, outside_b]:
            for margin in [qwen[key], sky[key]]:
                terms.append(.5*n+np.sign(margin)*(ref_b-.5*n))
        grouped[group].append(terms)
    g = np.array([np.mean(terms,axis=0) for terms in grouped.values()])
    def stats(obs):
        actual = obs[..., 1:]/obs[..., [0]]
        pub = actual[..., 1]-actual[..., 0]
        ext = actual[..., 3]-actual[..., 2]
        qwen_change = actual[..., 0]-actual[..., 2]
        sky_change = actual[..., 1]-actual[..., 3]
        return np.stack([*np.moveaxis(actual,-1,0), pub, ext, pub-ext, qwen_change, sky_change],axis=-1)
    estimate=stats(g.sum(axis=0))
    rng=np.random.default_rng(20261212)
    draws=stats(g[rng.integers(len(g),size=(3000,len(g)))].sum(axis=1))
    names=['public_qwen','public_skywork','outside_qwen','outside_skywork',
           'skywork_minus_qwen_public','skywork_minus_qwen_outside','public_minus_outside_gap',
           'qwen_public_minus_outside','skywork_public_minus_outside']
    return dict(heldout_prompts=len(g), heldout_pairs=sum(map(len,grouped.values())),
                metrics={k:dict(estimate=float(v),paired_prompt_CI=b.tolist()) for k,v,b in
                         zip(names,estimate,np.quantile(draws,[.025,.975],axis=0).T)})


if __name__=='__main__':
    import hashlib
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['coval','infinity','scores','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if hashlib.sha256(a.coval.read_bytes()).hexdigest()!=COVAL_SHA:
        raise ValueError('Unexpected CoVal input')
    cv=((r['id'],r['group'],list(r['raters'].values())) for r in coval_examples(a.coval))
    inf=((digest('\0'.join([r['user_query'],r['response_1'],r['response_2']])),
          digest(r['user_query']),[-v for v in r['human_labels']]) for r in read_data(a.infinity))
    result={'design':'Exploratory follow-up, existing held-out prompts. Compare two frozen judges on identical panel-draw events for which the released three endorse one direction. Score each judge against the released direction and separately against a random ballot outside all five. Half credit for neutral and for a judge tie. The random-three control conditions on three uniformly sampled source ballots being unanimous and holds out all five source votes, so eligibility can change. Equal weight per prompt before conditioning. Paired 95% prompt bootstrap intervals.'}
    for name,rows in [('coval',cv),('infinity',inf)]:
        records=list(rows)
        qwen=scores(a.scores/(name+'-7B.jsonl.gz'))
        sky=scores(a.scores/(name+'-sky.jsonl.gz'))
        result[name]=check(records,qwen,sky,1)
        result[name]['random_three_unanimous_control']=check(records,qwen,sky,0)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
