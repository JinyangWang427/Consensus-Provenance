"""Compute release probabilities and cohort forecasts using only unpooled source records."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from estimation import source_hist
from forecast import split


def rule(n):
    m = (n-1)//2
    if n < 3 or n != 2*m+1:
        raise ValueError("Need odd panel size at least three")
    accept = np.ones(m+1)
    accept[m] = m/n
    score = 1-np.arange(m+1)/n
    score[m] = 0
    return accept, score


def projections(path):
    groups = defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if set(r) != {'dataset','group','item','source','mode'} or r['mode']=='all':
            raise ValueError("Requires unpooled source-only records")
        if r['source'][0] < 5:
            continue
        fold = split(r['group'])
        if not fold and (r['dataset'],r['mode']) != ('Reddit','reserved'):
            continue
        key = f"{r['dataset']}/{r['mode']}/fold{fold}"
        groups[key][r['group']].append(source_hist(r['source'],5))
    accept,score = rule(5)
    out = {}
    for k, prompts in sorted(groups.items()):
        h = np.mean([np.mean(prompts[g],axis=0) for g in sorted(prompts)],axis=0)
        coverage = h@accept
        out[k] = {'prompts':len(prompts),'pairs':sum(len(x) for x in prompts.values()),
                  'coverage':float(coverage),'forecast':float((h@(accept*score))/coverage)}
    return out


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.write_text(json.dumps(projections(args.source),indent=2)+'\n')
