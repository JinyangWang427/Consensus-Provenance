"""Compute the analytic predictions with access only to the unpooled source records."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from estimation import analytic_rules, source_hist


def restricted_forecasts(source):
    cohorts=defaultdict(lambda:defaultdict(list))
    for line in source.read_text().splitlines():
        r=json.loads(line)
        if set(r)!={'dataset','group','item','mode','source'} or r['mode']=='all':
            raise ValueError('This program takes only separate-source records with no audit or pooled fields')
        if int(r['group'][:16],16)%2==0:continue
        for n in (3,5):
            if r['source'][0]>=n:
                key=f"{r['dataset']}/{r['mode']}/{n}"
                cohorts[key][r['group']].append(source_hist(r['source'],n))
    out={}
    for k,groups in sorted(cohorts.items()):
        avg=np.mean([np.mean(groups[g],axis=0) for g in sorted(groups)],axis=0)
        n=int(k.split('/')[-1])
        out[k]={'test_prompts':len(groups),'test_items':sum(len(x) for x in groups.values()),
                'hist':avg.tolist(),'minimax_forecast':float(avg@analytic_rules(n)['minimax_counts'])}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(restricted_forecasts(a.source),indent=2,allow_nan=False)+'\n')
