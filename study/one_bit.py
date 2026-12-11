"""Truthful, randomized one-bit publication for the population forecast."""
from collections import Counter
import argparse
import json
from pathlib import Path

import numpy as np

from estimation import analytic_rules,panel_draws
from forecast import split


def evaluate(rows):
    a=analytic_rules(5)['minimax_counts']
    lo,hi=a[2],a[0]
    ask_unanimous=(hi-a[1])/(hi-lo)
    # Endpoint margins are deterministic. At 4:1, a 'yes' is returned only
    # for the weaker question ("at least four in the majority?").
    decoded=np.array([hi,hi*(1-ask_unanimous)+lo*ask_unanimous,lo])
    np.testing.assert_allclose(decoded,a,atol=1e-14)
    result={}
    for d,mode in [('Reddit','reserved'),('CoVal','reserved'),('DICES-350','reserved'),
                   ('DICES-990','reserved'),('SummEval-4','crowd-to-expert')]:
        selected=[r for r in rows if r['dataset']==d and r['mode']==mode and r['source'][0]>=5 and split(r['group'])]
        sizes=Counter(r['group'] for r in selected);wj=[]; margins=[]
        for r in selected:
            k=np.random.default_rng(int(r['item'][:16],16)).choice(6,p=panel_draws(*r['source'],5))
            margins.append(min(k,5-k));wj.append(1/(len(sizes)*sizes[r['group']]))
        margins=np.array(margins);wj=np.array(wj)
        full=wj@a[margins]
        mid=margins==1; wm=wj[mid]
        sd=np.sqrt(np.sum(wm**2)*(a[1]-lo)*(hi-a[1]))
        sim=np.random.default_rng(84210).binomial(1,1-ask_unanimous,size=(5000,len(wm)))
        noise=(hi-lo)*(sim-(1-ask_unanimous))@wm
        result[d]={'full_count_forecast':float(full),'mid_split_weight':float(wm.sum()),
            'one_bit_added_conditional_sd':float(sd),'simulated_noise_percentiles':np.quantile(noise,[.025,.975]).tolist()}
    return {'probability_of_unanimity_question':float(ask_unanimous),'decoded_levels':[float(lo),float(hi)],'datasets':result}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();rows=[json.loads(s) for s in a.source.read_text().splitlines()]
    a.out.write_text(json.dumps(evaluate(rows),indent=2)+'\n')
