"""Hindsight control: optimize screening on no positive grades, with no voting.

Mixing two horizons here retains the chosen horizon for the correction. This
is the exact convex hull of standalone rules, not an optimum over joint scores.
"""
from pathlib import Path
import argparse
import json
from math import comb
import numpy as np
if __package__:
    from .evaluate import ROOT
    from .screen import collections
else:
    from evaluate import ROOT
    from screen import collections


def analyze(arrays, row):
    g,y,c = arrays
    n,k = g.shape
    assert k==32 and not y[g<0].any()
    full = []
    for labels,grades in zip(g,y):
        hist = np.bincount(labels[labels>=0])
        if len(hist):
            full.append(np.mean([grades[labels==i].mean() for i in np.flatnonzero(hist==hist.max())]))
        else:
            full.append(0.)
    target = np.array(full)
    assert abs(target.mean()*100-row['target_pct'])<1.e-10
    # For a prefix of L negatives, its conditional expected fee is L times
    # the average fee of a negative slot. If no positive exists, Y is zero.
    z = (y==0).sum(1)
    cost = c.sum(1)
    neg = ((y==0)*c).sum(1)/np.maximum(1,z)
    chance = np.array([[comb(h,l)/comb(k,l) for h in range(k+1)] for l in range(1,k+1)])[:,z]
    skipped = 100*(chance*(cost-np.arange(1,k+1)[:,None]*neg)).sum(1)/cost.sum()
    v = 10000*np.sum(target**2*chance/np.where(chance==1,1,1-chance),axis=1)/n**2
    assert np.all(np.diff(v)<=1.e-11) and np.all(np.diff(skipped)<=1.e-10)
    base = row['methods']['zeros']['corrected']
    assert abs((100-base['cost_pct'])-skipped[15])<1.e-8
    assert abs(base['rmse_pp']**2-v[15])<1.e-8
    result = {}
    for key,t in [('matched',row['methods']['combined']['corrected']['rmse_pp']),('half',.5)]:
        # A 2-constraint LP has a vertex supported on at most two arms.
        ok = np.flatnonzero(v<=t**2+1.e-14)
        best = int(ok[0])
        value,i,j,weight = skipped[best],best,best,1.
        for a in range(best):
            for b in ok:
                w = max(0.,(t**2-v[b])/(v[a]-v[b]))
                score = w*skipped[a]+(1-w)*skipped[b]
                if score>value:
                    value,i,j,weight = score,a,int(b),w
        result[key] = dict(limit_pp=t,best_L=best+1,best_fixed_saving_pct=skipped[best],
                        mixture_saving_pct=value,horizons=[i+1,j+1],first_weight=weight)
    return result


def main(data, results):
    read = lambda key: json.loads((results/(key+'.json')).read_text())
    mt,screen = read('mt')['cells'], read('screen')['sources']
    sources = {key:analyze(arrays,screen[key]) for key,arrays in collections(data)}
    cells = {}
    for key,row in mt.items():
        with np.load(data/'mt'/(key+'.npz'),allow_pickle=False) as f:
            cells[key] = analyze([f[k] for k in ('group','grade','tokens')],row)
    delta = np.array([100-mt[k]['methods']['combined']['corrected']['cost_pct']-
                      v['matched']['mixture_saving_pct'] for k,v in cells.items()])
    summary = dict(cheaper_combined=int((delta>1.e-8).sum()),mean_saving_gain_pp=delta.mean(),
                   oracle_passed_half=sum(1 for a in cells.values() if a['half']['mixture_saving_pct']>=25))
    print('Matched cost compared with a tuned zero screen',summary)
    return dict(scope='Exploratory oracle baseline. Choose a mixture of up to two standalone '
                      'no-positive screens with L from 1 to 32 on the same full test data.',
                sources=sources,cells=cells,mt_summary=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--results',type=Path,default=ROOT/'results/maj')
    args=p.parse_args()
    result=main(args.data,args.results)
    (args.results/'zero_frontier.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
