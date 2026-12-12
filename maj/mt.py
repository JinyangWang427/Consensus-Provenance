"""Apply the frozen grade screen on all 42 OLMo MT panels and compare rankings."""
import argparse
from collections import defaultdict
from itertools import combinations
from math import sqrt
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import screen, mixture
    from .evaluate import ROOT, RULES
    from .score import panel
else:
    import screen, mixture
    from evaluate import ROOT, RULES
    from score import panel

SEED, TRIALS = 93517, 5000


def menu(arrays, tables):
    groups, grades, tokens = arrays
    names = RULES + ('zeros','truncated','combined')
    values = []
    raw = {}
    for name in names:
        if name in tables:
            v = tables[name][:,[1,2,3,5]]
        else:
            rec = [panel(x,y,t,name) for x,y,t in zip(groups,grades,tokens)]
            v = np.array([[p.early,p.bias,p.risk,p.tokens] for p in rec],float)
        values.append(v)
        if name in ('asc95','asc99','f2r'):
            e,b,r,c = v.T
            raw[name] = dict(bias_pp=100*b.mean(),cost_pct=100*c.sum()/tokens.sum(),
                             rmse_pp=100*sqrt((r-b*b).mean()/len(b)+b.mean()**2))
    e,b,r,c = np.stack(values,axis=1).transpose(2,0,1)
    d = mixture.Data(np.ones_like(e),b,r,c,tokens.sum(1).astype(float),tables['combined'][:,0],names)
    bound = {}
    for key, goal in (('matched',screen.stats({'combined':tables['combined']})['methods']['combined']['corrected']['rmse_pp']),
                      ('half',.5)):
        # Artificial e=1 restricts the correction to the independent full arm.
        if goal > 0:
            bound[key] = mixture.fit(d,(goal/100)**2*len(d),'pooled')
        else:
            # With a zero variance constraint, every selected arm must have
            # identically zero early residual on every panel.
            best = max([0.] + [s for s,u in zip(d.savings(),r.sum(0)) if u==0])
            bound[key] = dict(calibration=dict(cost_pct=100*(1-(1-mixture.FLOOR)*best),rmse_pp=0.),
                              cost_gap_pp=0., limit=0.)
    return dict(raw=raw,audit_only=bound)


def simulate(rows, rng):
    # E[Z 1_E] = b+e*Y. There are just three possible terminal outcomes per item.
    y,e,b,r = rows[:,:4].T
    a = b + e*y
    assert np.min(a) >= -1.e-12 and np.max(a-e) <= 1.e-12
    adj = -np.divide(b,1-e,out=np.zeros_like(b),where=e<1)
    noisy = (e>0)&((a>0)|(y>0))
    sums = np.full((2,TRIALS),y[~noisy].sum())
    for lo in range(0,TRIALS,250):
        u = rng.random((250,int(noisy.sum())))
        hit = u < e[noisy]
        one = u < a[noisy]
        for j,done in enumerate((y,y+adj)):
            sums[j,lo:lo+250] += np.where(hit,one,done[noisy]).sum(axis=1)
    mean = 100*np.array([y.mean()+b.mean(),y.mean()])
    variances = 1.e4*np.array([(r-b*b).sum(),(r+(1-e)*adj**2).sum()])/len(y)**2
    scores = 100*sums/len(y)
    assert np.all(abs(scores.mean(1)-mean) < 8*np.sqrt(np.maximum(variances,0)/TRIALS)+1.e-9)
    return scores,mean,variances


def ranking(left, right):
    a,x,v = left
    b,y,w = right
    delta = x[1]-y[1]
    sign = np.sign(delta) if abs(delta)>1.e-10 else 0
    out = dict(gap_pp=delta,tie=bool(not sign))
    for j,name in enumerate(('raw','corrected')):
        margin = (a[j]-b[j])*sign
        out[name] = dict(gap_bias_pp=x[j]-y[j]-delta,
            gap_rmse_pp=sqrt(max(0,v[j]+w[j])+(x[j]-y[j]-delta)**2),
            reversed_in_expectation=bool((x[j]-y[j])*sign < -1.e-10) if sign else None,
            error_rate=float(np.mean((margin < -1.e-10)+.5*(abs(margin)<=1.e-10))) if sign else None)
    return out


def report(banks, pairs, n):
    subset = [v for v in banks.values() if v['n']>=n]
    comparisons = [p for p in pairs if p['n']>=n]
    res = {'panels':len(subset),'pairs':len(comparisons)}
    for key in ('combined','veto3','zeros','truncated'):
        scores = [v['methods'][key] for v in subset]
        box = res[key] = dict(passed=sum(s['passes'] for s in scores),
                mean_savings_pct=np.mean([100-s['corrected']['cost_pct'] for s in scores]),
                lower_rmse=int(sum(s['corrected']['rmse_pp']<s['raw']['rmse_pp']-1.e-10 for s in scores)))
        if key in ('combined','veto3'):
            use = [p[key] for p in comparisons if not p[key]['tie']]
            res['non_ties'] = len(use)
            for method in ('raw','corrected'):
                box[method] = dict(reversals=sum(p[method]['reversed_in_expectation'] for p in use),
                    mean_error_rate=np.mean([p[method]['error_rate'] for p in use]),
                    mean_gap_rmse_pp=np.mean([p[key][method]['gap_rmse_pp'] for p in comparisons]))
    for k in ('matched','half'):
        diffs = np.array([v['control']['audit_only'][k]['calibration']['cost_pct']-
                         v['methods']['combined']['corrected']['cost_pct'] for v in subset])
        res[k] = dict(cheaper=int((diffs>1.e-6).sum()),mean_savings_advantage_pp=diffs.mean(),
                      max_opt_gap_pp=max(v['control']['audit_only'][k]['cost_gap_pp'] for v in subset))
    return res


def main(data):
    banks,pairs = {},[]
    blocks = defaultdict(list)
    rng = np.random.default_rng(SEED)
    for path in sorted((data/'mt').glob('*.npz')):
        model,prompt,task = path.stem.split('__')
        with np.load(path,allow_pickle=False) as f:
            g,y,c = arrays = tuple(f[k] for k in ('group','grade','tokens'))
            assert g.shape==y.shape==c.shape==(len(f['ids']),32)
            assert np.all(y[g<0]==0)
        rows = screen.evaluate(arrays)
        cell = banks[path.stem] = screen.stats(rows)
        cell['control'] = menu(arrays,rows)
        cell['invalid_fraction'] = (g<0).mean()
        z = cell['methods']['combined']['corrected']
        print(path.stem, round(100-z['cost_pct'],3),round(z['rmse_pp'],3),flush=True)
        blocks[prompt,task].append((model,len(g),{k:simulate(rows[k],rng) for k in ('veto3','combined')}))
    assert len(banks)==42 and len(blocks)==14
    for (prompt,task),members in blocks.items():
        assert len(members)==3
        for (l,n,a),(r,m,b) in combinations(members,2):
            assert n==m
            diffs = {k:ranking(a[k],b[k]) for k in a}
            assert abs(diffs['combined']['gap_pp']-diffs['veto3']['gap_pp'])<1.e-10
            pairs.append(dict(prompt=prompt,task=task,left=l,right=r,n=n,**diffs))
    assert len(pairs)==42
    summary = {key:report(banks,pairs,n) for key,n in [('all',0),('large',500)]}
    print(json.dumps(summary,indent=2))
    return dict(scope='Fixed public panels. Unweighted means over cells or pairs. Conditional on random orders. '
                      'Simulated ranking ties count half, full ties excluded from sign metrics. '
                      'Cost control pools only active audits, with hindsight choice among 14 rules.',
                seed=SEED,trials=TRIALS,summary=summary,cells=banks,pairs=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/mt.json')
    args=p.parse_args()
    args.out.write_text(json.dumps(main(args.data),indent=2,allow_nan=False)+'\n')
