"""Exact conditional scores for iid redraws of an archive, plus fixed-list replays."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from community_forecast import LANGUAGES, eligible, sources
from estimation import margin_statistics, source_hist
from finite_risk import POLICIES, SIZES, design, population, scaled_risk, worst
from forecast import split
from retained_baselines import coefficients, compare

BOOT = 3000


def read(path):
    return json.loads(path.read_text())


def cohorts(data, packets):
    rows = defaultdict(list)
    for line in (data/'independent-source.jsonl').read_text().splitlines():
        r = json.loads(line)
        if set(r) != {'mode','dataset','group','item','source'} or r['mode']=='all':
            raise ValueError('Expected unpooled source records')
        if r['source'][0] >= 5:
            rows[r['dataset'], r['mode'], split(r['group'])].append(r)
    held = read(data/'audit-counts.json')
    for key, ref in read(data/'retention_audit.json').items():
        name, mode, fold = key.split('/')
        f = int(fold.removeprefix('fold'))
        yield key, rows[name, mode, f], rows[name, mode, 1-f], held, ref
    src, roster = sources(packets)
    raw = read(packets/'reserved.json')
    for lang in LANGUAGES:
        def adapt(k, v):
            return {'item': k, 'group': v['group'], 'source': (v['n'],v['yes'])}
        test = [adapt(k, v) for k, v in eligible(src, roster, lang).items()]
        train = [adapt(k, v) for k, v in src.items() if v['lang']==lang and v['fit'] and v['n']>=5]
        keys = [t['item'] for t in test]
        votes = {k: (len(raw[k]), sum(raw[k].values())) for k in keys}
        yield 'Community/'+lang, test, train, votes, None


def prompt_law(test, held):
    bins = defaultdict(list)
    for row in test:
        hist, hits = margin_statistics(row['source'], 5, held[row['item']])
        bins[row['group']].append(np.r_[hist, hits])
    x = np.stack([np.mean(bins[g], axis=0) for g in sorted(bins)])
    rng = np.random.default_rng(191847)
    samples = [x[rng.integers(len(x), size=(100, len(x)))].mean(axis=1) for _ in range(BOOT//100)]
    return len(x), np.vstack([x.mean(axis=0), *samples])


def fixed_list(test, train, held, ref, frozen):
    sizes = Counter(r['group'] for r in test)
    a = np.array([1./sizes[r['group']] for r in test])
    d = np.array([source_hist(r['source'], 5) @ POLICIES['retained'] for r in test])
    n = max(1, round(float((a @ d)**2 / ((a*a) @ d))))
    w, lo, hi = design(n, 'retained')
    replay = compare(test, train, held, ref, {'finite': w})
    for method, measure in frozen['methods'].items():
        for k in ('realized_batch_RMSE', 'realized_batch_MAE', 'forecast'):
            np.testing.assert_allclose(replay['methods'][method][k], measure[k], rtol=0, atol=1e-10)
    return {'effective_n': n, 'weights': w.tolist(), 'numerical_scaled_gap': hi-lo,
            'rmse': {k:v['realized_batch_RMSE'] for k,v in replay['methods'].items()}}


def solve(cert):
    result = {}
    for policy in POLICIES:
        result[policy] = {}
        for n in SIZES:
            w, lo, hi = design(n, policy)
            if cert is not None:
                exact = np.array(cert[policy][str(n)]['weights'])
                np.testing.assert_allclose(exact, w, atol=1e-5, rtol=0)
                w = exact
            val = worst(w, n, policy)[1]
            np.testing.assert_allclose(val, hi, atol=1e-8, rtol=0)
            result[policy][n] = {'weights': w.tolist(), 'numerical_scaled_gap': hi-lo,
                                 'worst_rmse': float(np.sqrt(val/n)),
                                 'population_worst_rmse': float(np.sqrt(worst(population(policy), n, policy)[1]/n))}
    return result


def score(laws, methods, spec, policy, prompts):
    q, r = np.split(laws * np.tile(POLICIES[policy], 2), 2, axis=1)
    d = q.sum(axis=1, keepdims=True)
    q, r = q/d, r/d
    out = {'coverage': float(d[0,0]), 'agreement': float(r[0].sum()),
           'margin_mass': q[0].tolist(), 'joint_hit_mass': r[0].tolist(), 'sizes': {}}
    for n in SIZES:
        w = {'finite': spec[n]['weights'], 'population': population(policy),
             **{k:v for k,v in methods.items() if k!='hidden_ballot'}}
        vectors = np.stack(list(w.values()))
        rmse = np.sqrt(np.maximum(0, scaled_risk(q, r, vectors, n)/n))
        delta = rmse[1:, :1] - rmse[1:]
        out['sizes'][n] = {k: {'rmse': float(rmse[0,i]), 'bias': float(q[0] @ vectors[i]-r[0].sum()),
                               'finite_minus_method_95': (np.quantile(delta[:,i], [.025,.975]).tolist()
                                    if i and prompts>1 else None)}
                           for i,k in enumerate(w)}
    return out


def run(data, packets, refs, cert):
    designs = solve(cert)
    old = read(refs/'retained_baselines.json')['cohorts']
    community = read(refs/'community_audit.json')['cohorts']
    result = {}
    for key, test, train, held, ref in cohorts(data, packets):
        if {r['group'] for r in test} & {r['group'] for r in train}:
            raise ValueError('Overlapping fit/test prompts')
        methods = coefficients(train)
        count, laws = prompt_law(test, held)
        row = {'test_prompts':count, 'test_items':len(test), 'fit_prompts':len({r['group'] for r in train})}
        for policy in POLICIES:
            row[policy] = score(laws, methods, designs[policy], policy, count)
        if ref:
            row['fixed_list'] = fixed_list(test, train, held, ref, old[key])
            np.testing.assert_allclose(row['retained']['agreement'], ref['point']['observed'], atol=1e-12)
        else:
            rates = community[key.split('/')[1]]['rates']
            h = np.array(row['retained']['margin_mass'])
            np.testing.assert_allclose([row['retained']['agreement'], h @ methods['crossfit_beta_binomial']],
                                       [rates['observed'], rates['beta']], atol=1e-12)
        result[key] = row
    if len(result) != 14:
        raise ValueError('Unexpected cohort count')
    return {'scope':'Retrospective archive-conditional scores for the realized next votes on N iid accepted '
                    'records. Coverage policies have different targets. Intervals resample prompts with the '
                    'fitted priors and worker pools fixed. The separate fixed-list replay uses heuristic sizes.',
            'protocol': 'study/finite_protocol.md', 'prompt_replicates':BOOT,
            'coefficients': 'certified' if cert else 'numerical', 'designs': designs, 'cohorts':result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--packets', type=Path, required=True)
    parser.add_argument('--refs', type=Path, default=Path('results'))
    parser.add_argument('--certificate', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = run(args.data, args.packets, args.refs, read(args.certificate) if args.certificate else None)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
