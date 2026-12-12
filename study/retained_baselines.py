"""Compare estimators on identical retained batches using the output directory of study/run.py.

python study/retained_baselines.py --data data/reproduction --out data/retained_baselines.json
The beta-binomial prior is fitted on source histograms from the complementary prompt fold.
This is a retrospective sensitivity analysis. Simulations condition on the archived items and votes.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from estimation import analytic_rules, beta_binomial, margin_statistics, panel_draws, source_hist
from forecast import grouped, split
from retention_forecast import rule

REPLICATES = 2000


def coefficients(training):
    _, hidden = rule(5)
    simple = analytic_rules(5)
    methods = {'hidden_ballot': hidden, 'vote_share': simple['within_panel'],
               'ordinary_LOO_random_tie': simple['leave_one_out']}
    if training:
        hist = grouped([(r['group'], source_hist(r['source'], 5)) for r in training])
        methods['crossfit_beta_binomial'] = beta_binomial(5, hist.mean(axis=0))
    return methods


def compare(rows, training, reserved, reference, extra_methods=None):
    accept, _ = rule(5)
    methods = coefficients(training)
    if extra_methods:
        if methods.keys() & extra_methods.keys():
            raise ValueError('An extra method would overwrite a frozen baseline')
        methods.update(extra_methods)
    w = np.stack(list(methods.values()))
    sizes = Counter(r['group'] for r in rows)
    bins = defaultdict(list)
    rng = np.random.default_rng(284107)
    mass = np.zeros(REPLICATES)
    hits = np.zeros(REPLICATES)
    draw_hist = np.zeros((3, REPLICATES))
    for r in sorted(rows, key=lambda v: v['item']):
        group = r['group']
        held = reserved[r['item']]
        hist, support = margin_statistics(r['source'], 5, held)
        bins[group].append(np.r_[hist * accept, support @ accept])

        # Each method sees exactly the same panel, release coin and reserved ballot.
        k = rng.choice(6, size=REPLICATES, p=panel_draws(*r['source'], 5))
        j = np.minimum(k, 5-k)
        kept = rng.random(REPLICATES) < accept[j]
        agrees = (rng.random(REPLICATES) < held[1]/held[0]) == (k > 2)
        weight = 1/(len(sizes)*sizes[group])
        mass += weight*kept
        hits += weight*kept*agrees
        for index, retained_count in enumerate(draw_hist):
            retained_count += weight*kept*(j == index)

    x = np.stack([np.mean(bins[g], axis=0) for g in sorted(bins)])
    avg = x.mean(axis=0)
    coverage = avg[:3].sum()
    observed = avg[3]/coverage
    hist = avg[:3]/coverage
    errors = w @ hist - observed
    rng = np.random.default_rng(927043)
    samples = x[rng.integers(len(x), size=(3000,len(x)))].mean(axis=1)
    boot = (samples[:,:3] @ w.T - samples[:,3,None]) / samples[:,:3].sum(axis=1)[:,None]
    nonempty = mass > 0
    realized = (w @ draw_hist[:,nonempty] - hits[nonempty])/mass[nonempty]
    np.testing.assert_allclose([coverage, observed, errors[0]],
                               [reference['point'][k] for k in ('coverage','observed','signed_error')], atol=1e-12)
    np.testing.assert_allclose(np.quantile(realized[0],[.025,.975]),
                               reference['single_panel_coin_auditor']['signed_error_conditional_archive_percentiles'], atol=1e-12)
    np.testing.assert_allclose(errors[1:3]-errors[0], np.array([.6,.3])*hist[2], atol=1e-12)
    return {
        'test_prompts':len(x), 'test_pairs':len(rows),
        'beta_training_prompts':len({r['group'] for r in training}),
        'coverage':coverage, 'reserved_support':observed, 'retained_margin_proportions':hist.tolist(),
        'nonempty_realizations':int(nonempty.sum()),
        'methods':{name:{
            'forecast':float(w[i]@hist), 'signed_error':float(errors[i]),
            'signed_error_prompt_bootstrap_95pct':np.quantile(boot[:,i],[.025,.975]).tolist() if len(x)>1 else None,
            'realized_batch_RMSE':float(np.sqrt(np.mean(realized[i]**2))),
            'realized_batch_MAE':float(np.mean(np.abs(realized[i]))),
        } for i,name in enumerate(methods)}
    }


def run(data):
    rows = defaultdict(list)
    for line in (data/'independent-source.jsonl').read_text().splitlines():
        r = json.loads(line)
        if set(r) != {'dataset','group','item','mode','source'} or r['mode']=='all':
            raise ValueError('Expected unpooled source records')
        if r['source'][0] >= 5:
            rows[r['dataset'],r['mode'],split(r['group'])].append(r)
    reference = json.loads((data/'retention_audit.json').read_text())
    held = json.loads((data/'audit-counts.json').read_text())
    result = {}
    for key, ref in reference.items():
        name, mode, fold = key.split('/')
        test = int(fold.removeprefix('fold'))
        result[key] = compare(rows[name,mode,test], rows[name,mode,1-test], held, ref)
    return {'scope':'Post-hoc comparison. The prompt bootstrap conditions on worker pools and the fitted prior. Realized-batch RMSE and MAE include one randomly drawn reserved vote per item and condition on these archives.',
            'replicates':REPLICATES, 'cohorts':result}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(run(args.data),indent=2,allow_nan=False)+'\n')
