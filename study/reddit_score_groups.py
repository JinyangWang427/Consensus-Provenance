"""Retrospective Reddit audit by absolute score difference of two frozen judges.

Run after curve_replay.py. The official train split determines two cutoffs.
The hash folds of the cached judges are only file partitions, not train/test.
"""
import argparse
import gzip
import json
from math import comb
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DRAWS, SEED = 2000, 709143
POLICIES = {'exact': np.array([1., .4, .1]), 'full': np.ones(3)}


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-11, rtol=0)


def records(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def roster(data, dpo):
    src = {r['item']: r for r in records(data/'independent-source.jsonl')
           if r['dataset'] == 'Reddit' and r['mode'] == 'reserved' and r['source'][0] >= 5}
    train, test = [{r['item']: r['group'] for r in records(dpo/f)}
                   for f in ('train_17.jsonl', 'test.jsonl')]
    if (len(train) != 1083 or len(test) != 835 or set(train.values()) & set(test.values())
            or (train | test) != {k: r['group'] for k, r in src.items()}):
        raise ValueError('Unexpected official split or overlapping train and test prompts')
    return src, train, test


def split_scores(directory, model, src, train, test):
    scores = {}
    for fold, prefix in enumerate(('reddit-fold0-', 'reddit-')):
        with gzip.open(directory/(prefix+model+'.jsonl.gz'), 'rt') as stream:
            for row in map(json.loads, stream):
                k = row['item']
                if (k in scores or not np.isfinite(row['margin'])
                        or int(src[k]['group'][:16], 16) % 2 != fold):
                    raise ValueError('Duplicated, nonfinite or misplaced judge score')
                scores[k] = abs(row['margin'])
    if scores.keys() != src.keys():
        raise ValueError('Judge scores do not cover the complete source roster')
    cutoff = float(np.median([scores[k] for k in train]))
    return cutoff, {k: scores[k] <= cutoff for k in test}


def draws(ballot, m):
    n, y = ballot
    if not 0 <= y <= n or n < m:
        raise ValueError('Invalid ballot counts')
    return np.array([comb(y, j)*comb(n-y, m-j)/comb(n, m) for j in range(m+1)])


def item_mass(source, held):
    # Rows are the original minority count. The first column uses only
    # source ballots. Remaining columns encode joint masses with 0,1,2 objections.
    panel, outside = draws(source, 5), draws(held, 2)
    no, yes = panel[:3], panel[5:2:-1]
    return np.column_stack([no+yes, np.outer(no, outside)+np.outer(yes, outside[::-1])])


def summary(x):
    return dict(point=x[0].tolist(), prompt_95=np.quantile(x[1:], [.025, .975], axis=0).tolist())


def evaluate(mass, policy):
    s = POLICIES[policy]
    q = mass[:, :, 0]
    close(mass[:, :, 1:].sum(2), q)
    weight, kept = q.sum(1), q@s
    if np.any(kept <= 0):
        raise ValueError('Empty score group')
    observed = np.einsum('j,ijh->ih', s, mass[:, :, 1:])/kept[:, None]
    if policy == 'exact':
        predicted = q*s/kept[:, None]
    else:
        _, q41, q32 = (q/weight[:, None]).T
        r = 509/512 - (37/320)*q41 - (463/640)*q32
        z = q41/5 + 3*q32/10
        predicted = np.column_stack([r-z, 2*z, 1-r-z])
    for v in (predicted, observed):
        close(v.sum(1), 1.)
        if v.min() < 0:
            raise ValueError('Projection would be needed. Pooling relies on linearity.')
    error = predicted-observed
    return dict(weight=weight, coverage=kept/weight, predicted=predicted, observed=observed,
                signed_error=error, tv=np.abs(error).sum(axis=1)/2)


def compare(pooled, low, high):
    # Conditional weights must reflect the probability of retention in each
    # group. Normalizing pairs anew within each prompt and group breaks pooling.
    mix = np.stack([x['weight']*x['coverage']/pooled['coverage'] for x in (low, high)])
    close(mix.sum(0), 1.)
    for key in ('predicted', 'observed'):
        close(mix[0, :, None]*low[key]+mix[1, :, None]*high[key], pooled[key])
    tv = mix[0]*low['tv']+mix[1]*high['tv']
    excess = tv-pooled['tv']
    if excess.min() < -2e-11:
        raise ArithmeticError('TV convexity violated')
    excess[np.abs(excess) < 2e-11] = 0.  # remove roundoff at exact equality
    result = {'weighted_group_tv': summary(tv), 'weighted_minus_pooled_tv': summary(excess),
              'low_minus_high': {k: summary(low[k]-high[k])
                                 for k in ('observed', 'predicted', 'signed_error')}}
    for i, (label, row) in enumerate((('low', low), ('high', high))):
        result[label] = {k: summary(v) for k, v in row.items()}
        result[label]['retained_weight'] = summary(mix[i])
    return result


def run(data, dpo, scores, curve):
    src, train, test = roster(data, dpo)
    splits = {name: split_scores(scores, name, src, train, test) for name in ('qwen', 'sky')}
    held = json.loads((dpo/'held.json').read_text())
    if held.keys() != test.keys():
        raise ValueError('Validation ballot roster mismatch')
    keys = sorted(k for k in test if held[k][0] >= 2)
    prompts, index, counts = np.unique([test[k] for k in keys], return_inverse=True,
                                       return_counts=True)
    if (len(keys), len(prompts)) != (806, 189):
        raise ValueError('Unexpected audit population')
    item = np.stack([item_mass(src[k]['source'], held[k]) for k in keys])
    rng = np.random.default_rng(SEED)
    sample = rng.integers(len(prompts), size=(DRAWS, len(prompts)))

    def aggregate(mask):
        by_prompt = np.zeros((len(prompts), 3, 4))
        np.add.at(by_prompt, index[mask], item[mask])
        by_prompt /= counts[:, None, None]
        return np.concatenate([by_prompt.mean(0, keepdims=True), by_prompt[sample].mean(1)])

    all_mass = aggregate(np.ones(len(keys), dtype=bool))
    pooled = {p: evaluate(all_mass, p) for p in POLICIES}
    reference = json.loads(curve.read_text())['cohorts']['Reddit/official/validation']
    close(all_mass[0, :, 0], reference['histogram'])
    for policy, row in pooled.items():
        close(row['weight'], 1.)
        ref = reference['rules'][policy]
        for key in ('coverage', 'observed', 'predicted', 'tv'):
            close(row[key][0], ref[key])
            close(summary(row[key])['prompt_95'], ref['prompt_bootstrap'][key+'_95'])

    models = {}
    for name, (cutoff, low) in splits.items():
        mask = np.array([low[k] for k in keys])
        a, b = aggregate(mask), aggregate(~mask)
        close(a+b, all_mass)
        sizes = {label: dict(pairs=int(m.sum()), prompts=len(np.unique(index[m])))
                 for label, m in (('low', mask), ('high', ~mask))}
        rules = {p: compare(pooled[p], evaluate(a, p), evaluate(b, p)) for p in POLICIES}
        models[name] = dict(train_median_absolute_score=cutoff, groups=sizes, rules=rules)

    return dict(
        scope='Post hoc Reddit validation audit. Frozen scores define groups only. '
              'Unknown model pretraining overlap. No individual confidence claims.',
        groups='Low means absolute judge score difference <= unweighted training-pair median. '
               'High means strictly greater. Prompts can contribute to both groups.',
        sampling='Equal posts, equal eligible pairs within each post before grouping. '
                 'Weight is preselection mass. Retained weight conditions on selection. '
                 'Weighted group TV uses retained weights. Integrate all panels and coins.',
        uncertainty='Central percentile ranges of paired post resamples shared across models, '
                    'groups and policies. Judges, cutoffs, ballots and workers fixed. '
                    'The verified linear pooling identities imply nonnegative excess TV by convexity. No test.',
        units='Probabilities and TV in [0,1]. Vector order 0,1,2 objectors. '
              'Signed errors are predicted minus observed. Contrasts are low minus high.',
        train_pairs=len(train), test_pairs=len(keys), test_prompts=len(prompts),
        seed=SEED, replicates=DRAWS, policies={p: s.tolist() for p, s in POLICIES.items()},
        pooled={p: {k: summary(v) for k, v in row.items()} for p, row in pooled.items()},
        models=models)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/acl-selection-replay')
    parser.add_argument('--dpo', type=Path, default=ROOT/'data/dpo')
    parser.add_argument('--scores', type=Path, default=ROOT/'results')
    parser.add_argument('--curve', type=Path, default=ROOT/'results/curve_replay.json')
    parser.add_argument('--out', type=Path, default=ROOT/'results/reddit_score_groups.json')
    args = parser.parse_args()
    report = run(args.data, args.dpo, args.scores, args.curve)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
