"""Evaluate frozen DPO pair scores on a common set of reserved human votes.

python downstream/evaluate.py --pred-dir data/dpo/run --held data/dpo/held.json \
    --out results/dpo_eval.json
python downstream/evaluate.py --self-test

Every *.pred.jsonl record needs item, group, arm, seed, policy, reference.
Both scores are response-token log likelihood sums for B minus those for A.
held.json maps each item to [number of reserved votes, votes for B].
Optional --splits maps item to split name, and --arms full random symmetric
selects a named subset. The primary pooled result always weights prompts equally.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


CONTRASTS = (
    ('symmetric', 'random'), ('symmetric', 'full'), ('qwen', 'symmetric'),
    ('qwen', 'random'), ('soft', 'full'), ('qwen', 'wide'), ('sky', 'symmetric'),
    ('qwen','match_qwen'), ('sky','match_sky'), ('wide','symmetric'), ('soft','symmetric'),
    ('wide','full'), ('soft','random'),
)


def collect(records, held):
    """Align by ID, requiring identical items and paired seeds across arms."""
    scores, groups, targets = defaultdict(dict), {}, {}
    for r in records:
        item, group, arm = (r[k] for k in ('item', 'group', 'arm'))
        if not all(isinstance(v, str) and v for v in (item, group, arm)) or arm == 'base':
            raise ValueError('Expected nonempty string IDs and an arm other than base')
        if type(r['seed']) not in (str, int):
            raise ValueError('Expected an integer or string seed')
        seed = str(r['seed'])
        if item in scores[arm, seed]:
            raise ValueError(f'Duplicate prediction for {(arm, seed, item)}')
        if groups.setdefault(item, group) != group:
            raise ValueError(f'Inconsistent prompt for {item}')
        n, y = held[item]
        if type(n) is not int or type(y) is not int or not (n > 0 and 0 <= y <= n):
            raise ValueError(f'Invalid reserved counts for {item}')
        targets[item] = (n, y)
        pair = (r['policy'], r['reference'])
        if not all(type(v) in (int, float) and math.isfinite(v) for v in pair):
            raise ValueError(f'Invalid prediction for {(arm, seed, item)}')
        scores[arm, seed][item] = pair
    if not scores:
        raise ValueError('No prediction records')

    items = sorted(groups)
    arms = sorted({arm for arm, _ in scores})
    seeds = sorted({seed for _, seed in scores})
    policy, reference = {}, None
    for arm in arms:
        for seed in seeds:
            if scores[arm, seed].keys() != groups.keys():
                raise ValueError(f'Incomplete test set for {(arm, seed)}')
        matrix = np.array([[scores[arm, seed][i] for seed in seeds] for i in items], float)
        policy[arm] = matrix[:, :, 0]
        if reference is None:
            reference = matrix[:, :, 1]
        elif not np.array_equal(reference, matrix[:, :, 1]):
            raise ValueError(f'Reference differs across arms within the same seed for {arm}')
    n, y = np.array([targets[i] for i in items]).T
    return seeds, [groups[i] for i in items], n, y, policy, reference


def resample(groups, metrics, mask, replicates, seed):
    """Collapse to prompts first. A single bootstrap draw pairs all arms and seeds."""
    _, ids, size = np.unique(np.asarray(groups)[mask], return_inverse=True, return_counts=True)
    g = len(size)
    if not g:
        return {key: [None]*(values.shape[1]+1) for key, values in metrics.items()}
    # Columns are outcome and seed. The last seed column averages each item's
    # outcome over training runs, before computing the across-prompt interval.
    x = np.stack([v[mask] for v in metrics.values()], axis=1)
    means = np.zeros((g, *x.shape[1:]))
    np.add.at(means, ids, x)
    means /= size[:, None, None]
    means = np.concatenate([means, means.mean(axis=2, keepdims=True)], axis=2)
    point = means.mean(axis=0)
    if g > 1:
        weight = np.random.default_rng(seed).multinomial(g, np.full(g, 1/g), size=replicates)
        draws = weight @ means.reshape(g, -1) / g
        ci = np.quantile(draws, [.025, .975], axis=0).reshape(2, *point.shape)
    return {
        key: [{'estimate': float(value), 'prompt_95': ci[:, i, j].tolist() if g > 1 else None}
              for j, value in enumerate(point[i])]
        for i, key in enumerate(metrics)
    }


def evaluate(records, held, replicates=3000, seed=914037):
    seeds, groups, n, y, policy, ref = collect(records, held)
    strict = 2*y != n
    p = (y/n)[:, None]
    majority = (2*y > n)[:, None]
    targets = ('policy', 'implicit')
    paired = [(a, b) for a, b in CONTRASTS if a in policy and b in policy]
    reports = [{score: {'arms': {}, 'contrasts': {}} for score in targets}
               for _ in range(len(seeds)+1)]
    metrics, accuracy = {}, {}
    for score in targets:
        if score == 'policy':
            margins = {**policy, 'base': ref}
            comparisons = paired + [(a, 'base') for a in policy]
        else:
            margins = {arm: v-ref for arm, v in policy.items()}
            comparisons = paired
        choices = {a: (1+np.sign(v))/2 for a, v in margins.items()}
        for a, choice in choices.items():
            key = (score, 'arms', a)
            metrics[key + ('support',)] = (1-choice)*(1-p) + choice*p
            metrics[key + ('tie_rate',)] = (choice == .5).astype(float)
            accuracy[key + ('accuracy',)] = np.where(majority, choice, 1-choice)
        for a, b in comparisons:
            key = (score, 'contrasts', f'{a}_minus_{b}')
            metrics[key + ('disagreement',)] = np.abs(choices[a]-choices[b])
            for values, name in ((metrics, 'support'), (accuracy, 'accuracy')):
                values[key + (name,)] = values[score, 'arms', a, name] - values[score, 'arms', b, name]

    for data, mask in ((metrics, np.ones_like(strict)), (accuracy, strict)):
        stats = resample(groups, data, mask, replicates, seed)
        for (score, section, label, metric), values in stats.items():
            for report, value in zip(reports, values):
                report[score][section].setdefault(label, {})[metric] = value
    return {
        'scope': 'Pairwise scoring of supplied responses. Policy uses log p(B) minus log p(A). '
                 'Implicit uses policy minus reference, omitting the positive DPO scale. '
                 'Neither metric measures generated response quality.',
        'scoring': 'Rates on 0–1 scale, differences on −1 to 1. Positive margins select B. '
                   'Model ties receive half credit. Support averages over reserved votes per pair. '
                   'Accuracy uses the strict reserved majority and excludes tied human panels. '
                   'Disagreement is the absolute difference in B decision probabilities. '
                   'Prompts have equal weight, then eligible pairs within prompt.',
        'uncertainty': 'Paired percentile intervals resampling test prompts. Mean averages scores over '
                       'seeds within each item. Intervals condition on fitted runs, test votes and worker '
                       'pools, with no multiplicity adjustment. A single prompt has no interval.',
        'bootstrap': {'replicates': replicates, 'seed': seed},
        'test': {'pairs': len(groups), 'prompts': len(set(groups)),
                 'strict_pairs': int(strict.sum()), 'strict_prompts': len(set(np.array(groups)[strict])),
                 'reserved_votes': int(n.sum()), 'unused_held_items': len(held)-len(groups),
                 'seeds': seeds, 'reference_equal_across_seeds': bool((ref == ref[:, :1]).all())},
        'mean': reports[-1], 'by_seed': dict(zip(seeds, reports[:-1])),
    }


def score_runs(records, held, arms=None, splits=None):
    chosen = {a for part in (arms or []) for a in part.split(',')}
    rows = [r for r in records if not chosen or r['arm'] in chosen]
    missing = chosen - {r['arm'] for r in rows}
    if missing:
        raise ValueError(f'No predictions for requested arms {sorted(missing)}')
    report = evaluate(rows, held)
    if splits is not None:
        partitions = defaultdict(list)
        prompts = {}
        for r in rows:
            name = splits[r['item']]
            if not isinstance(name, str) or not name:
                raise ValueError('Each test split must have a nonempty string name')
            if prompts.setdefault(r['group'], name) != name:
                raise ValueError('A prompt appears in multiple test splits')
            partitions[name].append(r)
        report['by_split'] = {}
        for name, part in sorted(partitions.items()):
            target = {r['item']: held[r['item']] for r in part}
            result = evaluate(part, target)
            report['by_split'][name] = {k: result[k] for k in ('test', 'mean', 'by_seed')}
    return report


def self_test():
    held = dict(a=[4, 3], b=[2, 1], c=[1, 0], d=[2, 1])
    arms = {'symmetric': [2, -1, -1, 0], 'random': [0, 2, 1, 0]}
    rows = [dict(item=i, group=g, arm=a, seed=s, policy=v, reference=1)
            for s in (1, 2) for a, scores in arms.items() for i, g, v in zip(held, 'ppqr', scores)]
    result = evaluate(reversed(rows), held, 200)
    policy = result['mean']['policy']
    difference = policy['contrasts']['symmetric_minus_random']
    np.testing.assert_allclose(
        [policy['arms']['symmetric']['support']['estimate'], policy['arms']['base']['support']['estimate'],
         difference['support']['estimate'], difference['accuracy']['estimate'],
         difference['disagreement']['estimate'], result['mean']['implicit']['arms']['random']['support']['estimate']],
        [17/24, 3/8, 3/8, 3/4, 7/12, 11/24])
    if result['by_seed']['1'] != result['mean']:
        raise AssertionError('Duplicating identical runs must not change intervals')
    subset = score_runs(rows, held, ['random'], dict(a='x', b='x', c='y', d='z'))
    if (subset['by_split']['z']['mean']['policy']['arms']['random']['accuracy'] is not None or
            set(subset['mean']['implicit']['arms']) != {'random'}):
        raise AssertionError('Split filtering or all-tied labels mishandled')
    for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], reference=-1), *rows[1:]]):
        try:
            evaluate(invalid, held, 20)
        except ValueError:
            continue
        raise AssertionError('Invalid prediction set was accepted')
    print('Paired scoring, ties, prompt weighting, seed pooling and alignment checks passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pred-dir', 'held', 'out'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--arms', nargs='+', help='Subset of arm names, separated by spaces or commas')
    parser.add_argument('--splits', type=Path, help='Optional JSON mapping item to official test split')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not all((args.pred_dir, args.held, args.out)):
        parser.error('--pred-dir, --held and --out are required')
    paths = sorted(args.pred_dir.glob('*.pred.jsonl'))
    hashes = {}

    def records():
        for path in paths:
            raw = path.read_bytes()
            hashes[path.name] = hashlib.sha256(raw).hexdigest()
            for line in raw.splitlines():
                yield json.loads(line)

    held = args.held.read_bytes()
    splits = args.splits.read_bytes() if args.splits else None
    report = score_runs(records(), json.loads(held), args.arms,
                        json.loads(splits) if splits is not None else None)
    report['inputs'] = {'predictions_sha256': hashes, 'held_sha256': hashlib.sha256(held).hexdigest()}
    if splits is not None:
        report['inputs']['splits_sha256'] = hashlib.sha256(splits).hexdigest()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
