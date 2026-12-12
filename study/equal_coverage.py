"""Retrospective comparison of five-vote releases at equal expected coverage.

python -B study/equal_coverage.py --data data/reproduction-after-quota \
    --packets data/community-transfer/packets --out results/equal_coverage.json

Rebuilds the panel law and the reserved support in each bin from counts.
Only the retrospective oracle uses reserved support to choose a release.
"""
import argparse
from collections import defaultdict
from itertools import permutations
import json
from math import comb
from pathlib import Path

import numpy as np


KEEP = np.array([1., 1., .4])
DECODER = np.array([1., .8, 0.])
REPLICATES = 3000
SEED = 493702


def read(path):
    return json.loads(path.read_text())


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)


def panel(source, reserved):
    """Enumerate source subsets by minority count, averaging target ballots."""
    n, yes = source
    total, votes = reserved
    if n < 5 or not 0 <= yes <= n or total < 1 or not 0 <= votes <= total:
        raise ValueError('Invalid source or reserved counts')
    q, hits = np.zeros(3), np.zeros(3)
    for k in range(6):
        mass = comb(yes, k) * comb(n - yes, 5 - k) / comb(n, 5)
        j = min(k, 5 - k)
        q[j] += mass
        hits[j] += mass * ((votes if k > 2 else total - votes) / total)
    return np.r_[q, hits]


def oracle(q, hits, coverage):
    """Fill bins in order of observed support. Check all six priority orders."""
    rates = np.divide(hits, q, out=np.zeros_like(q), where=q > 0)

    def fill(order):
        remaining = coverage
        mass = np.zeros_like(q)
        for j in order:
            mass[j] = min(remaining, q[j])
            remaining -= mass[j]
        return mass

    mass = fill(np.argsort(-rates, kind='stable'))
    check(mass.sum(), coverage)
    support = mass @ rates / coverage
    check(support, max(fill(order) @ rates for order in permutations(range(3))) / coverage)
    return support, mass


def prompt_interval(x):
    """Resample prompts jointly for both policies, keeping worker pools fixed."""
    if len(x) < 2:
        return None
    rng = np.random.default_rng(SEED)
    batches = []
    for _ in range(REPLICATES // 100):
        sampled = x[rng.integers(len(x), size=(100, len(x)))].mean(axis=1)
        q, hits = np.split(sampled, 2, axis=1)
        batches.append((hits @ KEEP) / (q @ KEEP) - hits.sum(axis=1))
    return np.quantile(np.concatenate(batches), [.025, .975]).tolist()


def compare(rows):
    groups = defaultdict(list)
    for prompt, source, target in rows:
        groups[prompt].append(panel(source, target))
    x = np.stack([np.mean(groups[g], axis=0) for g in sorted(groups)])
    q, hits = np.split(x.mean(axis=0), 2)
    check(q.sum(), 1.)
    rates = [float(h / p) if p else None for p, h in zip(q, hits)]
    coverage = q @ KEEP
    kept, uniform = hits @ KEEP / coverage, hits.sum()
    best, mass = oracle(q, hits, coverage)
    check(kept - uniform, (1 - coverage) * (kept - rates[2]) if q[2] else 0.)
    # The threshold accepts both wider bins. Their internal ordering is immaterial.
    if q[2] and any(p > 0 and r < rates[2] for p, r in zip(q[:2], rates[:2])):
        if best <= kept:
            raise ArithmeticError('Oracle missed a strict improvement')
    else:
        check(best, kept)
    # A stricter diagnostic tests the ordering of unanimity and a 4-1 split.
    unanimous = None
    if q[0]:
        best_at_q0, _ = oracle(q, hits, q[0])
        unanimous = {'coverage': q[0], 'support': rates[0], 'oracle_support': best_at_q0,
                     'oracle_minus_unanimous': max(0., best_at_q0 - rates[0])}
    return {
        'prompts': len(x), 'items': len(rows), 'margin_mass': q.tolist(),
        'reserved_support_given_margin': rates, 'coverage': coverage,
        'hidden_forecast': (q * KEEP) @ DECODER / coverage,
        'uniform_support': uniform, 'retained_support': kept,
        'gain_vs_uniform': kept - uniform, 'gain_prompt_95pct': prompt_interval(x),
        'oracle_retained_mass': mass.tolist(), 'oracle_support': best,
        'oracle_minus_retained': max(0., best - kept), 'unanimity_diagnostic': unanimous,
    }


def archived(data, refs):
    rows = defaultdict(list)
    targets = read(data / 'audit-counts.json')
    for line in (data / 'independent-source.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['mode'] == 'all':
            raise ValueError('Pooled votes cannot serve as reserved targets')
        if r['source'][0] >= 5:
            fold = int(r['group'][:16], 16) % 2
            key = f"{r['dataset']}/{r['mode']}/fold{fold}"
            rows[key].append((r['group'], r['source'], targets[r['item']]))
    audits = read(refs / 'retention_audit.json')
    baselines = read(refs / 'retained_baselines.json')['cohorts']
    if audits.keys() != baselines.keys():
        raise ValueError('Archived cohorts do not match')
    result = {}
    for key, ref in audits.items():
        row = compare(rows[key])
        point, base = ref['point'], baselines[key]
        check([row['prompts'], row['items'], row['coverage'], row['hidden_forecast'],
               row['retained_support'], row['uniform_support'], row['gain_vs_uniform']],
              [ref['prompts'], ref['pairs'], point['coverage'], point['forecast'],
               point['observed'], point['uniform_thinning_observed'], point['gain_vs_uniform_thinning']])
        check([row['coverage'], row['retained_support']], [base['coverage'], base['reserved_support']])
        check(np.array(row['margin_mass']) * KEEP / row['coverage'], base['retained_margin_proportions'])
        if ref['prompt_95pct'] is not None:
            check(row['gain_prompt_95pct'], ref['prompt_95pct']['gain_vs_uniform_thinning'])
        result[key] = row
    return result


def community(packets, refs):
    source, roster, targets = [read(packets / f'{k}.json') for k in ('source', 'roster', 'reserved')]
    audits = read(refs / 'community_audit.json')['cohorts']
    seals = read(refs / 'community_forecasts.json')['cohorts']
    if audits.keys() != seals.keys() or source.keys() != roster.keys():
        raise ValueError('Community Alignment cohorts or menus do not match')
    rows = defaultdict(list)
    for key, r in source.items():
        workers = roster[key]['workers']
        if r['fit'] or r['n'] < 5 or not workers:
            continue
        votes = targets[key]
        if sorted(votes) != workers or not set(votes.values()) <= {0, 1}:
            raise ValueError('Invalid focal votes or roster')
        rows[r['lang']].append((r['group'], (r['n'], r['yes']), (len(votes), sum(votes.values()))))
    result = {}
    for lang, seal in seals.items():
        row = compare(rows[lang])
        check([row['prompts'], row['items'], row['coverage'], row['hidden_forecast'], row['retained_support']],
              [seal['test_prompts'], seal['test_menus'], seal['coverage'], seal['forecast']['hidden'],
               audits[lang]['rates']['observed']])
        result['Community/' + lang] = row
    return result


def finite_example():
    # The six votes contain either five or four yes votes, with equal probability.
    cases = []
    for yes in (5, 4):
        for held, count in [(1, yes), (0, 6 - yes)]:
            cases.append(count / 12 * panel((5, yes - held), (1, held)))
    q, hits = np.split(np.sum(cases, axis=0), 2)
    d = q @ KEEP
    value, _ = oracle(q, hits, d)
    check(q, np.array([1, 7, 4]) / 12)
    check(hits / q, [0, 5 / 7, 1])
    check([d, hits.sum(), hits @ KEEP / d, (q * KEEP) @ DECODER / d, value],
          [.8, .75, 11 / 16, 11 / 16, 5 / 6])


def run(data, packets, refs):
    finite_example()
    cohorts = {**archived(data, refs), **community(packets, refs)}
    return {
        'scope': 'Retrospective. Expected release over uniform source panels and independent release coins. '
                 'Each prompt gets equal weight, then each eligible item, then each reserved vote. '
                 'Community covers only people choosing a focal response on a four-answer menu.',
        'units': 'Probabilities and differences on the 0-1 scale. Empty bins have null support.',
        'margin_order': ['5-0', '4-1', '3-2'], 'retention_probabilities': KEEP.tolist(),
        'oracle': 'Uses the same reserved outcomes for ranking and scoring. Observed maximum over '
                  'all margin-only rules at the indicated expected coverage, preserving the winner.',
        'interval': 'Paired prompt percentile interval for retained minus uniform, conditional on the '
                    'archived worker pools. No interval for a single prompt.',
        'prompt_replicates': REPLICATES, 'seed': SEED, 'cohorts': cohorts,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--packets', type=Path, required=True)
    parser.add_argument('--refs', type=Path, default=Path('results'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.data, args.packets, args.refs), indent=2, allow_nan=False) + '\n')
