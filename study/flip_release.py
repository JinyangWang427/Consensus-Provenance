"""Replay a single five-vote release, conditioning on its actual majorities."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import unicodedata

import numpy as np

from flip_audit import (ALPHA, ALPHA_HASH, ALPHA_URL, DESIGN, ROOT, alpha_votes,
                        query, read, weights, zero)

SEED, DRAWS, BUDGETS = 482139, 1000, (32, 64)
TRANSFER = 'Reddit/official/validation'
AD_URL = ('https://raw.githubusercontent.com/CyberAgentAILab/AdParaphrase-v2.0/'
          'ea7cc200b66ec385b39e28b991a24f13da21f4b1/data/adparaphrase_v2_pt.csv')
AD_HASH = '01bbc6691272dee887378f4f69fbc737b8f2ab639a6269e4e1bb324221e6b461'
MIDPOINTS = ('iid_mid', 'exchangeable_mid')


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def ads(path, minimum):
    if sha256(path.read_bytes()).hexdigest() != AD_HASH:
        raise ValueError('Unexpected AdParaphrase PT input')
    seen, keep, counts = set(), [], Counter()
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            counts['rows'] += 1
            a, b, skip = (int(row['count.preference_' + key]) for key in ('ad1', 'ad2', 'skip'))
            assert min(a, b, skip) >= 0 and a + b + skip == 10
            if a + b < minimum:
                counts['too_few_directional'] += 1
                continue
            pair = tuple(sorted(norm(row['generated_ad' + i]) for i in '12'))
            if pair[0] == pair[1]:
                counts['identical'] += 1
                continue
            if pair in seen:
                counts['duplicate'] += 1
                continue
            seen.add(pair)
            both = all(row['model_ad' + i] != 'human' for i in '12')
            keep.append((a, a+b, both, row['split'], norm(row['input_ad'])))
    counts['retained'] = len(keep)
    assert counts['rows'] == 8721 == sum(v for k, v in counts.items() if k != 'rows')
    return keep, dict(counts)


def live(y, z, budget, structural):
    """Enforce at most one ordered pair per item. Only queried ballots are charged."""
    cursor = iter(zip(y, z))
    costs = [0, 0]

    def take():
        first, second = next(cursor)
        costs[0] += 1

        def follow():
            costs[1] += 1
            return int(second)

        return int(first), follow

    value, spent = query(budget, take, structural=structural)
    assert sum(costs) == spent <= budget
    return value, spent, costs[0]


def backward(y, z, budget, structural):
    """Independent check of live branching by folding the weighted prefix backwards."""
    w = weights(budget, structural)
    left = budget
    terms = []
    for first, second in zip(y, z):
        if left == 1:
            assert structural
            terms.append((1., first/2))
            left -= 1
            break
        a = w[left]
        value = max(first, second)/3 if structural else first * second
        terms.append((a, value))
        left -= 1 + int(first != structural)
        if a == 1.:
            break
    score = 0.
    for a, value in reversed(terms):
        score = a * value + (1-a) * score
    return score, budget-left, len(terms)


def methods(y, z, b, check):
    k = b//2
    both, either = y * z, np.maximum(y, z) / 3
    out = {'paired': (both[:k].mean(), 2*k, k),
           'single': (y[:b].mean()/2, b, b),
           'two_collapsed': (either[:k].mean(), 2*k, k)}
    for name, structural, value in [('early', False, both), ('stop', True, either)]:
        out[name] = live(y, z, b, structural)
        if check:
            np.testing.assert_allclose(out[name], backward(y, z, b, structural),
                                       rtol=0, atol=2e-15)
        # Finish the last job started with >=2 votes left, then stop.
        used = np.cumsum(1 + (y != structural))
        n = int(np.searchsorted(used, b-1)) + 1
        assert b-1 <= used[n-1] <= b
        out[name + '_naive'] = value[:n].mean(), int(used[n-1]), n
    return out


def panel(first, total, rng, check):
    """Ground truth averages over all unordered pairs among the remaining ballots."""
    k = rng.hypergeometric(first, total-first, 5)
    j = np.minimum(k, 5-k)
    q = np.bincount(j, minlength=3) / len(j)
    m = total-5
    h = np.where(k <= 2, first-k, total-first-(5-k))
    assert np.all((0 <= h) & (h <= m))
    rates = h*(h-1)/(m*(m-1))
    close = np.flatnonzero(j == 2)
    if len(close) < max(BUDGETS):
        raise ValueError('Insufficient distinct 3-2 items for the one-ballot method')
    if check:
        alternative = [comb(a, 2)/comb(b, 2) for a, b in zip(h, m)]
        np.testing.assert_allclose(alternative, rates, atol=1e-15, rtol=0)
    beta = rates[close].mean()
    # Couple all policies and both budgets to the same randomly ordered tape.
    order = rng.permutation(close)[:max(BUDGETS)]
    y = (rng.integers(m[order]) < h[order]).astype(int)
    z = (rng.integers(m[order]-1) < h[order]-y).astype(int)
    return q, len(close), beta, rates.mean(), y, z


def summarize(values, targets, base, budget):
    beta, q2, full, _ = np.asarray(targets).T
    out = {}
    stop_error = np.asarray(values['stop'])[:, 0] - beta
    for name in sorted(set(values).union(MIDPOINTS)):
        if not values[name]:
            out[name] = {'draws': 0}
            continue
        pred, cost, jobs = np.asarray(values[name]).T
        ok = np.isfinite(pred)
        if not ok.any():
            out[name] = {'draws': 0}
            continue
        assert name in MIDPOINTS or ok.all()
        assert ((cost >= jobs) & (cost <= 2*jobs) & (cost <= budget)).all()
        err = (pred-beta)[ok]
        diff = stop_error[ok]**2 - err**2
        joint_err = (q2*(.1+1.2*pred)-full)[ok]
        out[name] = dict(
            draws=len(err), mean=pred[ok].mean(), bias=err.mean(), mae=np.abs(err).mean(),
            rmse=np.sqrt(np.mean(err**2)), all_flip_rmse=np.sqrt(np.mean((q2[ok]*err)**2)),
            full_joint_via_identity_rmse=np.sqrt(np.mean(joint_err**2)),
            cost=cost[ok].mean(), min_cost=int(cost[ok].min()), max_cost=int(cost[ok].max()),
            total_cost=base+cost[ok].mean(), queried_items=jobs[ok].mean(),
            stop_rmse_same_draws=np.sqrt(np.mean(stop_error[ok]**2)),
            stop_minus_method_mse=diff.mean(),
            paired_mcse=diff.std(ddof=1)/np.sqrt(len(err)) if len(err)>1 else None)
    return out


def replay(first, total, meta, alpha):
    rng = np.random.default_rng(SEED)
    results = {b: defaultdict(list) for b in BUDGETS}
    targets = []
    for i in range(DRAWS):
        q, count, beta, full, y, z = panel(first, total, rng, i < 8)
        targets.append((beta, q[2], full, count))
        free = zero(q, meta, alpha)
        for key in MIDPOINTS:
            free.setdefault(key, np.nan)
        for b in BUDGETS:
            for name, prediction in free.items():
                results[b][name].append((prediction, 0, 0))
            for name, record in methods(y, z, b, i < 8).items():
                results[b][name].append(record)
    g, q2, joint, count = np.asarray(targets).T
    base = 5*len(first)
    return dict(items=len(first), original_cost=base,
                vote_counts=dict(sorted(Counter(map(int, total)).items())),
                close_items_mean=count.mean(), close_items_min=int(count.min()),
                close_share=q2.mean(), flip=g.mean(), flip_sd=g.std(),
                all_flip=(g*q2).mean(), full_joint=joint.mean(),
                budget={str(b): summarize(results[b], targets, base, b) for b in BUDGETS})


def run(data, results):
    mix = read(results/'mixture_replay.json')['cohorts'][TRANSFER]['fitted']
    alpha = read(results/'curve_replay.json')['cohorts'][TRANSFER]['beta_alpha']
    assert set(mix) == {'EM3', 'EM5', 'EM9'}
    initial = alpha_votes(data/'chaosNLI_alphanli.jsonl')
    cohorts = {ALPHA: replay(initial, np.full_like(initial, 100), mix, alpha)}
    filters = {}
    for minimum in (10, 7):
        rows, counts = ads(data/'adparaphrase_v2_pt.csv', minimum)
        filters[str(minimum)] = counts
        key = 'AdParaphrase/PT/' + ('complete' if minimum == 10 else 'directional7')
        groups = {key: rows}
        if minimum == 10:
            groups[key+'/LLM-LLM'] = [r for r in rows if r[2]]
        for tag, batch in groups.items():
            first, total = np.asarray([(r[0], r[1]) for r in batch]).T
            cohorts[tag] = dict(splits=dict(Counter(r[3] for r in batch)),
                                distinct_inputs=len({r[4] for r in batch}),
                                **replay(first, total, mix, alpha))
    return dict(
        scope='Finite ballot pools with no worker IDs. Each draw fixes 5 votes per item. '
              'The target is mean h(h-1)/(m(m-1)) on realized 3-2 items, with h objections '
              'among m remaining votes. All sampling within a release is without replacement. '
              'Each method shares the ordered items and possible ballots, with a fresh random '
              'release for each repeat. No guarantees about shifts or independent workers.',
        filters='All ChaosNLI alpha rows. Pool all PT splits. First require at least 10 or 7 '
                'non-skip votes. Apply NFKC and collapse whitespace on both outputs, remove '
                'equal outputs, keep first row per unordered output pair. LLM-LLM restricts '
                'complete retained rows to both model fields unequal to human. Groups overlap.',
        units='Rates and errors are fractions. Costs are mean extra ballots, total_cost adds '
              '5 per initial item. For directional7 only decisive responses count, excluding '
              'ties. This cannot estimate actual bills with abstentions. Complete means no '
              'ties among all ten responses, a retrospective restriction.',
        evaluation='stop_minus_method_mse is paired on common feasible draws. Negative favors '
                   'stop. paired_mcse measures Monte Carlo noise only. All-flip multiplies each '
                   'estimate by realized close share. Full-joint applies the exchangeable '
                   'population identity to estimate both objecting across all margins.',
        checks='First eight releases per group cross-checked using combination counts for '
               'the target and backward recursion for the live policies and their costs.',
        seed_per_group=SEED, draws=DRAWS, budgets=BUDGETS, design=DESIGN,
        transfer='EM3/5/9 and Beta from official Reddit train, frozen parameters for '+TRANSFER,
        alpha_source=ALPHA_URL, alpha_sha256=ALPHA_HASH, alpha_license='CC BY-NC 4.0',
        ad_source=AD_URL, ad_sha256=AD_HASH, ad_license='CC BY-NC-SA 4.0',
        ad_selections=filters, cohorts=cohorts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, default=ROOT/'results/flip_release.json')
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.data, args.results), indent=2, allow_nan=False)+'\n')
