"""Two exact-score stopping references with an optimistic class-grade oracle.

Run python3 -B maj/lock.py --data data/maj --out results/maj/lock.json

Each valid observed class is assigned its mean grade over the full K slots.
This information may be unavailable before completion. A new class could have
any grade and any remaining slots may be invalid. Stop only if every possible
winner has the same fixed grade. The stricter control requires a unique class.
Both controls fall back to full evaluation at K, including ties and all-invalid
panels. We estimate their *costs* over uniform independent random permutations.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
import json
from math import sqrt
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('qwen', 'llama', 'hard', 'gsm', 'asc-codex', 'asc-vicuna')
NAMES = ('strict_lock', 'score_lock')
SEED, REPEATS = 217591, 64


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def grade_codes(groups, grades):
    """Encode reduced fractions exactly. Invalid slots have a dedicated key."""
    n, k = groups.shape
    require(np.all((-1 <= groups) & (groups < k)), 'unexpected group index')
    require(np.all((grades == 0) | (grades == 1)), 'nonbinary grades')
    # Codes start at 1. No class identity or grade is shared across questions.
    ix = (k+1)*np.arange(n)[:, None] + groups+1
    count = np.bincount(ix.ravel(), minlength=n*(k+1)).reshape(n, k+1)
    good = np.bincount(ix[grades.astype(bool)], minlength=n*(k+1)).reshape(n, k+1)
    divisor = np.maximum(1, np.gcd(count, good))
    codes = ((k+1)*(good//divisor) + count//divisor).astype(np.int16)
    codes[:, 0] = 0
    conflict = ((good[:, 1:] > 0) & (good[:, 1:] < count[:, 1:])).any(axis=1)
    return codes, conflict


def measure(groups, costs, codes, order):
    """Vectorized online update. In each row, only revealed positions enter the lock.

    For each of class identity and class-grade code, keep the largest count
    among classes differing from the current leader on that attribute. If a
    new leader changes the attribute then the old leader is the new strongest
    rival. Otherwise only a different-attribute arrival can raise that rival.
    """
    n, k = groups.shape
    ids = np.arange(n)
    counts = np.zeros((n, k+1), dtype=np.int16)
    lead = np.zeros(n, dtype=np.int16)
    leader = np.zeros((2, n), dtype=np.int16)
    rival = np.zeros_like(leader)
    calls = np.zeros_like(leader)
    fees = np.zeros_like(leader, dtype=np.int64)
    for t in range(1, k+1):
        active = calls == t-1
        j = order[:, t-1]
        # Arrays for already locked rows are ignored. No further charge.
        calls += active
        fees += active*costs[ids, j]
        if t == k:
            break
        x = groups[ids, j]+1
        counts[ids, x] += x > 0
        support = counts[ids, x]
        attributes = np.stack((x, codes[ids, x]))
        differs = attributes != leader
        changes = differs & (support > lead)
        rival = np.where(changes, lead, np.where(differs, np.maximum(rival, support), rival))
        leader = np.where(changes, attributes, leader)
        lead = np.maximum(lead, support)
        locked = active & ((lead-rival) > k-t)
        # A negative count marks the first irreversible crossing. It also
        # freezes the charges. Any ties at the horizon use the full panel.
        calls[locked] *= -1
    return np.abs(calls), fees


def direct(rows):
    """Slow prefix oracle. Compare all individually reachable winning classes."""
    total = Counter(x for x, _, _ in rows if x >= 0)
    good = defaultdict(int)
    for x, g, _ in rows:
        if x >= 0:
            good[x] += g
    grade = {x: F(good[x], count) for x, count in total.items()}
    final = max(total.values(), default=0)
    winners = {x for x in total if total[x] == final}
    target = sum(grade[x] for x in winners)/len(winners) if winners else F(0)
    result = [None, None]
    fee = 0
    count = Counter()
    for t, (x, _, c) in enumerate(rows, 1):
        fee += c
        if x >= 0:
            count[x] += 1
        remain = len(rows)-t
        highest = max(count.values(), default=0)
        if remain == 0:
            result = [v if v else (t, fee) for v in result]
            break
        if highest <= remain:
            continue  # an unseen class could still tie or win
        possible = {a for a in count if count[a]+remain >= highest}
        answers = {grade[a] for a in possible}
        if len(possible) == 1 and result[0] is None:
            result[0] = (t, fee)
        if len(answers) == 1 and result[1] is None:
            require(answers == {target}, 'oracle changed target')
            result[1] = (t, fee)
    return result


def check():
    """Exhaustive position permutations, including invalid and conflicting votes."""
    a, b, c = (0, 1, 0), (0, 0, 5), (1, 0, 7)
    d, e, f = (1, 1, 11), (2, 1, 13), (-1, 0, 3)
    tests = 0
    for rows in ((f,), (f, f, f), (a, a, a), (a, b, c, d, f),
                 (c, c, b, b, f, f), (d, d, e, e, a, a, f),
                 (a, a, c, c, e, f), (a, a, b, c, c, d, f),
                 (a, a, b, d, d, c, f), (a, a, b, b, c, d, f)):
        k = len(rows)
        order = np.array(list(permutations(range(k))))
        groups, grades, costs = np.array(rows).T
        codes, _ = grade_codes(groups[None, :], grades[None, :])
        calls, fees = measure(np.broadcast_to(groups, order.shape), np.broadcast_to(costs, order.shape),
                              np.broadcast_to(codes, (len(order), k+1)), order)
        expected = np.array([direct([rows[i] for i in indices]) for indices in order])
        np.testing.assert_array_equal(calls.T, expected[:, :, 0])
        np.testing.assert_array_equal(fees.T, expected[:, :, 1])
        tests += len(order)
    return tests


def stats(values):
    return dict(mean=float(values.mean()), mcse=float(values.std(ddof=1)/sqrt(len(values))))


def experiment(data, key):
    path = data/(key+'.npz')
    k = 40 if key.startswith('asc-') else 32
    with np.load(path, allow_pickle=False) as archive:
        g, y, c = (archive[tag][:, :k] for tag in ('group', 'grade', 'tokens'))
    n = len(g)
    require(c.shape == y.shape == g.shape == (n, k), 'unexpected input shape')
    require(np.all(c >= 0) and c.sum() > 0, 'unexpected costs')
    if key.startswith('asc-'):
        require(np.all(c == 1), 'ASC is billed in calls')
    codes, conflict = grade_codes(g, y)
    rng = np.random.default_rng(SEED)
    totals = np.zeros((2, 2, REPEATS), dtype=np.int64)
    for start in range(0, n, 256):
        ix = np.repeat(np.arange(start, min(start+256, n)), REPEATS)
        base = np.broadcast_to(np.arange(k, dtype=np.int16), (len(ix), k))
        order = rng.permuted(base, axis=1)
        calls, fees = measure(g[ix], c[ix], codes[ix], order)
        require(np.all(calls[1] <= calls[0]) and np.all(fees[1] <= fees[0]),
                'score lock must be at least as early as strict lock')
        for i, array in enumerate((calls, fees)):
            totals[i] += array.reshape(2, -1, REPEATS).sum(axis=1)
    info = dict(n=n, K=k, source_sha256=sha256(path.read_bytes()).hexdigest(),
                rows_with_conflicting_grades=int(conflict.sum()),
                unit='calls' if key.startswith('asc-') else 'completion tokens',
                full_cost=int(c.sum()))
    for j, method in enumerate(NAMES):
        info[method] = dict(calls_per_prompt=stats(totals[0, j]/n),
                            cost_pct=stats(100*totals[1, j]/c.sum()))
    info['strict_minus_score_cost_pp'] = stats(100*(totals[1, 0]-totals[1, 1])/c.sum())
    return info


def run(data):
    result = dict(seed_per_source=SEED, orders_per_prompt=REPEATS,
                  exhaustive_orders=check(),
                  scope='First K archived slots each. Invalid attempts are billed. Expected costs '
                        'over uniform random permutations, no prompt encoding or wall-clock timing. '
                        'GSM uses retokenized outputs. Both ASC archives count calls only.',
                  oracle='The full grade mean becomes known when a valid class first appears. '
                         'This favorable assumption can reveal information unavailable in deployment. '
                         'Unseen classes may have arbitrary grades. At K, average tied class means.',
                  strict_lock='Stop when first minus second class count exceeds remaining slots.',
                  score_lock='Stop when first count exceeds remaining slots plus the largest count '
                             'of any seen class with a different grade mean, using zero if absent.',
                  uncertainty='Sample standard deviation of 64 complete benchmark repetitions divided '
                              'by sqrt(64). Paired orders for both rules. Monte Carlo error only.',
                  sources={})
    for key in SOURCES:
        item = experiment(data, key)
        result['sources'][key] = item
        print(key, *(f"{method} {item[method]['cost_pct']['mean']:.3f}%"
                     for method in NAMES), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data'/'maj')
    parser.add_argument('--out', type=Path, default=ROOT/'results'/'maj'/'lock.json')
    args = parser.parse_args()
    report = run(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
