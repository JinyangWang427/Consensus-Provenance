"""Cross-library comparisons and an independent exact first-hit calculation.

The alternative count below uses subsets of opponents and the arrival rank
of the eventual winner. It does not call the production histogram recurrence,
stop predicate, inverse completion formula, or simulated policy. See
compare_audit.md for the counting argument. Run as a fresh Python process.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial, perm, sqrt
from pathlib import Path
import json

import numpy as np

from . import check_upstream as src, screen, score
from .open_baseline import Engine

ROOT = Path(__file__).resolve().parents[1]
K = 32
L = 16
SEED = 4483721


@lru_cache(None)
def rivals(h):
    """Counts of subsets by (size, doubletons) with no rival count > 2."""
    if not h:
        return {(0, 0): 1}
    x = h[-1]
    states = defaultdict(int)
    for (d, j), ways in rivals(h[:-1]).items():
        states[d, j] += ways
        states[d+1, j] += x*ways
        if x >= 2 and d+2 <= L-5:
            states[d+2, j+1] += comb(x, 2)*ways
    return states


@lru_cache(None)
def patterns(f, d, j):
    """Order the d distinct rival slots and positions of f-1 earlier winner votes."""
    if f == 2:
        return (d+1)*factorial(d) if not j else 0
    if f == 3:
        return int(d == 0)
    if f == 4:
        return (comb(d+3, 3)-1)*factorial(d) if not j else 0
    if f != 5 or not j:
        return 0
    count = 0
    for u in range(2, d+1):
        # The first u opponents must contain a repeated class before vote 4.
        unique = sum(comb(j, i)*2**i*comb(d-2*j, u-i) for i in range(min(u, j)+1))
        count += (comb(d, u)-unique)*factorial(u)*factorial(d-u)*(comb(u+3, 3)-1)
    return count


@lru_cache(None)
def marked(h, x, repeat):
    """Ordered valid first-hit prefixes for one designated class of size x."""
    others = list(h)
    others.remove(x)
    out = defaultdict(int)
    for (d, j), ways in rivals(tuple(others)).items():
        for f in ((2,) if repeat else (3, 4, 5)):
            if x >= f and f+d <= (K-1 if repeat else L):
                cnt = patterns(f, d, j)
                if cnt:
                    out[f+d] += ways*cnt*perm(x, f)
    return out


@lru_cache(None)
def gaps(n, missing, v, horizon):
    # The v-th valid slot is the triggering one. Count arbitrary suffixes
    # and, separately, placements of an extra distinguished slot after it.
    hit = skip = 0
    for t in range(v, min(horizon, v+missing)+1):
        paths = comb(t-1, v-1)*perm(missing, t-v)*factorial(n-t)
        hit += paths
        skip += (n+1-t)*paths
    return hit, skip


@lru_cache(None)
def census(h, missing, repeat):
    n = sum(h)+missing
    horizon = K-1 if repeat else L
    if n < horizon:
        raise ValueError('prefix does not fit')
    wins = defaultdict(int)
    hit = skip = 0
    for x, multiplicity in Counter(h).items():
        if x < (2 if repeat else 3):
            continue
        for v, patterns_v in marked(h, x, repeat).items():
            paths, insertions = gaps(n, missing, v, horizon)
            wins[x] += paths*patterns_v
            hit += multiplicity*paths*patterns_v
            skip += multiplicity*insertions*patterns_v
    return wins, hit, skip


def counts(c, drop=None):
    return tuple(sorted((n-(v == drop) for v, n in c.items()
                         if v >= 0 and n > (v == drop)), reverse=True)), c[-1]-(drop == -1)


def all_wrong(c, population, drop=None):
    """Probability of screening after removing 'drop' from the negative pool."""
    h, z = counts(c, drop)
    n = sum(h)+z
    if n < L:
        return F(0)
    survive = factorial(n)-census(h, z, False)[1]
    return F(perm(n, L)*survive, perm(population, L)*factorial(n))


def alternate(g, y, cost, repeat):
    c = Counter(g)
    neg = Counter(v for v, a in zip(g, y) if a == 0)
    h, z = counts(c)
    wins, hits, _ = census(h, z, repeat)
    full = F(0)
    positive = F(0)
    if h:
        for v, n in c.items():
            if v < 0:
                continue
            rate = F(n-neg[v], n)
            if n == h[0]:
                full += rate/h.count(n)
            positive += F(wins.get(n, 0), factorial(K))*rate
    early = F(hits, factorial(K)) + (0 if repeat else all_wrong(neg, K))
    # A completed panel must supply the as-yet-unaccounted expected score.
    residual = full-positive
    if not repeat and early == 1 and residual:
        raise ArithmeticError('nonzero residual on unreachable completion')
    completion = residual/(1-early) if early < 1 else None
    fees = Counter()
    for v, a, t in zip(g, y, cost):
        fees[v, a] += t
    paid = calls = F(0)
    for (v, a), bill in fees.items():
        _, _, skip = census(*counts(c, v), repeat)
        keep = 1-F(skip, factorial(K))
        if not repeat:
            keep -= F(K-L, K)*all_wrong(neg, K-1, None if a else v)
        assert 0 <= keep <= 1
        calls += keep*(c[v]-neg[v] if a else neg[v])
        paid += keep*bill
    return full, early, positive, calls, paid, completion


def thresholds(engine):
    """Triangulate direct integration, F2R's binomial tail and the integer rule."""
    comparisons = 0
    max_delta = 0.
    for a in range(1, 41):
        for b in range(min(a, 40-a)+1):
            keys = ['A']*a + ['B']*b
            prob = engine.f2r.Votes(keys).ac_stat()
            for name, oracle in engine.adaptive.items():
                native = oracle.should_stop(keys, return_dict=True)
                max_delta = max(max_delta, abs(prob-native['prob']))
                assert (native['stop'] == (prob > int(name[3:])/100) == score.trigger(name, a, b))
                comparisons += 1
    return dict(comparisons=comparisons, max_abs_probability_difference=max_delta)


def upstream(engine, rows, name):
    """Check one unmodified authors' call against the streaming adapter."""
    keys = [None if v < 0 else str(v) for v, _, _ in rows]
    author = engine.f2r
    selected, n = (author.f2r(keys) if name == 'f2r'
                   else author.adaptive_consistency(keys, int(name[3:])/100))
    it = iter(rows)
    actual = engine.run(name, it.__next__)
    assert actual.calls == n == K-len(list(it))
    assert actual.tokens == sum(t for _, _, t in rows[:n])
    converted = None if actual.answer_class is None else str(actual.answer_class)
    different = selected != converted
    if different:
        # ASC picks the first to appear. The F2R repo's ASC reimplementation
        # picks the first to reach its final frequency, as does its majority.
        c = Counter(k for k in keys if k is not None)
        assert name != 'f2r' and n == K and c[selected] == c[converted] == max(c.values())
    return int(different)


def audit(engine, name, arrays, rng):
    counts_out = Counter()
    saved, combined_var, f2r_var, f2r_bias = [], [], [], []
    ties = defaultdict(list)
    for groups, grades, costs in zip(*arrays):
        g, y, t = (list(map(int, vec)) for vec in (groups, grades, costs))
        assert len(g) == len(y) == len(t) == K
        assert all(v >= 0 or a == 0 for v, a in zip(g, y))
        counts_out['panels'] += 1
        counts_out['invalid_slots'] += g.count(-1)
        counts_out['all_invalid_panels'] += int(max(g) == -1)
        counts_out['conflicting_panels'] += int(len(set(zip(g, y))) != len(set(g)))
        stream = [(g[i], y[i], t[i]) for i in rng.permutation(K)]
        for rule in ('f2r', 'asc95', 'asc99'):
            counts_out[rule+'_terminal_choice_difference'] += upstream(engine, stream, rule)
        row_cost = []
        for repeat in (False, True):
            q = (score.panel(g, y, t, 'f2r') if repeat else screen.design(g, y, t, L, 'combined'))
            full, early, pos, calls, paid, complete = alternate(g, y, t, repeat)
            assert (q.target, q.early, q.bias+q.early*q.target, q.calls, q.tokens, q.full_tokens) == (
                full, early, pos, calls, paid, sum(t)), (name, counts_out['panels'], repeat)
            row_cost.append(float(paid))
            variance = pos + (1-early)*full**2 - (pos + (1-early)*full)**2
            assert variance == q.risk-q.bias**2
            if repeat:
                f2r_var.append(float(variance))
                f2r_bias.append(float(pos-early*full))
                ties['f2r'].append(float((1-early)*full*(1-full)))
            else:
                assert complete is None or complete == q.complete(0)
                combined_var.append(float(pos+(1-early)*(complete or 0)**2-full**2))
                counts_out['completion_reachable'] += int(complete is not None)
        saved.append(row_cost)
        ties['full'].append(float(full*(1-full)))
        for rule in ('asc95', 'asc99'):
            p = score.panel(g, y, t, rule)
            ties[rule].append(float((1-p.early)*full*(1-full)))
    n = len(saved)
    cost = np.sum(saved, axis=0)/arrays[2].sum()
    return dict(**counts_out,
                combined=dict(cost_pct=100*cost[0], rmse_pp=100*sqrt(sum(combined_var))/n),
                f2r=dict(cost_pct=100*cost[1], rmse_pp=100*sqrt(sum(f2r_var)+sum(f2r_bias)**2)/n),
                terminal_selection_extra_mse_pp2={k:10000*sum(v)/n**2 for k, v in ties.items()})


def main(data, cache=None):
    engine = Engine(data=data, cache=cache, offline=True)
    rng = np.random.default_rng(SEED)
    threshold = thresholds(engine)
    total, cells = Counter(), {}
    read = lambda n: json.loads((ROOT/'results/maj'/f'{n}.json').read_text())
    math = read('screen')['sources']
    controls, mt = read('screen_control')['sources'], read('mt')['cells']
    def banks():
        for key, a in screen.collections(data):
            if key in controls:
                yield key, a, math[key], controls[key]
        for key in sorted(mt):
            with np.load(data/'mt'/f'{key}.npz', allow_pickle=False) as f:
                yield key, tuple(f[s] for s in ('group','grade','tokens')), mt[key], mt[key]['control']
    worst = 0.
    for name, a, target, control in banks():
        r = cells[name] = audit(engine, name, a, rng)
        total.update({k:v for k, v in r.items() if isinstance(v, int)})
        for kind, ref in [('combined', target['methods']['combined']['corrected']),
                          ('f2r', control['raw']['f2r'])]:
            for k, val in r[kind].items():
                worst = max(worst, abs(val-ref[k]))
                assert abs(val-ref[k]) < 1.e-9, (name, kind, k, val, ref[k])
        if not r['conflicting_panels']:
            r['raw_selected_rmse_pp'] = {
                rule: sqrt(delta+(control['raw'][rule]['rmse_pp']**2 if rule != 'full' else 0.))
                for rule, delta in r['terminal_selection_extra_mse_pp2'].items()}
        print(name, r['panels'], flush=True)
    assert len(cells) == len(controls)+len(mt) == 57
    return dict(scope='Reuse the published 32-slot arrays and compare aggregate scores. '
                'Overlapping archives, repeated tasks and alternative parsers count separately. '
                'Native terminal-selection sensitivity only when each label has a unique grade.',
                asc_revision=src.asc_data.REV, f2r_revision=src.REV, order_seed=SEED, thresholds=threshold,
                checks_per_panel=dict(shuffled_upstream=3, exact_first_hit_profiles=2),
                totals=total, max_abs_aggregate_difference_pp=worst, cells=cells)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'data/maj')
    p.add_argument('--out', type=Path, default=ROOT/'results/maj/compare_audit.json')
    p.add_argument('--cache', type=Path)
    p.add_argument('--offline', action='store_true', help='Already the default, for compatibility with replay scripts')
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError('Comparison assertions must be enabled.')
    result = main(args.data, args.cache)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['totals'], result['max_abs_aggregate_difference_pp'])
