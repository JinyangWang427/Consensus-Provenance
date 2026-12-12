"""Independent exhaustive checks for the finite-panel score and the live API.

Run python3 -B maj/check_small.py. This check uses no raw model data. All
permutations of paid slot indices are equally likely, including invalid outputs.
The oracle integrates the beta density by polynomial expansion, without calling
any production trigger, stopping recurrence or hypergeometric formula.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from math import comb, factorial, isclose

if __package__:
    from .score import panel, profile, run
else:
    from score import panel, profile, run


def check(condition, *context):
    if not condition:
        raise AssertionError(context)


@lru_cache(None)
def crosses(rule, a, b, t):
    if rule == 'four':
        return t <= 6 and a >= 4
    if rule == 'f2r':
        return a >= 2
    if rule in ('veto2', 'veto3'):
        threshold = 2 if rule == 'veto2' else 3
        return b+1 <= threshold and a >= threshold+b
    # P(X<1/2) with X ~ Beta(a+1,b+1), evaluated without a binomial tail.
    def integral(u):
        return sum((-1)**j * comb(b, j)*u**(a+j+1)/(a+j+1) for j in range(b+1))
    return 100 * integral(F(1, 2)) <= (100-int(rule[3:])) * integral(F(1))


def score_all(groups, grades):
    labels = set(groups) - {-1}
    if not labels:
        return F(0)
    first = max(groups.count(x) for x in labels)
    y = [F(sum(g for v, g in zip(groups, grades) if v == x), first)
         for x in labels if groups.count(x) == first]
    return sum(y)/len(y)


@lru_cache(maxsize=60000)
def stop(rule, seq):
    """Report last paid position count and index of earliest winning exemplar."""
    for t in range(1, len(seq)):
        if seq[t-1] < 0:
            continue
        prefix = seq[:t]
        scores = sorted(((prefix.count(x), x) for x in set(prefix) if x >= 0), reverse=True)
        a, x = scores[0]
        b = scores[1][0] if len(scores) > 1 else 0
        if crosses(rule, a, b, t):
            return t, prefix.index(x)
    return len(seq), None


def exact(rule, rows):
    groups, grades, costs = zip(*rows)
    k = len(rows)
    y = score_all(groups, grades)
    calls = fees = successes = hits = 0
    winners, read = Counter(), Counter()
    for order in permutations(range(k)):
        seq = tuple(groups[i] for i in order)
        t, first = stop(rule, seq)
        calls += t
        read.update(order[:t])
        fees += sum(costs[i] for i in order[:t])
        if first is not None:
            successes += grades[order[first]]
            hits += 1
            winners[seq[first]] += 1
    denom = factorial(k)
    e, a = F(hits, denom), F(successes, denom)
    bias = a-y*e
    risk = a*(1-y)**2 + (e-a)*y**2
    expected = (y, e, bias, risk, F(calls, denom), F(fees, denom), sum(costs))
    p = panel(groups, grades, costs, rule)
    observed = p.target, p.early, p.bias, p.risk, p.calls, p.tokens, p.full_tokens
    check(expected == observed, 'profile', rule, rows, expected, observed)
    h = tuple(sorted((groups.count(x) for x in set(groups) if x >= 0), reverse=True))
    wins, paid = profile(rule, k, h)
    for i, v in enumerate(groups):
        size = groups.count(v) if v >= 0 else 0
        check(paid[size] == F(read[i], denom), 'slot inclusion', rule, rows, i)
        if v >= 0:
            check(wins[size] == F(winners[v], denom), 'win', rule, rows, i)
    return expected


def all_shapes(k):
    # One representative of each vote histogram up to class permutations.
    for valid in range(k+1):
        for m in range(valid+1):
            for counts in combinations_with_replacement(range(1, valid+1), m):
                if sum(counts) == valid:
                    labels = [-1]*(k-valid)
                    for j, n in enumerate(counts):
                        labels += [j*3+7]*n
                    yield tuple((x, i % 2 if x >= 0 else 0, (i+1)**2-1)
                                for i, x in enumerate(labels))


class Coin:
    def __init__(self, value):
        self.value, self.calls = value, 0

    def random(self):
        self.calls += 1
        check(self.calls == 1, 'more than one audit coin')
        return self.value


def live(rule, rows, truth, rate):
    """Check both audit outcomes for every distinct order, not just means."""
    k = len(rows)
    y, e, bias, _, _, _, _ = truth
    complete_mass = 1-(1-rate)*e
    check(complete_mass or not bias, 'unsupported zero-audit panel')
    correction = (1-rate)*bias/complete_mass if complete_mass else 0
    methods = ['raw', 'naive', 'full', 'pooled']
    if rate:
        methods.extend(['ipw', 'independent'])
    tests = 0
    for order in set(permutations(rows)):
        first_n, first_idx = stop(rule, tuple(v[0] for v in order))
        hit = first_idx is not None
        z = order[first_idx][1] if hit else None
        for audited in (False, True):
            if (audited and not rate) or (not audited and rate == 1):
                continue
            for method in methods:
                use_exit = hit and method != 'full' and (method == 'raw' or not audited)
                n = first_n if use_exit else k
                expected = y
                if use_exit:
                    expected = z
                elif method == 'pooled':
                    expected -= correction
                elif method == 'ipw' and hit:
                    expected = z + (y-z)/rate
                elif method == 'independent' and audited:
                    expected -= (1-rate)*bias/rate
                calls = []
                coin = Coin(0. if audited else .9999)

                def read():
                    check(len(calls) < n, 'attempt to read withheld slot', order, rule, method)
                    row = order[len(calls)]
                    calls.append(row)
                    return row

                value, count, cost, early = run(k, rule, read, coin, float(rate), method=method)
                check(count == n == len(calls), 'calls', order, rule, method)
                check(cost == sum(r[2] for r in order[:n]), 'cost', order, rule, method)
                check(early == (hit and method != 'full'), 'hit', order, rule, method)
                check(isclose(value, float(expected), abs_tol=1e-13, rel_tol=1e-13),
                      'prediction', order, rule, method, value, expected)
                tests += 1
    return tests


def main():
    shapes = orders = transcripts = 0
    for k in range(1, 8):
        for rows in all_shapes(k):
            rules = ('f2r', 'veto2', 'veto3', 'asc90', 'asc95', 'asc99')
            for rule in rules + (('four',) if k >= 7 else ()):
                exact(rule, rows)
                shapes += 1
                orders += factorial(k)
    a, b, c, d, invalid = (9, 1, 2), (9, 0, 5), (3, 0, 7), (5, 1, 3), (-1, 0, 11)
    # Conflicting grades, ties, nonanswers, and triggers at the last valid
    # position with and without trailing abstentions. Eight slots permit a
    # strict four-in-six crossing even when the full panel is tied.
    for rows in ((a, b, c, c), (invalid,)*7, (a,)*7, (a,)*5+(b, invalid),
                 (a,)*4+(c,)*4, (a,)*4+(b, c, invalid), (a, c, d, invalid)):
        for rule in ('asc90', 'asc95', 'asc99', 'four', 'f2r', 'veto2', 'veto3'):
            if rule == 'four' and len(rows) < 7:
                continue
            truth = exact(rule, rows)
            orders += factorial(len(rows))
            rates = (F(1, 10), F(1)) + ((F(0),) if rule in ('four', 'veto2', 'veto3') else ())
            for rate in rates:
                transcripts += live(rule, rows, truth, rate)
    for rule, k, method in [('four', 6, 'pooled'), ('f2r', 7, 'pooled'),
                            ('asc95', 7, 'pooled'), ('four', 7, 'ipw'),
                            ('four', 7, 'independent')]:
        try:
            run(k, rule, lambda: check(False, 'invalid design consumed a slot'),
                Coin(0.), audit=0., method=method)
        except ValueError:
            continue
        raise AssertionError(('accepted invalid design', rule, k, method))
    print(f'Checked {shapes} histogram/rule pairs, {orders} slot permutations, '
          f'{transcripts} live trajectories and five invalid configurations.')


if __name__ == '__main__':
    main()
