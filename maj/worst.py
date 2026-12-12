"""Exact worst-panel certificates for deterministic early exits with no audits.

Run from the repository root with
python3 -B maj/worst.py --out results/maj/worst.json

Only the preceding valid-count layer is retained. Each transition counts
permutations of distinct slots, independently of score.words' multiset words.
The live score.panel implementation rechecks every maximizing witness.
"""
import argparse
import json
from fractions import Fraction as F
from math import comb, factorial
from pathlib import Path

if __package__:
    from .score import panel, trigger, words, profile
else:
    from score import panel, trigger, words, profile


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def partitions(n, cap):
    if n == 0:
        yield ()
        return
    for x in range(min(n, cap), 0, -1):
        for rest in partitions(n-x, x):
            yield (x,) + rest


def step(h, mult, old, denom, rule):
    """Count first hits per designated class size over all n! valid orders.

    A last slot of a class of size x has x choices per such class.
    For an earlier marked hit, deleting that same class changes its size
    to x-1. Deleting a different class leaves its marked size unchanged.
    """
    hits = dict.fromkeys(mult, 0)
    j = 0
    for x, count in mult.items():
        j += count
        child = h[:j-1] + ((x-1,) if x > 1 else ()) + h[j:]
        prev = old[child]
        for y in mult:
            hits[y] += x * (count - (x == y)) * prev.get(y, 0)
        hits[x] += x * prev.get(x-1, 0)
    alive = denom - sum(mult[y]*z for y, z in hits.items())
    require(alive >= 0, 'negative live count')
    last = 0
    if h and trigger(rule, h[0], h[1] if len(h) > 1 else 0):
        last, alive = alive, 0
        hits[h[0]] += last
    return hits, alive, last


def best_grade(x, y, den, L):
    """Maximize [x (1-t)^2 + y t(1-t)]/den over t=j/L <= 1/2."""
    if not L:
        return 0, 1, 0
    if y <= 2*x:
        return x, den, 0
    # The vertex is (y-2*x)/(2*(y-x)). Pick the nearest feasible grid point.
    j = min(L//2, (L*(y-2*x) + y-x) // (2*(y-x)))
    return (x*(L-j) + y*j)*(L-j), den*L**2, j


class Search:
    def __init__(self, K, rule):
        self.K, self.rule = K, rule
        self.rows = self.zero = self.positive = 0
        self.d = 4 if rule == 'four' else int(rule[4:])
        self.best = {}

    def offer(self, key, num, den, h, q, w, total, positives):
        prev = self.best.get(key)
        if prev is None or num * prev[1] > den * prev[0]:
            self.best[key] = (num, den, h, q, w, total, positives)

    def row(self, h, tie, q, w, total):
        """q, w are natural completion and nonwinner hit counts at denominator total."""
        self.rows += 1
        require(min(q, w, total-q-w) >= 0, 'invalid multinomial')
        if not q:
            self.zero += 1
            require(w == 0, 'zero completion with a nonwinner hit')
        if w:
            self.positive += 1
        self.offer('abs_raw_bias', w, total, h, q, w, total, 0)
        if q:
            self.offer('abs_completion_correction', w, q, h, q, w, total, 0)
        slots = h[0]*tie if h else 0
        a = total - q - w
        if q:
            x, y, den = w*(q+w), a*q, total*q
        else:
            x, y, den = 0, 1, 1
        for name, X, Y, D, L in (('variance', x, y, den, slots),
                                  ('consistent_variance', x, y, den, tie),
                                  ('raw_mse', w, a, total, slots)):
            num, div, j = best_grade(X, Y, D, L)
            if name == 'consistent_variance' and h:
                j *= h[0]
            self.offer(name, num, div, h, q, w, total, j)

        # First d observed grades of the hit class. For ties with >= 2
        # equal-size leaders, the worst case has internally pure grades.
        if h and tie == 1 and h[0] >= self.d:
            M, d = h[0], self.d
            f = d*(M-1)
            num, div, j = best_grade(x*f, y*(M-d), den*f, M)
        else:
            num, div, j = best_grade(x, y, den, tie)
            j *= h[0] if h else 0
        self.offer('first_d_mean_variance', num, div, h, q, w, total, j)

    def export(self):
        records = {}
        for key, (num, den, h, q, w, total, j) in self.best.items():
            # All nonwinning classes have grade one. Fill leading classes in
            # order, assigning one to their first j slots collectively.
            K = self.K
            g = [i for i, count in enumerate(h) for _ in range(count)]
            M = h[0]*h.count(h[0]) if h else 0
            y = [int(i < j or i >= M) for i in range(len(g))]
            missing = K-len(g)
            item = panel(g+[-1]*missing, y+[0]*missing, [1]*K, self.rule)
            value = F(num, den)
            ys = F(j, M) if M else F(0)
            require(item.target == ys and 1-item.early == F(q, total), 'witness law')
            require(item.bias == F(w, total)*(1-ys), 'witness bias')
            if key == 'consistent_variance':
                require(not h or j % h[0] == 0, 'inconsistent witness')
            correction = item.complete(0)-ys
            variance = item.risk + (1-item.early)*correction**2
            mean_variance = variance
            if key == 'first_d_mean_variance' and h and j % h[0] != 0:
                require(h.count(h[0]) == 1 and h[0] >= self.d, 'mixed leader')
                # Recheck finite-population variance using the exact PMF.
                d = self.d
                mse = sum(F(comb(j, i)*comb(M-j, d-i), comb(M, d)) *
                          (F(i, d)-ys)**2 for i in range(d+1))
                mean_variance += (item.early - F(w, total))*(mse - ys*(1-ys))
            actual = {'abs_raw_bias': abs(item.bias), 'abs_completion_correction': abs(correction),
                      'variance': variance, 'consistent_variance': variance,
                      'raw_mse': item.risk, 'first_d_mean_variance': mean_variance}
            require(actual[key] == value, 'score.panel disagrees with maximum')
            records[key] = dict(exact=str(value), value=float(value),
                                valid_class_sizes=list(h), abstentions=missing,
                                positive_slots_in_leading_classes=j,
                                target=str(ys), completion_probability=str(F(q, total)),
                                nonwinner_hit_probability=str(F(w, total)))
        return dict(histograms=self.rows, no_completion=self.zero,
                    nonwinner_hit_possible=self.positive, maxima=records)


def enumerate_veto(sizes, rule):
    searches = [Search(K, rule) for K in sizes]
    old = {}
    for n in range(max(sizes)+1):
        layer = {}
        denom = factorial(n)
        for h in partitions(n, n):
            mult = {}
            for x in h:
                mult[x] = mult.get(x, 0)+1
            hits, live, last = step(h, mult, old, denom, rule)
            layer[h] = hits
            tie = mult[h[0]] if h else 0
            others = denom - live - (tie*hits[h[0]] if h else 0)
            for result in searches:
                K = result.K
                if K >= n:
                    # The last valid label is also slot K with probability n/K.
                    # Any first hit there is necessarily a full-panel winner.
                    result.row(h, tie, K*live+n*last, K*others, K*denom)
        old = layer
    return {str(result.K): result.export() for result in searches}


def enumerate_four(sizes):
    searches = [Search(K, 'four') for K in sizes]
    hits = {K: [sum(comb(x, j)*comb(K-x, 6-j) for j in range(4, 7))
                for x in range(K+1)] for K in sizes}
    for n in range(max(sizes)+1):
        for h in partitions(n, n):
            tie = h.count(h[0]) if h else 0
            for result in searches:
                K = result.K
                if K >= n:
                    a = tie*hits[K][h[0]] if h else 0
                    w = sum(hits[K][x] for x in h[tie:])
                    den = comb(K, 6)
                    result.row(h, tie, den-a-w, w, den)
    return {str(result.K): result.export() for result in searches}


def run(sizes):
    require(sizes and min(sizes) >= 7 and len(set(sizes)) == len(sizes), 'distinct K >= 7')
    results = {}
    for rule in ('veto2', 'veto3', 'veto4', 'veto5', 'four'):
        by_size = enumerate_four(sizes) if rule == 'four' else enumerate_veto(sizes, rule)
        results[rule] = by_size
        for K, row in by_size.items():
            m = row['maxima']
            print(rule, K, row['histograms'], m['abs_completion_correction']['exact'],
                  m['variance']['exact'], m['variance']['valid_class_sizes'], flush=True)
        words.cache_clear()
        profile.cache_clear()
    return dict(scope='Sharp maxima for the fixed K, no audits, uniform random ordering. '
                      'Unscaled scores in [0,1] before completion correction. '
                      'Every partition of every valid count from zero to K is checked. '
                      'The remaining slots abstain. Binary grades can disagree within classes '
                      'except under consistent_variance. The early score uses the first representative '
                      'except under first_d_mean_variance, which averages the first d hit-class grades '
                      '(d=4 for four).',
                witnesses='All nonleading classes have grade one. Of the leading slots in '
                          'class order, assign one to the first indicated number and zero to '
                          'the rest. All abstentions have grade zero. score.panel rechecks each maximum.',
                rules=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', nargs='+', type=int, default=[16, 32, 40])
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    obj = run(args.sizes)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
