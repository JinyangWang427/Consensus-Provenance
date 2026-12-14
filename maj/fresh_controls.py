"""Exact cost-matched controls from the public short-answer panels (strict only)."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
from math import comb, isclose, sqrt
from pathlib import Path

from . import fresh_review_exact as exact

OUT = Path(__file__).resolve().parents[1] / 'results/maj'
METHODS = ('combined', 'veto4')
N, K = 500, 32


@cache
def subset_losses(classes, invalid):
    """Compute E[(Z_m-Y)^2] for every m, indexing from the empty prefix.

    Each valid class is (multiplicity, binary grade). A prefix is a uniform
    unordered subset of slots because Z_m averages grades across tied winners.
    """
    k = sum(n for n, g in classes) + invalid
    peak = max((n for n, g in classes), default=0)
    top = [g for n, g in classes if n == peak]
    y = Q(sum(top), len(top)) if top else Q(0)
    if not any(g for n, g in classes):
        return y, (Q(0),) * (k+1)
    # State: number selected, highest count, ties at highest count, positive ties.
    states = {(0, 0, 0, 0): 1}
    for n, grade in classes:
        nxt = defaultdict(int)
        choices = [(j, comb(n, j)) for j in range(1, n+1)]
        for (t, a, b, c), count in states.items():
            nxt[t, a, b, c] += count
            for j, ways in choices:
                if j > a:
                    key = (t+j, j, 1, grade)
                elif j == a:
                    key = (t+j, a, b+1, c+grade)
                else:
                    key = (t+j, a, b, c)
                nxt[key] += count * ways
        states = nxt

    # Invalid slots consume the prefix budget but never participate in a tie.
    valid = k - invalid
    counts = [0] * (valid+1)
    loss = [Q(0)] * (valid+1)
    for (t, a, b, c), count in states.items():
        z = Q(c, b) if b else Q(0)
        counts[t] += count
        loss[t] += count * (z-y)**2
    assert counts == [comb(valid, t) for t in range(valid+1)]
    sums = [Q(0)] * (k+1)
    for t, value in enumerate(loss):
        if value:
            for j in range(invalid+1):
                sums[t+j] += comb(invalid, j) * value
    assert sums[k] == 0 and sums[0] == y*y
    return y, tuple(v / comb(k, m) for m, v in enumerate(sums))


def srs(targets, saving):
    n = len(targets)
    avg = sum(targets) / n
    finite_var = sum((v-avg)**2 for v in targets) / (n-1)
    expected = n * (1-saving)
    lo = expected // 1
    p = expected - lo
    hi = lo + int(p > 0)
    assert 1 <= lo <= hi <= n and ((1-p)*lo + p*hi)/n == 1-saving
    variance = finite_var * ((1-p)/lo + p/hi - Q(1, n))
    return dict(low=lo, high=hi, high_probability=float(p), expected_items=float(expected),
                rmse_pp=100*sqrt(variance))


def fixed(mean_losses, saving, n):
    """The oracle minimizes exact conditional variance over affordable prefixes."""
    k = len(mean_losses) - 1
    candidates = []
    for m in range(1, k):
        rate = 1 - saving / (1-Q(m, k))
        if rate <= 0:
            break
        assert rate <= 1 and Q(m, k) + rate*(1-Q(m, k)) == 1-saving
        variance = (1/rate-1) * mean_losses[m] / n
        candidates.append((variance, dict(m=m, r=float(rate), rmse_pp=100*sqrt(variance))))
    assert candidates
    best = min(candidates, key=lambda pair: pair[0])[1]
    return dict(best=best, candidates=[row for var, row in candidates])


def evaluate(items):
    n = len(items)
    assert len({i for i, panel in items}) == n == N
    tokens = 0
    saved = Counter()
    variance = Counter()
    targets = []
    losses = [Q(0)] * (K+1)
    for i, panel in items:
        assert len(panel) == K
        rows = []
        for v, g, c, ended in panel:
            assert type(v) is int and -1 <= v < K and g in (0, 1) and (v >= 0 or g == 0)
            assert type(c) is int and 1 <= c <= 16 and ended in (0, 1) and (ended or c == 16)
            tokens += c
            rows.append((v, g, c) if ended else (-1, 0, c))
        classes, invalid, fee = exact.key(rows)
        y, methods = exact.calculate(classes, invalid, fee)
        check, curve = subset_losses(tuple((a, b) for a, b, _ in classes), invalid)
        assert check == y
        targets.append(y)
        for m, value in enumerate(curve):
            losses[m] += value
        for method in METHODS:
            early, positive, saving, _ = methods[method]
            err = positive - early*y
            assert early < 1 or err == 0
            variance[method] += (positive*(1-y)**2 + (early-positive)*y**2
                                 + (err**2/(1-early) if early < 1 else 0))
            saved[method] += saving
    means = [v/n for v in losses]
    cells = {}
    for method in METHODS:
        saving = saved[method] / tokens
        cells[method] = dict(saving_pct=float(100*saving),
                             expected_tokens=float(tokens-saved[method]),
                             corrected_rmse_pp=100*sqrt(variance[method])/n,
                             srs=srs(targets, saving),
                             fixed_oracle=fixed(means, saving, n))
    return dict(n=n, k=K, full_tokens=tokens, target_pct=float(100*sum(targets)/n),
                mean_prefix_loss_by_m=list(map(float, means)), methods=cells)


def test():
    # Independent enumeration includes tied positives, an all-invalid subset,
    # unequal token costs, and a correct class that loses on the full panel.
    def score(subset):
        counts = Counter(v for v, g, cost in subset if v >= 0)
        winners = {v for v, cnt in counts.items() if cnt == max(counts.values())}
        if not winners:
            return Q(0)
        grades = {v: g for v, g, cost in subset}
        return Q(sum(grades[v] for v in winners), len(winners))

    a, b, c, d = (0,1,3), (1,0,2), (2,1,1), (-1,0,7)
    for rows in [(a,a,b,b,c,c,d), (b,b,b,a,d,d), (a,c,d,d), (d,d,d), (b,b,d)]:
        classes, invalid, _ = exact.key(rows)
        y, losses = subset_losses(tuple((v, g) for v, g, p in classes), invalid)
        assert y == score(rows)
        total = sum(cost for v, g, cost in rows)
        k = len(rows)
        for m in range(k+1):
            sample = list(combinations(rows, m))
            fee = sum(cost for sub in sample for v, g, cost in sub)
            assert Q(fee, len(sample)*total) == Q(m, k)
            assert sum((score(s)-y)**2 for s in sample) / len(sample) == losses[m]
            r = Q(3, 7)
            errors = []
            for sub in sample:
                z = score(sub)
                audited = z + (y-z)/r
                assert (1-r)*z + r*audited == y
                errors.append((1-r)*(z-y)**2 + r*(audited-y)**2)
            assert sum(errors)/len(sample) == (1/r-1)*losses[m]
    targets = [Q(0), Q(1, 3), Q(1, 2), Q(1)]
    mu = sum(targets)/4
    for saving in [Q(0), Q(1, 2), Q(3, 8)]:
        out = srs(targets, saving)
        p = Q(out['high_probability'])
        risk = Q(0)
        for size, prob in [(out['low'], 1-p), (out['high'], p)]:
            risk += prob * sum((sum(s)/size-mu)**2 for s in combinations(targets, size))/comb(4, size)
        assert isclose(100*sqrt(risk), out['rmse_pp'], abs_tol=1e-12)


def main(write):
    test()
    report = dict(protocol='strict', risk_unit='conditional RMSE in percentage points',
                  cost_unit='expected generated tokens', datasets={})
    for stem in ('fresh_qa', 'fresh_qa_smol'):
        blob = (OUT/(stem+'_votes.json')).read_bytes()
        release = json.loads(blob)
        assert release['collection']['K'] == K and release['collection']['cap'] == 16
        assert set(release['tasks']) == {'nq','obqa','squad'}
        tasks = {}
        report['datasets'][stem] = dict(model=release['model'], votes_sha256=sha256(blob).hexdigest(),
                                        tasks=tasks)
        for task, items in release['tasks'].items():
            tasks[task] = group = evaluate(items)
            for method, cell in group['methods'].items():
                best = cell['fixed_oracle']['best']
                print(stem, task, method,
                      f"save {cell['saving_pct']:.2f} corrected {cell['corrected_rmse_pp']:.4f}",
                      f"SRS {cell['srs']['rmse_pp']:.4f} fixed {best['rmse_pp']:.4f}",
                      f"m {best['m']} r {best['r']:.4f}", flush=True)
    archive = OUT/'fresh_controls.json'
    if write:
        archive.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    else:
        assert report == json.loads(archive.read_text())
        print('Exact controls verified.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for verification.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Regenerate the released summary')
    main(parser.parse_args().write)
