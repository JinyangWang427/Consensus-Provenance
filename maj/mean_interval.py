"""Two-sided score intervals for 32 slots, with no audit or grade consistency assumption.

Run python3 -B maj/mean_interval.py --data data/maj --out results/maj/mean_interval.json.
The tilt magnitude is preassigned to one. See mean_interval.md for the proof.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from math import comb, exp, expm1, log, log1p
import json
from pathlib import Path

import numpy as np

if __package__:
    from .check_small import stop
    from .evaluate import ROOT, load
    from .interval import K, NREP, RHO, SOURCES, certificate
    from .score import slot, panel, profile, run
else:
    from check_small import stop
    from evaluate import ROOT, load
    from interval import K, NREP, RHO, SOURCES, certificate
    from score import slot, panel, profile, run


def require(ok, *details):
    if not ok:
        raise ArithmeticError(details)


# Cubic Hermite interpolation of exp(t) at both endpoints. The sign
# reversal uses the same Bernstein coefficients in reverse order.
PHI = (1., 4/3, 2*exp(1)/3, exp(1))
EARLY = np.array([[j/3-log(PHI[j]), (3-j)/3-log(PHI[3-j])] for j in range(4)])
SIGNS = np.array([1., -1.])


def class_law(n, positives):
    """First three grades of one class given that it hits."""
    return tuple(F(comb(positives, j)*comb(n-positives, 3-j), comb(n, 3))
                 for j in range(4))


def check_coefficients():
    require(K == 32 and np.min(EARLY) >= 0 and np.max(EARLY[[0, 3]]) == 0,
            'coefficients')
    tests = 0
    for m in range(3, K+1):
        for j in range(m+1):
            law = class_law(m, j)
            require(sum(law) == 1, 'hypergeometric')
            value = sum(float(x)*v for x, v in zip(law, PHI))
            require(value <= exp(j/m)+1e-14, 'interpolation', m, j)
            if j in (0, m):
                require(abs(value-exp(j/m)) < 1.e-14, 'interpolation node')
            tests += 1
    return tests


def distribution(groups, grades, costs):
    """Only run on a paid full panel or by the offline evaluator."""
    require(len(groups) == K, 'panel size')
    prof = panel(groups, grades, costs, 'veto3')
    sizes = Counter(int(x) for x in groups if x >= 0)
    pos = Counter(int(x) for x, y in zip(groups, grades) if x >= 0 and y)
    hit, _ = profile('veto3', K, tuple(sorted(sizes.values(), reverse=True)))
    mass = [F(0)]*4
    for label, m in sizes.items():
        if hit[m]:
            require(m >= 3, 'early class has fewer than three representatives')
            for j, v in enumerate(class_law(m, pos[label])):
                mass[j] += v*hit[m]
    require(sum(mass) == prof.early, 'exit probability')
    y = prof.target
    q = 1-prof.early
    require(sum((F(j, 3)-y)*v for j, v in enumerate(mass)) == prof.bias,
            'bias preserved')
    correction = prof.complete(0)-y
    variance = sum((F(j, 3)-y)**2*v for j, v in enumerate(mass))+q*correction**2
    require(variance <= prof.risk+q*correction**2, 'variance contraction')

    # A - e evaluated directly to avoid cancellation near a certain early exit.
    raw = np.zeros(2)
    for j, v in enumerate(mass):
        raw += float(v)*np.expm1(SIGNS*float(F(j, 3)-y)-EARLY[j])
    require(max(raw) <= float(q*RHO)*expm1(1)+2.e-14, 'exit moment')
    if q:
        require(max(raw) < float(q), 'logarithm domain')
        C = np.maximum(0., SIGNS*float(correction)-np.log1p(-raw/float(q)))
    else:
        C = np.zeros(2)
    moment = float(prof.early)+raw+float(q)*np.exp(SIGNS*float(correction)-C)
    require(max(moment) <= 1+2.e-13, 'moment bound')
    return prof, mass, C, variance


def observe(read, rng):
    """Return the unbiased score, its two observable penalties, calls and token count.

    rng is supplied to the common callback API with audit probability zero.
    No additional coin can cause an early hit to be followed by completion.
    """
    rows = []
    def take():
        rows.append(slot(*read()))
        return rows[-1]
    score, n, fees, hit = run(K, 'veto3', take, rng, audit=0.)
    require(n == len(rows) and hit == (n < K), 'callback count')
    if hit:
        label = rows[-1][0]
        seen = [int(y) for x, y, _ in rows if x == label][:3]
        require(label >= 0 and len(seen) == 3, 'winner')
        j = sum(seen)
        return j/3, EARLY[j].copy(), n, fees
    prof, _, penalty, _ = distribution(*zip(*rows))
    require(score == float(prof.complete(0)), 'full estimate')
    return score, penalty, n, fees


def interval(scores, penalties, alpha=.05):
    """Unclipped lower and upper limits for the benchmark mean on a unit scale."""
    require(0 < alpha < 1 and len(scores) == len(penalties) > 0, 'interval input')
    limits = (np.sum(penalties, axis=0)+log(2/alpha))/len(scores)
    return np.mean(scores)-limits[0], np.mean(scores)+limits[1]


def check_stream():
    """Enumerate valid words and both possibilities for the last valid position.

    Interior null locations do not affect this rule or its output, but costs
    are checked on each concrete order. Arrival in the final slot matters.
    """
    a, b, c, d = (4, 1, 5), (4, 0, 9), (1, 1, 8), (1, 0, 2)
    rng = np.random.default_rng(90210)
    tested = clipped = 0
    for valid in ((), (a, a, b), (a, a, b, b), (a, b, b, d, c, c),
                  (a, b, a, c, d, d, c), (a, a, a, d, d, d, d, d)):
        n = len(valid)
        missing = ((-1, 0, 3),)*(K-n)
        full, mass, C, _ = distribution(*zip(*(valid+missing)))
        seen = [F(0)]*5
        orders = set(permutations(valid))
        cases = ((False, F(K-n, K)), (True, F(n, K))) if n else ((False, F(1)),)
        for word in orders:
            for terminal, probability in cases:
                rows = word[:-1]+missing+word[-1:] if terminal else word+missing
                calls, first = stop('veto3', tuple(x[0] for x in rows))
                if first is None:
                    idx, value, bound = 4, full.complete(0), C
                else:
                    label = rows[first][0]
                    idx = sum([v for u, v, _ in rows[:calls] if u == label][:3])
                    value, bound = F(idx, 3), EARLY[idx]
                seen[idx] += probability/len(orders)
                stream = iter(rows)
                score, pen, paid, fees = observe(stream.__next__, rng)
                require(paid == calls and fees == sum(x[2] for x in rows[:calls]),
                        'path cost')
                require(len(list(stream)) == K-paid, 'read future')
                require(abs(score-float(value)) < 1e-14 and np.array_equal(pen, bound),
                        'path score or penalty')
                tested += 1
        require(seen == mass+[1-full.early], 'path distribution')
        if n == 3:
            require(np.all(C == 0), 'negative completion penalty must be capped')
            clipped += 1
    return dict(callbacks=tested, negative_penalty_cases=clipped)


def sample(groups, grades, costs):
    n = len(groups)
    rng = np.random.default_rng(171931)
    live = np.random.default_rng(6465)
    sums = np.zeros((NREP, 2))
    errors = np.zeros(NREP)
    exact = np.zeros(2)
    scores, penalties = [], []
    tokens = variance = targets = first_variance = mixed_hits = F(0)
    mixed = complete = 0
    observed_tokens = 0
    for x, g, c in zip(groups, grades, costs):
        mixed += int(bool((set(x[g.astype(bool)]) & set(x[~g.astype(bool)])) - {-1}))
        p, early, C, v = distribution(x, g, c)
        q = 1-p.early
        variance += v
        first_variance += p.risk+q*(p.complete(0)-p.target)**2
        mixed_hits += early[1]+early[2]
        tokens += p.tokens
        targets += p.target
        # Positive grades first for agreement with the homogeneous check.
        probs = np.array([float(z) for z in early[::-1]+[q]])
        values = np.array([1., 2/3, 1/3, 0., float(p.complete(0))])
        fees = np.vstack((EARLY[::-1], C))
        exact += probs@fees
        draw = np.searchsorted(np.cumsum(probs)[:4], rng.random(NREP), side='right')
        errors += values[draw]-float(p.target)
        sums += fees[draw]
        order = live.permutation(K)
        read = iter(zip(x[order], g[order], c[order])).__next__
        score, obs, t, paid = observe(read, live)
        require(paid == int(c[order[:t]].sum()), 'live accounting')
        require(t < K or np.array_equal(obs, C), 'completion penalty')
        scores.append(score)
        penalties.append(obs)
        observed_tokens += int(paid)
        complete += int(t == K)
    radii = log(40)+sums
    covered = (errors <= radii[:, 0]) & (-errors <= radii[:, 1])
    expected_radii = 100*(log(40)+exact)/n
    limits = interval(scores, penalties)
    return dict(n=n, mixed=mixed, target_pp=100*float(targets)/n,
                expected_mixed_exit_chance=float(mixed_hits)/n,
                mean_unclipped_half_width_pp=float(expected_radii.mean()),
                mean_unclipped_width_pp=float(expected_radii.sum()),
                expected_lower_and_upper_radii_pp=expected_radii.tolist(),
                rmse_pp=100*float(variance)**.5/n,
                first_representative_rmse_pp=100*float(first_variance)**.5/n,
                expected_cost_pct=100*float(tokens)/int(costs.sum()),
                empirical_coverage=float(covered.mean()),
                coverage_mcse=float(covered.std(ddof=1)/NREP**.5),
                first_live_score_pp=100*float(np.mean(scores)),
                first_live_interval_pp=[100*float(z) for z in limits],
                first_live_completions=complete,
                first_live_cost_pct=100*observed_tokens/int(costs.sum()))


def study(data):
    proof = certificate()
    proof.pop('tilts', None)
    proof.update(conditional_laws=check_coefficients(), **check_stream())
    result = dict(scope='Exploratory two-sided fixed-benchmark intervals. Random independent '
                        'permutations only. Use first three observed grades of the hit class, '
                        'no audits, no within-class grade assumption. Costs exclude grading. '
                        'Widths and RMSE integrate over orders, with logarithms evaluated numerically. '
                        'The coverage simulation samples the five possible terminal events per panel.',
                  K=K, rule='veto3', tilt=1., alpha=.05, early_penalties=EARLY.tolist(),
                  simulation_repeats=NREP, simulation_seed=171931, callback_seed=6465,
                  certificate=proof, sources={})
    for name in SOURCES:
        g, y, c, _, _ = load(data, name, K)
        row = result['sources'][name] = sample(g, y, c)
        print(name, row['mixed'], row['rmse_pp'], row['mean_unclipped_half_width_pp'],
              row['empirical_coverage'], row['expected_cost_pct'], flush=True)
    return result


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--data', type=Path, default=ROOT/'data/maj')
    arg.add_argument('--out', type=Path, required=True)
    cfg = arg.parse_args()
    cfg.out.write_text(json.dumps(study(cfg.data), indent=2, allow_nan=False)+'\n')
