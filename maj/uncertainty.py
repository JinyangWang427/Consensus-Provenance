"""Observable variance estimates for randomized plurality-score audits.

    python3 -B maj/uncertainty.py --data data/maj --out results/maj/uncertainty.json
    # Optional transfer analysis with --include-gsm and a separate output path.

The deployment helper observed() returns the score and one contribution to the
variance. Sum independent contributions and divide by the squared question
count. Incomplete paths contribute zero to this variance sum. The estimator
of the variance is unbiased for each fixed panel when audit > 0. The square
root and the normal-approximation interval have no such guarantee.

The simulation uses the exact three-atom conditional law of each panel.
Complete panels are needed for the retrospective simulator and evaluation of
coverage. The online estimator only needs their statistics on paths actually
reaching completion. Its cost excludes independent score verification.
"""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

if __package__:
    from .score import slot, panel, run
else:
    from score import slot, panel, run


ROOT = Path(__file__).resolve().parents[1]
K, RATE, REPEATS, SEED = 32, F(1, 10), 5000, 95817
LEVEL = 0.95
Z = NormalDist().inv_cdf((1+LEVEL)/2)
RULES = ('asc95', 'asc90', 'f2r')


def contribution(p, rate):
    """Inverse inclusion correction at the panel level, only after completion."""
    if not 0 < rate <= 1:
        raise ValueError('Positive audit probability required')
    u = 1-rate
    q = 1-u*p.early
    variance = u*p.risk + (u*p.bias)**2/q
    return variance/q


def observed(k, rule, read, rng, audit=0.1):
    """Read the same prefix as run(). Return (score, variance term, calls, cost)."""
    rate = F(str(audit))
    if not 0 < rate <= 1:
        raise ValueError('Positive audit probability required')
    paid = []

    def capture():
        row = slot(*read())
        paid.append(row)
        return row

    value, n, cost, _ = run(k, rule, capture, rng, float(rate), method='pooled')
    if n != len(paid):
        raise ArithmeticError('Mismatched observation count')
    if n < k:
        return value, 0., n, cost
    p = panel(*zip(*paid), rule)
    return value, float(contribution(p, rate)), n, cost


def atoms(p):
    """Simulator-only atom probabilities and exact moment identities."""
    u = 1-RATE
    hit_one = u*(p.bias+p.early*p.target)
    hit_zero = u*p.early-hit_one
    q = 1-hit_zero-hit_one
    y = p.complete(RATE)
    term = contribution(p, RATE)
    if min(hit_one, hit_zero) < 0 or q < RATE:
        raise ArithmeticError('Invalid atom')
    if hit_one+q*y != p.target or hit_one+q*y*y-p.target**2 != q*term:
        raise ArithmeticError('Moment identity failed')
    return tuple(map(float, (hit_one, hit_one+hit_zero, y, term, q*term, p.target)))


def aggregate(success, observations, complete_rows, n):
    """Sum scores and variance estimates given *observed* data only.

    success counts early exits graded one. complete_rows indexes the simulation
    replicate for each actually completed observation in the two-column array.
    """
    count = len(success)
    means = (success + np.bincount(complete_rows, weights=observations[:, 0], minlength=count))/n
    variances = np.bincount(complete_rows, weights=observations[:, 1], minlength=count)/n**2
    return means, variances


def sample(table, rng):
    """Generate observed early 0/1 exits or completed pairs (value, V/q)."""
    n = len(table)
    means, variances = [], []
    for _ in range(REPEATS//100):
        random = rng.random((100, n))
        success = np.sum(random < table[:, 0], axis=1)
        rows, columns = np.nonzero(random >= table[:, 1])
        observed_pairs = table[columns, 2:4]
        m, v = aggregate(success, observed_pairs, rows, n)
        means.extend(m)
        variances.extend(v)
    return np.array(means), np.array(variances)


def diagnostics(error, estimated, true_var):
    n = len(error)
    half = Z*np.sqrt(estimated)
    coverage = float(np.mean(np.abs(error) <= half+1e-14))
    # Wilson interval for Monte Carlo uncertainty of the realized coverage.
    base = 1+Z**2/n
    center = (coverage+Z**2/(2*n))/base
    delta = Z*sqrt(coverage*(1-coverage)/n+Z**2/(4*n*n))/base
    return dict(
        true_conditional_sd_pp=100*sqrt(true_var),
        empirical_bias_pp=100*error.mean(),
        empirical_sd_pp=100*error.std(ddof=1),
        true_variance_pp2=10000*true_var,
        mean_observed_variance_pp2=10000*estimated.mean(),
        mcse_observed_variance_mean_pp2=10000*estimated.std(ddof=1)/sqrt(n),
        zero_variance_draws=int((estimated == 0).sum()),
        wald_mean_half_width_pp=100*half.mean(),
        wald_coverage=coverage,
        coverage_mc_wilson95=[center-delta, center+delta],
        below_nominal=bool(coverage < LEVEL),
        oracle_sd_coverage=float(np.mean(np.abs(error) <= Z*sqrt(true_var)+1e-14)))


def live_check(groups, grades, costs, rule, panels):
    """Check live callback costs and variance on a separate diagnostic stream."""
    rng = np.random.default_rng(SEED+1)
    incomplete = 0
    n = min(64, len(groups))
    for i in range(n):
        perm = rng.permutation(K)
        tape = list(zip(groups[i][perm], grades[i][perm], costs[i][perm]))
        seen = []

        def read():
            seen.append(tape[len(seen)])
            return seen[-1]

        value, v, calls, cost = observed(K, rule, read, rng)
        if calls != len(seen) or cost != sum(x[2] for x in seen):
            raise ArithmeticError('Mismatched live costs')
        if calls == K:
            if value != float(panels[i].complete(RATE)) or v != float(contribution(panels[i], RATE)):
                raise ArithmeticError('Wrong live completion')
        else:
            incomplete += 1
            if value not in (0, 1) or v:
                raise ArithmeticError('Wrong live exit')
    return dict(checked=n, incomplete=incomplete)


def evaluate(data, include_gsm=False):
    result = dict(
        condition='Fixed archived slots. Random reorderings and independent audits per prompt. '
                  'No newly generated, task-population or worker uncertainty.',
        procedure='Unclipped pointwise Wald intervals. Completed observations contribute V/q '
                  'and exits contribute zero to the variance numerator. Divide by N squared. '
                  'Only the variance estimate is unbiased. Coverage is evaluated empirically.',
        simulation='Exact three-outcome law per prompt, independent RNG reset for every source/rule. '
                   'Only completed value and V/q enter on completed paths. The oracle SD interval '
                   'is a retrospective diagnostic. Wilson intervals indicate Monte Carlo noise only, '
                   'without correction for multiple comparisons.',
        seed=SEED, repeats=REPEATS, K=K, audit=float(RATE), nominal=LEVEL, sources={})
    sources = ['qwen', 'llama', 'hard']
    if include_gsm:
        sources.append('gsm')
    for key in sources:
        path = data/(key+'.npz')
        with np.load(path, allow_pickle=False) as archive:
            g, y, c = (archive[k][:, :K] for k in ('group', 'grade', 'tokens'))
        if g.shape != y.shape or y.shape != c.shape or g.shape[1] != K:
            raise ValueError(f'Unexpected panel dimensions in {key}')
        rec = result['sources'][key] = dict(n=len(g), sha256=sha256(path.read_bytes()).hexdigest(),
                                             rules={})
        for rule in RULES:
            panels = [panel(*row, rule) for row in zip(g, y, c)]
            table = np.array([atoms(p) for p in panels])
            means, variances = sample(table[:, :4], np.random.default_rng(SEED))
            target = table[:, 5].mean()
            exact = table[:, 4].sum()/len(table)**2
            info = diagnostics(means-target, variances, exact)
            info['callback_checks'] = live_check(g, y, c, rule, panels)
            rec['rules'][rule] = info
            print(key, rule, 'coverage %.3f, oracle %.3f, mean half-width %.3f pp' % (
                info['wald_coverage'], info['oracle_sd_coverage'], info['wald_mean_half_width_pp']),
                flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data'/'maj')
    parser.add_argument('--out', type=Path, default=ROOT/'results'/'maj'/'uncertainty.json')
    parser.add_argument('--include-gsm', action='store_true')
    args = parser.parse_args()
    metrics = evaluate(args.data, args.include_gsm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
