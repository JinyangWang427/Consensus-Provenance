"""Rational minimax certificates for linear predictions of realized batch agreement.

Run python study/finite_certificate.py to regenerate results/finite_certificate.json
or add --check to verify the saved results. Only the Python standard library is used.

N counts accepted records. On each record J denotes the minority count among
five source ballots and Y indicates that a sixth ballot agreed with their winner.
We predict mean(Y) by mean(w[J]), without clipping. Conditional on acceptance
and a fixed p, write e = w[J] - Y. For N iid records the scaled loss is

    N * MSE = E[e**2] + (N-1) * E[e]**2.

This is convex in the accepted item law, so the supremum over iid mixtures
equals the supremum over p. The dual weights below average *risks at fixed p*,
which differs from the risk of drawing p anew from this discrete distribution.
The certificate covers unrestricted linear histogram rules, with no claim
about nonlinear rules or about estimating the population mean.
"""
import argparse
from fractions import Fraction as F
from itertools import product
import json
from math import comb, sqrt
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'finite_certificate.json'

# Candidate dual supports found numerically by equalizing active risks and
# setting their interior derivatives to zero. Verification below requires no
# optimality assumption about these candidates and no optimizer. Each row
# supplies z = p(1-p) values and all but the last probability, as decimals.
SUPPORTS = {
    'full': {
        25: ('.18874081713471 .25', '.28459076541031'),
        100: ('0 .19881519942396 .25', '.00676476439 .28022088372580'),
        500: ('.02296562693727 .21135476381440 .25', '.00706852268868 .24760540215202'),
        2000: ('.07675942713071 .22026054038050 .25', '.00857522392776 .23583883375408'),
    },
    'retained': {
        25: ('.18451565679881 .25', '.28162424319283'),
        100: ('0 .19146965365229 .25', '.01083729682564 .25133399949704'),
        500: ('0 .19460534200326 .25', '.01038379086171 .15563298385457'),
        2000: ('0 .19717300556977 .25', '.00637531109199 .09040039006169'),
    },
}


def ballot_law(policy):
    """Enumerate all six-bit strings, grouping by their total number of ones."""
    gate = {'full': (5, 5, 5), 'retained': (5, 5, 2)}[policy]  # acceptance times 5
    rows = [[] for _ in range(7)]
    for bits in product((0, 1), repeat=6):
        k = sum(bits[:5])
        j = min(k, 5-k)
        y = int(bits[5] == (k >= 3))
        rows[sum(bits)].append((j, y, gate[j]))
    if any(sorted(rows[t]) != sorted(rows[6-t]) for t in range(3)):
        raise ArithmeticError('Unexpected vote asymmetry')
    return rows


def probabilities(rows, z):
    """Return P(J=j) and P(J=j,Y=1) after selection at a rational z."""
    # Pair complementary strings. Their joint mass is z**t times
    # p**(6-2*t) + (1-p)**(6-2*t). At t=3 every string is counted directly.
    powers = [F(2), F(1)]
    for _ in range(2, 7):
        powers.append(powers[-1] - z*powers[-2])
    mass, hits = [F(0)]*3, [F(0)]*3
    for t in range(4):
        prob = z**t * (powers[6-2*t] if t < 3 else 1)
        for j, y, gate in rows[t]:
            mass[j] += gate*prob
            hits[j] += gate*prob*y
    denominator = sum(mass)
    return [v/denominator for v in mass], [v/denominator for v in hits]


def dual_minimum(rows, n, support):
    """Minimize the dual-weighted quadratic w'Aw - 2b'w + c exactly."""
    a = [[F(0)]*3 for _ in range(3)]
    b, c = [F(0)]*3, F(0)
    for z, lam in support:
        q, hits = probabilities(rows, z)
        mu = sum(hits)
        c += lam * (mu + (n-1)*mu**2)
        for i in range(3):
            b[i] += lam * (hits[i] + (n-1)*q[i]*mu)
            a[i][i] += lam*q[i]
            for j in range(3):
                a[i][j] += lam*(n-1)*q[i]*q[j]
    # Positive definite since every support includes z=1/4 with positive
    # probability and every margin occurs there. Solve Aw=b by elimination.
    system = [row + [v] for row, v in zip(a, b)]
    for i in range(3):
        pivot = system[i][i]
        if pivot <= 0:
            raise ArithmeticError('Nonpositive pivot')
        system[i] = [v/pivot for v in system[i]]
        for j in range(3):
            if i != j:
                scale = system[j][i]
                system[j] = [x-scale*y for x, y in zip(system[j], system[i])]
    w = [row[-1] for row in system]
    return w, c - sum(x*y for x, y in zip(b, w))


def slack_coefficients(rows, n, weights, upper):
    """Bernstein coefficients on [0,1] of D(p)^2 * (upper - N*MSE)."""
    # D is five times the acceptance probability, hence D>=2. The three
    # arrays give D, D E[e], D E[e**2] in the unnormalized basis
    # p**t * (1-p)**(6-t). Convolution followed by division by C(12,t)
    # converts their products into the degree-12 Bernstein basis.
    d, b, c = ([F(0)]*7 for _ in range(3))
    for t, row in enumerate(rows):
        for j, y, gate in row:
            e = weights[j]-y
            d[t] += gate
            b[t] += gate*e
            c[t] += gate*e**2
    slack = [F(0)]*13
    for i, j in product(range(7), repeat=2):
        slack[i+j] += upper*d[i]*d[j] - c[i]*d[j] - (n-1)*b[i]*b[j]
    return [v/comb(12, t) for t, v in enumerate(slack)]


def prove_positive(coefficients, depth=0):
    """Prove strict positivity via exact midpoint de Casteljau subdivision."""
    # The Bernstein basis is nonnegative and sums to one on each interval.
    if min(coefficients) > 0:
        return 1, depth
    if coefficients[0] <= 0 or coefficients[-1] <= 0 or depth >= 40:
        raise ArithmeticError('Could not certify a strictly positive slack')
    left, right = [], []
    while coefficients:
        left.append(coefficients[0])
        right.append(coefficients[-1])
        coefficients = [(a+b)/2 for a, b in zip(coefficients, coefficients[1:])]
    l_count, l_depth = prove_positive(left, depth+1)
    r_count, r_depth = prove_positive(right[::-1], depth+1)
    return l_count+r_count, max(l_depth, r_depth)


def decimal(x):
    """Format a nonnegative rational as an exact decimal with 14 places."""
    units = x*10**14
    if x < 0 or units.denominator != 1:
        raise ArithmeticError('Value cannot be written as an exact decimal')
    whole, remainder = divmod(int(units), 10**14)
    return f'{whole}.{remainder:014d}'


def certificate(policy, n):
    points, masses = SUPPORTS[policy][n]
    z = list(map(F, points.split()))
    lam = list(map(F, masses.split()))
    lam.append(1-sum(lam))
    if len(z) != len(lam) or min(lam) <= 0 or min(z) < 0 or max(z) != F(1, 4):
        raise ValueError('Invalid support')
    support = list(zip(z, lam))
    rows = ballot_law(policy)
    solution, dual = dual_minimum(rows, n, support)
    # Round down the lower bound. Certify the rounded coefficients themselves,
    # including the binary floating-point values that readers of JSON obtain.
    lower = F(dual*10**14 // 1, 10**14)
    upper = lower + F(1, 10**11)
    weights = [round(x, 14) for x in solution]
    floats = list(map(float, weights))
    checks = {}
    for key, values in [('decimal', weights), ('binary64', list(map(F, floats)))]:
        leaves, depth = prove_positive(slack_coefficients(rows, n, values, upper))
        checks[key] = {'positive_intervals': leaves, 'max_depth': depth}
    return {
        'weights': floats,
        'weights_decimal': list(map(decimal, weights)),
        'dual_support': [{'z': decimal(x), 'lambda': decimal(v)} for x, v in support],
        'n_times_mse_lower': decimal(lower),
        'n_times_mse_upper': decimal(upper),
        'n_times_mse_gap': decimal(upper-lower),
        'worst_rmse_pp_approx': 100*sqrt(float(upper/n)),
        'bernstein_subdivision': checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--check', action='store_true', help='Verify without writing')
    args = parser.parse_args()
    result = {policy: {str(n): certificate(policy, n) for n in sizes}
              for policy, sizes in SUPPORTS.items()}
    if args.check:
        if json.loads(args.out.read_text()) != result:
            raise ValueError(f'Certificate mismatch in {args.out}')
    else:
        args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Certified {sum(map(len, result.values()))} cases with N*MSE gap <= 1e-11.')


if __name__ == '__main__':
    main()
