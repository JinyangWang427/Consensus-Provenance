"""Exact arithmetic checks for odd_flip.md. Uses only the Python standard library.

Run with python3 -B theory/odd_flip.py. The checker has no data dependencies.
"""
from fractions import Fraction as F
from itertools import product
from math import comb


def check(ok, context):
    if not ok:
        raise ArithmeticError(context)


def parity(m, i):
    """Which endpoint contains full minority count i?"""
    return int((m + 1 - i) % 2 == 0)


def hard(n, p):
    """Return the law of the minority count among n+2 for the hard family."""
    N, m = n + 2, n // 2
    D = N * comb(n, m)
    return tuple(F(comb(N, i) * (N - 2*i), D) * (p if parity(m, i) else 1 - p)
                 for i in range(m + 2))


def ordered(n, pi):
    """Joint probabilities of J and ordered objections, by the four-cell identity."""
    m = n // 2
    h = [F(v, comb(n + 2, i)) for i, v in enumerate(pi)]
    h.append(h[-1])
    return tuple(tuple(comb(n, j) * h[j + shift] for shift in (0, 1, 1, 2))
                 for j in range(m + 1))


def count_strings(n):
    """Independent brute force over both possible vote orientations."""
    N, m = n + 2, n // 2
    counts = [[[0]*4 for _ in range(m + 1)] for _ in range(m + 2)]
    for votes in product((0, 1), repeat=N):
        i = min(sum(votes), N - sum(votes))
        k = sum(votes[:n])
        j = min(k, n - k)
        winner = int(k > m)
        y, z = (int(v != winner) for v in votes[n:])
        counts[i][j][2*y + z] += 1
        changed = (sum(votes) > m + 1) != bool(winner)
        check(changed == (j == m and y*z == 1), (n, votes, 'flip'))
        check(parity(m, i) == (max(y, z) if j == m
                               else parity(m, j) ^ (y != z)), (n, votes, 'parity'))
    for i, rows in enumerate(counts):
        pi = tuple(int(k == i) for k in range(m + 2))
        actual = tuple(tuple(F(v, 2*comb(N, i)) for v in row) for row in rows)
        check(ordered(n, pi) == actual, (n, i, 'enumeration'))
    return 2**N


def invert(q):
    """Return intercepts, slopes for pi as a function of U, and sharp U interval.

    The input is the vector of exact minority-count probabilities, ordered
    from unanimous to closest. Infeasible histograms raise ValueError.
    """
    q = tuple(map(F, q))
    if not q or sum(q) != 1 or min(q) < 0:
        raise ValueError('expected a nonnegative normalized histogram')
    m, n = len(q) - 1, 2*len(q) - 1
    N = n + 2
    h = [F(0)] * (m + 2)
    h[m] = q[m] / comb(n, m)
    for j in reversed(range(m)):
        h[j] = q[j] / comb(n, j) - 2*h[j + 1] - h[j + 2]
    a = tuple(comb(N, i) * v for i, v in enumerate(h))
    b = tuple((-1)**(m + 1 - i) * F((N - 2*i) * comb(N, i), comb(n, m))
              for i in range(m + 2))
    lo = max(-x/y for x, y in zip(a, b) if y > 0)
    hi = min(-x/y for x, y in zip(a, b) if y < 0)
    if lo > hi:
        raise ValueError('histogram is incompatible with exchangeability')
    return a, b, lo, hi


def simulated(n, j, p):
    """Generate the full law of displayed votes using only a close source row."""
    m = n // 2
    close = (1 - p, p/3, p/3, p/3)
    if j == m:
        return close
    d = n - 2*j
    e = parity(m, j)
    r0, r1 = (F(1, 2) - F(int(t == e), d) for t in (0, 1))
    channel = r0, (3*r1 - r0)/2
    check(0 <= min(channel) <= max(channel) <= 1, (n, j, 'first vote'))
    row = [F(0)] * 4
    for s, mass in enumerate(close):
        y, z = divmod(s, 2)
        E = max(y, z)
        for shown in (0, 1):
            second = shown if E == e else 1 - shown
            weight = channel[y] if shown else 1 - channel[y]
            row[2*shown + second] += weight * mass
    return tuple(row)


def check_family(n):
    m, N = n // 2, n + 2
    D = N * comb(n, m)
    qstar = tuple(F(2 * comb(n, j) * (n - 2*j), D) for j in range(m)) + (F(3, N),)
    check(sum(qstar) == 1, (n, 'hard histogram'))
    for p in map(F, (0, F(2, 7), F(1, 2), 1)):
        pi = hard(n, p)
        rows = ordered(n, pi)
        check(min(pi) >= 0 and sum(pi) == 1, (n, p, 'normalization'))
        check(rows[m][3] == p/N, (n, p, 'global flip'))
        for j, row in enumerate(rows):
            check(sum(row) == qstar[j], (n, j, p, 'qstar'))
            check(row == tuple(qstar[j]*v for v in simulated(n, j, p)),
                  (n, j, p, 'two-stage channel'))
    check(invert(qstar)[2:] == (0, F(1, N)), (n, 'sharp width'))


def check_population(n, pi):
    """Test the inverse, endpoint decomposition and parity estimator."""
    m, N = n // 2, n + 2
    rows = ordered(n, pi)
    U = rows[m][3]
    q = tuple(map(sum, rows))
    a, b, lo, hi = invert(q)
    check(0 <= lo <= U <= hi <= q[m]/3, (n, 'range'))
    alpha = N * (hi - lo)
    check(0 <= alpha <= 1, (n, 'width'))
    ends = [tuple(x + y*t for x, y in zip(a, b)) for t in (lo, hi)]
    for v in ends:
        check(min(v) == 0 and sum(v) == 1, (n, 'end'))
        check(tuple(map(sum, ordered(n, v))) == q, (n, 'margins'))
    residue = tuple(map(min, *ends))
    check(sum(residue) == 1 - alpha, (n, 'common mass'))
    p = (U - lo) / (hi - lo) if hi > lo else F(0)
    check(pi == tuple(r + alpha*t for r, t in zip(residue, hard(n, p))),
          (n, 'decomposition'))
    c = sum(v for i, v in enumerate(a) if parity(m, i))
    P = sum(v for i, v in enumerate(pi) if parity(m, i))
    check(P == c + N*U, (n, 'parity identity'))
    star = tuple(map(sum, ordered(n, hard(n, F(0)))))
    slopes = ordered(n, b)
    for j in range(m + 1):
        cells = (1, 2, 3) if j == m else ((0, 3) if parity(m, j) else (1, 2))
        delta = sum(slopes[j][k] for k in cells)
        check(delta == N * star[j], (n, j, 'parity slope'))


def run():
    strings = sum(count_strings(n) for n in range(1, 14, 2))
    counts = 0
    sizes = (*range(1, 32, 2), 51, 101)
    for n in sizes:
        m = n // 2
        check_family(n)
        populations = [hard(n, F(1, 3))]
        for seed in (1, 3, 5, 11):
            w = [((i + 1)**3 + seed*i + 2*seed) % 29 + 1 for i in range(m + 2)]
            populations.append(tuple(F(v, sum(w)) for v in w))
        if n <= 15:
            populations.extend(tuple(F(i == k) for i in range(m + 2))
                               for k in range(m + 2))
        for pi in populations:
            check_population(n, pi)
            counts += 1
    check(hard(5, F(1, 3)) == tuple(map(F, (F(1, 15), F(1, 6), F(3, 5), F(1, 6)))),
          'seven-vote special case')
    print('Verified', strings, 'labelled strings,', len(sizes),
          'odd panel sizes and', counts, 'population inversions with exact arithmetic.')


if __name__ == '__main__':
    run()
