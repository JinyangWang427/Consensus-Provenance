"""Exact finite-exchangeability certificates for panel forecasts.

Run python3 -B theory/check_exchangeable_two.py to verify the appendix.
No input data or third-party packages are required. No files are written.
"""
from fractions import Fraction as F
from itertools import product
from math import comb


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def reduce_rows(rows):
    """Unique reduced nonzero rows of a rational matrix and their pivots."""
    a = [list(map(F, row)) for row in rows if any(row)]
    pivots = []
    for j in range(len(a[0]) if a else 0):
        i = len(pivots)
        pivot = next((k for k in range(i, len(a)) if a[k][j]), None)
        if pivot is None:
            continue
        a[i], a[pivot] = a[pivot], a[i]
        a[i] = [v/a[i][j] for v in a[i]]
        for k, row in enumerate(a):
            if k != i and row[j]:
                a[k] = [u-row[j]*v for u, v in zip(row, a[i])]
        pivots.append(j)
    return a[:len(pivots)], pivots


def kernel(rows):
    basis, pivots = reduce_rows(rows)
    for j in range(len(rows[0])):
        if j not in pivots:
            v = [F(0)] * len(rows[0])
            v[j] = F(1)
            for row, i in zip(basis, pivots):
                v[i] = -row[j]
            yield v


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def multiply(a, x):
    return [dot(row, x) for row in a]


def seven_people():
    # Independently count all labelled ballot strings. The denominator is
    # the size of a fixed-total class, not the number of possible pairs.
    q = [[F(0)]*4 for _ in range(3)]
    g = [[F(0)]*4 for _ in range(3)]
    for ballots in product([0, 1], repeat=7):
        total = sum(ballots)
        t = min(total, 7-total)
        panel = sum(ballots[:5])
        h = sum(v != (panel >= 3) for v in ballots[5:])
        weight = F(1, 2*comb(7, t))
        q[min(panel, 5-panel)][t] += weight
        g[h][t] += weight
    check([[21*x for x in row] for row in q] ==
          [[21, 6, 1, 0], [0, 15, 10, 3], [0, 0, 10, 18]], 'Q')
    check([[21*x for x in row] for row in g] ==
          [[21, 15, 10, 0], [0, 6, 10, 12], [0, 0, 1, 9]], 'G')
    check(dot([1, F(2, 5), F(1, 10)], [row[3] for row in q]) == F(1, 7),
          'coverage at three minority votes')
    v = [-1, 5, -9, 5]
    check(len(list(kernel(q))) == 1 and not any(multiply(q, v)), 'kernel')
    image = multiply(g, v)
    check(image == [F(-12, 7), 0, F(12, 7)], 'Gv')
    mass = sum(abs(x) for x in v)//2
    plus = [F(max(0, x), mass) for x in v]
    minus = [F(max(0, -x), mass) for x in v]
    check(sum(plus) == sum(minus) == 1, 'normalization')
    check(multiply(q, plus) == multiply(q, minus) ==
          [F(1, 7), F(3, 7), F(3, 7)], 'common q')
    lower = sum(abs(x-y) for x, y in zip(multiply(g, plus), multiply(g, minus)))/4
    upper = sum(map(abs, image))/(4*mass)
    check(upper == lower == F(3, 35), 'TV radius')
    return upper


def verify_depth(n, d):
    # At fixed total k, count the events J=j and H_d=h jointly.
    # Keep the two orientations separate, even when the total is tied.
    m = n//2
    N = n+d
    joint = [[[F(0)]*(N+1) for _ in range(m+1)] for _ in range(d+1)]
    for k in range(N+1):
        for b in range(max(k-d, 0), min(k, n)+1):
            j = min(b, n-b)
            h = k-b if b <= m else d-k+b
            joint[h][j][k] += F(comb(n, b)*comb(d, k-b), comb(N, k))
    q = [[sum(block[j][k] for block in joint) for k in range(N+1)]
         for j in range(m+1)]
    check(all(sum(col) == 1 for col in zip(*q)), (n, d, 'normalization'))
    # Equal margins impose Qv=0. Each future mass must annihilate every
    # such v, a homogeneous linear restriction on the release probabilities.
    finite = [[dot(row, v) for row in block] for v in kernel(q) for block in joint]
    # Independently expand F(p). Require the top d coefficients to vanish.
    degree = [[(-1)**(j+n-k)*comb(n, j)*comb(j, n-k) for j in range(m+1)]
              for k in range(n-d+1, n+1)]
    check(reduce_rows(finite) == reduce_rows(degree), (n, d, 'constraint spaces'))
    check(len(reduce_rows(finite)[1]) == d, (n, d, 'rank'))
    if d == m:
        release = [F(comb(m, j), comb(n, j)) for j in range(m+1)]
        check(not any(multiply(finite, release)), (n, d, 'maximal release'))
        for h, block in enumerate(joint):
            check(multiply(zip(*block), release) == [release[h]*x for x in q[h]],
                  (n, h, 'retained margin law'))


if __name__ == '__main__':
    radius = seven_people()
    sizes = [(n, d) for n in range(3, 18, 2) for d in range(1, n//2+2)]
    for size in sizes:
        verify_depth(*size)
    print(f'Finite exchangeability verified for {len(sizes)} panel sizes and horizons.')
    print(f'Five source and two future votes, full release TV radius = {radius}.')
