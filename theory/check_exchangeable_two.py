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


def conditional_matrix(joint, s):
    x, y, w = s = list(map(F, s))
    g = [[dot(row, s) for row in block] for block in joint]
    check([[21*z for z in row] for row in g] ==
          [[21*x, 15*y, 10*w, 0], [0, 6*x, 10*y, 12*w], [0, 0, x, 3*y+6*w]],
          ('joint masses', s))
    return g


def verify_rule(joint, q, s):
    """Compare two indistinguishable populations and a matching linear map."""
    x, y, w = s = list(map(F, s))
    g = conditional_matrix(joint, s)
    W = x+3*y+3*w
    v = [-1, 5, -9, 5]
    T = [7*z for z in multiply(g, v)]
    check(T == [-7*x+25*y-30*w, 10*x-30*y+20*w, -3*x+5*y+10*w], 'kernel image')
    r = max(map(abs, T))/(20*W)
    plus = [F(max(0, z), 10) for z in v]
    minus = [F(max(0, -z), 10) for z in v]
    d = multiply(zip(*q), s)
    check(dot(d, plus) == dot(d, minus) == W/7, 'shared coverage')
    check(sum(abs(a-b) for a, b in zip(multiply(g, plus), multiply(g, minus))) ==
          4*W*r/7, 'lower bound from opposite priors')

    b = [di if vi>0 else -di for vi, di in zip(v, d)]
    adjusted = [[z-ti*bj/(20*W) for z, bj in zip(row, b)] for ti, row in zip(T, g)]
    check(not any(multiply(adjusted, v)), 'adjusted image')
    # Solve the full overdetermined equation C Q = adjusted.
    augmented = [list(col) for col in zip(*q, *adjusted)]
    rows, pivots = reduce_rows(augmented)
    check(pivots == [0, 1, 2], 'unique solution')
    C = list(zip(*(row[3:] for row in rows)))
    for i, hist in enumerate(zip(*q)):
        predicted = multiply(C, hist)
        check(predicted == [row[i] for row in adjusted], 'decoder interpolation')
        check(sum(predicted) == d[i], 'mass conservation')
        check(sum(abs(f-row[i]) for f,row in zip(predicted,g)) == 2*r*d[i],
              'upper bound at finite-population vertex')
    return r


def policies(L):
    """Extremal policies at the scaled radius L=20 epsilon."""
    left = (16-L)/(40-15*L)
    right = min(F(1), (160+9*L)/(400-165*L))
    check(0 <= left <= right <= 1, 'interval of feasible policies')
    return [(F(1), y, ((3+L)+(3*L-5)*y)/(10-3*L)) for y in (left,right)]


def vertices(q, joint, L):
    """All 3D vertices, independently imposing the two-prior TV constraint."""
    from itertools import combinations
    eye = [[int(i==j) for i in range(3)] for j in range(3)]
    planes = [(a,1) for a in eye] + [([-x for x in a],0) for a in eye]
    pos, neg = [F(0),F(1,2),F(0),F(1,2)], [F(1,10),F(0),F(9,10),F(0)]
    common = multiply(q, pos)
    check(common == multiply(q, neg), 'shared histogram')
    for block in joint:
        diff = [dot(col, pos)-dot(col, neg) for col in zip(*block)]
        for sign in (1,-1):
            # For three categories TV is the largest component difference.
            # Require TV <= twice the budget between these two populations.
            planes.append(([sign*z-L*u/10 for z,u in zip(diff,common)], 0))
    result = set()
    for selected in combinations(planes, 3):
        rows, pivots = reduce_rows([list(a)+[b] for a,b in selected])
        if pivots != [0,1,2]:
            continue
        s = tuple(r[-1] for r in rows)
        if all(dot(a,s) <= b for a,b in planes):
            result.add(s)
    return result


def verify_coverage(joint, q):
    # A linear objective at each fixed population is maximized at a vertex.
    # Maximizing coverage for column 3 also bounds the worst-population optimum.
    budgets = {F(i,21) for i in range(37)} | {F(40,29), F(4,3), F(5,3)}
    # Include neighbors of both internal breakpoints.
    for z in [F(40,29), F(4,3)]:
        budgets.update([z-F(1,10000), z+F(1,10000)])
    populations = list(zip(*q))
    for i in range(1,12):
        populations.append(multiply(q,[F(0),F(i,12),F(0),F(12-i,12)]))
    count = 0
    for L in sorted(budgets):
        points = vertices(q, joint, L)
        count += len(points)
        left, right = policies(L)
        for s in [left, right]:
            check(s in points, ('endpoint missing', L, s))
            check(verify_rule(joint,q,s) == L/20, 'attain budget')
        candidate = left if L<F(4,3) else right
        cov = multiply(zip(*q),candidate)
        check(min(cov) == cov[3] == max(dot(populations[3],s) for s in points),
              ('worst coverage', L))
        for hist in populations:
            chosen = right if (10-3*L)*hist[1] >= (5-3*L)*hist[2] else left
            check(dot(hist,chosen) == max(dot(hist,s) for s in points),
                  ('pointwise coverage', L, hist))
    return len(budgets), count, len(populations)


def seven_people():
    # Independently count all labelled ballot strings. The denominator is
    # the size of a fixed-total class, not the number of possible pairs.
    q = [[F(0)]*4 for _ in range(3)]
    g = [[F(0)]*4 for _ in range(3)]
    joint = [[[F(0)]*3 for _ in range(4)] for _ in range(3)]
    for ballots in product([0, 1], repeat=7):
        total = sum(ballots)
        t = min(total, 7-total)
        panel = sum(ballots[:5])
        h = sum(v != (panel >= 3) for v in ballots[5:])
        weight = F(1, 2*comb(7, t))
        q[min(panel, 5-panel)][t] += weight
        g[h][t] += weight
        joint[h][t][min(panel, 5-panel)] += weight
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
    check(verify_rule(joint, q, (1,1,1)) == upper, 'full release')
    check(verify_rule(joint, q, (1,1,F(2,5))) == F(3,26), 'one hidden')
    check(verify_rule(joint, q, (1,F(2,5),F(1,10))) == 0, 'two hidden')
    count = 0
    for s in product([F(i,5) for i in range(6)], repeat=3):
        if any(s):
            verify_rule(joint, q, s)
            count += 1
    budgets, points, populations = verify_coverage(joint, q)
    print(f'Checked lower and upper TV certificates for {count} nonzero grid policies.')
    print(f'Checked {budgets} rational budgets, {points} LP vertices and '
          f'{populations} populations per budget.')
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
