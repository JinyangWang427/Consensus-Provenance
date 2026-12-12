"""Rational checks for audit_dominance.md. Run python3 -B theory/audit_dominance.py.

Independent of all other project code. Uses no input files and writes nothing.
A one denotes an objection to the original five-vote winner. Ordered pair
probabilities are always in the order 00, 01, 10, 11.
"""
from fractions import Fraction as F
from itertools import product
from math import comb


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def labelled(n, d):
    """Enumerate labelled ballots separately for every fixed total of yes votes."""
    rows = [[[0] * (2**d) for _ in range(n//2+1)] for _ in range(n+d+1)]
    for votes in product((0, 1), repeat=n+d):
        k = sum(votes[:n])
        code = 0
        for vote in votes[n:]:
            code = 2*code + (vote != (k > n//2))
        rows[sum(votes)][min(k, n-k)][code] += 1
    for i, table in enumerate(rows):
        check(sum(map(sum, table)) == comb(n+d, i), ('count', n, d, i))
        check(table == rows[-1-i], ('orientation', n, d, i))
    return rows


def response(q, first):
    """Probabilities of simulated objections for each margin given the close ballot."""
    out = [F(0)] * len(q)
    out[-1] = F(first)
    n = 2*len(q)-1
    for j in reversed(range(len(q)-1)):
        out[j] = (j+1)*q[j+1]/((n-j)*q[j]) * (1-out[j+1])
    return out


def check_single():
    count = 0
    for n in range(3, 14, 2):
        m = n//2
        counts = labelled(n, 1)
        for table in counts:
            for j in range(m):
                check((n-j)*table[j][1] == (j+1)*table[j+1][0],
                      ('adjacent counts', n, j))
        for numerator in range(1, 16):
            p = F(numerator, 16)
            weights = [p**i * (1-p)**(n+1-i) for i in range(n+2)]
            q = [sum(w*sum(t[j]) for t, w in zip(counts, weights)) for j in range(m+1)]
            r = [sum(w*t[j][1] for t, w in zip(counts, weights)) for j in range(m+1)]
            check(sum(q) == 1, ('margins', n, p))
            a, b = response(q, 0), response(q, 1)
            theta = r[m]/q[m]
            for j in range(m+1):
                if j < m:
                    check(q[j]/comb(n,j) >= q[j+1]/comb(n,j+1), ('iid shape', n, j))
                check(0 <= a[j] <= 1 and 0 <= b[j] <= 1, ('channel', n, j))
                check(q[j]*((1-theta)*a[j]+theta*b[j]) == r[j], ('simulation', n, j))
            count += 1
    return count


def algebra(q, u):
    """Joint masses by J and H, with u the joint mass of J=2 and Y=1."""
    x, y, z = q
    return ((x-2*y/5+3*z/10-7*u/20, 2*(y-z)/5+u/2, z/10-3*u/20),
            (y-z+5*u/4, z-3*u/2, u/4),
            (z-3*u/2, u, u/2))


def seven_classes():
    """Check the affine law on all eight totals, using only labelled enumeration."""
    tables = []
    for i, counts in enumerate(labelled(5, 2)):
        ordered = [tuple(F(v, comb(7, i)) for v in row) for row in counts]
        check(all(row[1] == row[2] for row in ordered), ('pair symmetry', i))
        q = tuple(map(sum, ordered))
        u = sum(ordered[2][2:])
        folded = tuple((a, b+c, d) for a, b, c, d in ordered)
        check(folded == algebra(q, u), ('affine law', i))
        check(sum(r[1] for r in folded) == (2*q[1]+3*q[2])/5, ('split', i))
        check(sum(r[2] for r in folded) == q[2]/10+3*u/5, ('joint', i))
        tables.append(ordered)
    return tables[:4]


def ordered_laws(tables, q, theta):
    """Reconstruct a seven-vote mixture, then count outcomes via labelled tables."""
    x, y, z = q
    u = z*theta
    pi = (x-2*y/5+3*z/10-7*u/20, 7*(y-z)/5+7*u/4,
          21*z/10-63*u/20, 7*u/4)
    check(min(pi) >= 0 and sum(pi) == 1, ('infeasible', q, theta, pi))
    out = []
    for j in range(3):
        row = tuple(sum(w*t[j][k] for w, t in zip(pi, tables))/q[j] for k in range(4))
        check(sum(row) == 1 and min(row) >= 0, ('ordered row', j, q, theta))
        out.append(row)
    check(sum(out[2][2:]) == theta, ('close parameter', q, theta))
    return out


def observation(row, mask):
    """Return transcript masses and expected cost. mask[y] requests a second vote."""
    cost, masses = F(1), []
    for y, follow in enumerate(mask):
        pair = row[2*y:2*y+2]
        masses.extend(pair if follow else [sum(pair)])
        if follow:
            cost += sum(pair)
    return tuple(masses), cost


def coupling(q, close, ends, j, mask):
    """Enumerate the simulation, charging an actual vote only on revealed paths."""
    channel = [response(q, y)[j] for y in (0, 1)]
    result, cost = [F(0)]*4, F(0)
    for k, mass in enumerate(close):
        if not mass:
            continue
        first, second = divmod(k, 2)
        p = channel[first]
        check(0 <= p <= 1, ('invalid channel', q, j, first))
        for y, weight in enumerate((1-p, p)):
            if not weight:
                continue
            prob = mass*weight
            paid = 1+int(mask[y] and not first)
            check(paid <= 1+mask[y], ('pathwise cost', j, mask, k, y))
            cost += prob*paid
            if not mask[y]:
                # Only the first answer is visible. The placeholder never enters a decision.
                result[2*y] += prob
                continue
            e = first or second
            branch = ends[e][j][2*y:2*y+2]
            check(sum(branch) > 0, ('null conditioning event', e, j, y))
            for z in (0, 1):
                result[2*y+z] += prob*branch[z]/sum(branch)
    return observation(result, mask)[0], cost


def efficiency(row, low, high, mask):
    """Expected Fisher information divided by expected votes, via endpoint slopes."""
    p, cost = observation(row, mask)
    a, _ = observation(low, mask)
    b, _ = observation(high, mask)
    info = F(0)
    for v, x, y in zip(p, a, b):
        slope = 3*(y-x)/2
        if v:
            info += slope*slope/v
        else:
            check(slope == 0, 'moving support at interior parameter')
    return info/cost


def eligible_shapes():
    """Include equality on both faces and strictly interior shapes."""
    for denominator in (7, 11, 15):
        for x in range(1, denominator-1):
            for y in range(1, denominator-x):
                z = denominator-x-y
                q = tuple(F(w, denominator) for w in (x, y, z))
                single_ok = 2*y >= z and 5*x >= y
                pair_ok = y >= z and 15*x >= 6*y-z
                single_bounds = [v for k in (0, 1) for v in response(q, k)]
                check(single_ok == (min(single_bounds) >= 0 and max(single_bounds) <= 1),
                      ('single criterion', q))
                nonnegative = all(min(r) >= 0 for t in (F(0), F(2,3))
                                  for r in algebra(q, t*q[2]))
                check(pair_ok == nonnegative, ('pair criterion', q))
                if pair_ok:
                    yield q


def verify_couplings(tables):
    designs = checks = 0
    for q in eligible_shapes():
        ends = [ordered_laws(tables, q, t) for t in (F(0), F(2,3))]
        for theta in (F(0), F(1,6), F(23,100), F(7,30), F(1,3), F(2,5), F(3,5), F(2,3)):
            rows = ordered_laws(tables, q, theta)
            for j in range(3):
                for mask in product((0, 1), repeat=2):
                    direct, price = observation(rows[j], mask)
                    simulated, paid = coupling(q, rows[2], ends, j, mask)
                    check(direct == simulated and paid <= price,
                          ('coupling', q, theta, j, mask))
                    designs += 1
                    if 0 < theta < F(2,3):
                        one = 1/(theta*(1-theta))
                        either = F(3,2)/(theta*(1-3*theta/2)*(2-theta))
                        rate = efficiency(rows[j], ends[0][j], ends[1][j], mask)
                        check(rate <= max(one, either), ('information bound', q, j, mask))
                        if j == 2 and not mask[1]:
                            check(rate == (either if mask[0] else one), ('attainment', mask))
                        check((either > one) == (3*theta**2-5*theta+1 < 0), 'threshold')
                        checks += 1
    return designs, checks


def verify_failures(tables):
    """Two feasible parameters per example force the affine response channel."""
    for q, points, first, j in [
        ((F(1,5), F(1,5), F(3,5)), (F(3,5), F(2,3)), 0, 1),
        ((F(3,43), F(20,43), F(20,43)), (F(1,14), F(1,7)), 1, 0),
    ]:
        for theta in points:
            ordered_laws(tables, q, theta)
        check(response(q, first)[j] > 1, ('impossible first ballot', q))
    q = (F(1,9), F(4,9), F(4,9))
    for theta in (F(1,7), F(2,7)):
        ordered_laws(tables, q, theta)
    check(algebra(q, 2*q[2]/3)[0][0]/q[0] == F(-1,3), 'impossible 00')
    # Distinct iid mixing laws with the same q and q_1 < q_2.
    for weights, target in [((5,1,7,19), F(709,1504)), ((3,7,1,21), F(715,1504))]:
        m1, m2, m3 = [sum(F(w,32)*F(i,16)**k for i,w in enumerate(weights, 1))
                      for k in (1,2,3)]
        q = (1-5*m1+5*m2, 5*m1-15*m2, 10*m2)
        check(q == (F(219,1024), F(335,1024), F(470,1024)), 'iid example')
        check(2*m3/m2 == target, 'distinct iid close parameters')
        ordered_laws(tables, q, target)
        check(algebra(q, F(0))[1][0] < 0, 'impossible 00 at J=1')


def verify_stopping(tables):
    """Enumerate two ordered pairs. Budget three starts a new item only with two votes left."""
    q = (F(1,7), F(3,7), F(3,7))
    for t in (F(1,6), F(1,3), F(2,5), F(1,2)):
        row = ordered_laws(tables, q, t)[2]
        mean = F(0)
        for k, l in product(range(4), repeat=2):
            count = 1+int(k >= 2)
            either = int(k != 0)+int(count == 2 and l != 0)
            mean += row[k]*row[l]*F(2*either, 3*count)
        check(mean-t == -t*(2-3*t)/6, 'random denominator bias')


def recursion(theta, maximum, weights=None):
    """Optimize deterministic weights at the design point or evaluate frozen weights."""
    optimize = weights is None
    if optimize:
        weights = [None, None, F(1)]
    v = theta*(F(2,3)-theta)
    variance = [None, theta*(1-theta), v]
    for b in range(3, maximum+1):
        future = theta*variance[b-1]+(1-theta)*variance[b-2]
        if optimize:
            weights.append(future/(future+v))
        a = weights[b]
        variance.append(a*a*v+(1-a)**2*future)
    return weights, variance


def paths(row, weights, b):
    """Enumerate every observed transcript, its probability and terminal estimate."""
    if b == 1:
        for y in (0, 1):
            yield sum(row[2*y:2*y+2]), 1, F(y)
        return
    for probability, paid, either in ((sum(row[2:]),1,1), (row[0],2,0), (row[1],2,1)):
        current = F(2*either,3)
        if b == 2:
            yield probability, paid, current
        else:
            for p, k, value in paths(row, weights, b-paid):
                yield probability*p, paid+k, weights[b]*current+(1-weights[b])*value


def verify_budget(tables):
    """Test both design-point and off-design moments against full transcript sums."""
    q = (F(1,7), F(3,7), F(3,7))
    weights, _ = recursion(F(2,5), 8)
    count = 0
    for t in (F(0), F(1,6), F(1,3), F(2,5), F(1,2), F(2,3)):
        row = ordered_laws(tables, q, t)[2]
        _, variance = recursion(t, 8, weights)
        for b in range(1, 9):
            mass = mean = mse = F(0)
            for p, k, value in paths(row, weights, b):
                check(1 <= k <= b, ('budget exceeded', b, k))
                mass += p
                mean += p*value
                mse += p*(value-t)**2
                count += 1
            check((mass, mean, mse) == (1, t, variance[b]), ('budget moments', b, t))
    return count


if __name__ == '__main__':
    print(f'One-vote simulations verified on {check_single()} iid laws, n = 3 through 13 (odd).')
    tables = seven_classes()
    designs, checks = verify_couplings(tables)
    print(f'All 128 labelled seven-vote strings, {designs} coupling checks, '
          f'{checks} information checks.')
    verify_failures(tables)
    verify_stopping(tables)
    print('Verified both single-vote and both pair obstructions, and the three-vote stopping bias.')
    print(f'Hard budgets 1 through 8, {verify_budget(tables)} path checks with frozen design t = 2/5.')
