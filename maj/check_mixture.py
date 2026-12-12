"""Independent tests for random-rule estimation and cost certificates.

python3 -B maj/check_mixture.py
python3 -B maj/check_mixture.py --results results/maj --data data/maj

The default only needs small synthetic panels. The optional run checks stored
frontiers. Supplying --data also re-evaluates the fitted designs using the
raw NPZ archives, without refitting them or selecting any new designs.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
import json
from math import isclose, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from check_small import score_all, stop
from combined import audit, collapse, count
from mixture import Data, FLOOR, OLD, evaluate, extract, fit, online


def require(ok, *args):
    if not ok:
        raise ArithmeticError(args)


def near(x, y, tag, eps=2e-10):
    require(isclose(float(x), float(y), rel_tol=eps, abs_tol=eps), tag, x, y)


class Stream:
    """Force a policy arm and audit coin, checking all selection probabilities."""
    def __init__(self, order, probs, index, audited):
        self.order, self.probs = order, probs
        self.index, self.audited = index, audited
        self.paid = self.choices = self.coins = 0

    def read(self):
        self.paid += 1
        return self.order[self.paid-1]

    def choice(self, n, p):
        self.choices += 1
        require(n == len(p) == len(self.probs) and self.choices == 1, 'arm')
        require(tuple(map(F, p)) == self.probs, 'arm weights', p, self.probs)
        return self.index

    def random(self):
        self.coins += 1
        require(self.coins == 1, 'repeated audit')
        return 0. if self.audited else .999999


# Deliberately repeat one rule at two different rates. All probabilities
# are exactly representable as binary floating-point numbers.
ARMS = (('f2r', F(1, 8), F(1, 2)), ('asc80', F(1, 8), F(1, 4)),
        ('four', F(1, 8), F(1, 8)), ('veto2', F(1, 8), F(1, 4)),
        ('veto3', F(1, 4), F(1, 8)), ('f2r', F(1, 4), F(1, 4)))
RULES = tuple(dict.fromkeys(k for k, _, _ in ARMS))


def panels():
    # Includes a tied panel with mixed grades, all-invalid slots, pure
    # completion, guaranteed hits, a wrong early vote, and unequal slot costs.
    a, b, c, missing = (0, 1, 3), (1, 0, 8), (0, 0, 17), (-1, 0, 1)
    return ((a,)*4 + (b,)*3, (a, a, c, b, b, b, missing),
            (a, a, c, c, c, missing, missing), (missing,)*7,
            (a,)*7, (a,)*4 + (b, b, missing))


def exhaustive(slots):
    k = len(slots)
    groups, grades, costs = zip(*slots)
    y, full = score_all(groups, grades), sum(costs)
    orders = sorted(set(permutations(slots)))
    P = len(orders)

    def prefix(rule, order):
        n, first = stop(rule, tuple(t[0] for t in order))
        return n, F(order[first][1])-y if first is not None else F(0)

    # Every distinct order has equal multiplicity. This part uses the separate
    # direct polynomial-integration oracle from check_small, not score.panel.
    e, b, R, c, calls = {}, {}, {}, {}, {}
    for name in RULES:
        hits = [prefix(name, o) for o in orders]
        e[name] = F(sum(n < k for n, _ in hits), P)
        b[name] = sum(d for _, d in hits)/P
        R[name] = sum(d*d for _, d in hits)/P
        c[name] = F(sum(sum(t[2] for t in o[:n]) for o, (n, _) in zip(orders, hits)), P)
        calls[name] = F(sum(n for n, _ in hits), P)
    def arr(x):
        return np.array([[float(x[j]) for j in RULES]])
    data = Data(*(arr(x) for x in (e, b, R, c)), np.array([float(full)]),
                np.array([float(y)]), RULES)
    x = {j: sum(w*(1-r) for l, w, r in ARMS if l == j) for j in RULES}
    a = sum(w*r for _, w, r in ARMS)
    def weighted(v):
        return sum(x[j]*v[j] for j in RULES)
    q = 1-weighted(e)
    target_calls = weighted(calls)+a*k
    target_cost = weighted(c)+a*full
    table = [dict(rule=j, weight=float(w), audit=float(r)) for j, w, r in ARMS]
    controls = {name: dict(method=name, mix=table) for name in ('ipw', 'independent')}
    spec = collapse(data, table)
    require(spec['weights'] == x and spec['full'] == a, 'arm collapse')
    methods = dict(**controls, pooled=spec, audit_only=spec)
    totals = {m: [F(0)]*4 for m in methods}
    tested = outside = 0

    for order in orders:
        # Actual online calls for both coin outcomes of every arm.
        # Independently compute the admissible observation count and score.
        for name, design in methods.items():
            pooled = name in ('pooled', 'audit_only')
            probs = tuple(x.values())+(a,) if pooled else tuple(w for _, w, _ in ARMS)
            for index, mass in enumerate(probs):
                if pooled:
                    choices = [(index == len(x), mass)]
                    rule = RULES[index] if index < len(x) else None
                else:
                    rule, w, r = ARMS[index]
                    choices = [(False, w*(1-r)), (True, w*r)]
                for audited, probability in choices:
                    n, d = prefix(rule, order) if rule else (k, F(0))
                    paid = k if audited else n
                    if paid < k:
                        delta = d
                    elif name == 'pooled':
                        delta = -weighted(b)/q
                    elif not audited:
                        delta = F(0)
                    elif name == 'audit_only':
                        delta = -weighted(b)/a
                    else:
                        delta = -(1-r)*(d if name == 'ipw' else b[rule])/r
                    fees = sum(t[2] for t in order[:paid])
                    if name != 'audit_only':
                        rng = Stream(order, probs, index, audited)
                        val, used, tokens = online(k, rng.read, rng, design)
                        require(used == rng.paid == paid and tokens == fees, 'payments', name)
                        require(rng.choices == 1, 'unselected arm')
                        near(val, y+delta, 'live value '+name)
                        tested += 1
                        outside += int(y+delta < 0 or y+delta > 1)
                    for j, value in enumerate((delta, delta**2, paid, fees)):
                        totals[name][j] += probability*value/P

    v = {}
    for name, (bias, mse, n, t) in totals.items():
        require((bias, n, t) == (0, target_calls, target_cost), 'means', name)
        actual = count(data, spec) if name == 'audit_only' else evaluate(data, methods[name])
        near(actual['per_item_mse'], mse, name)
        near(actual['cost_pct'], 100*t/full, name)
        v[name] = mse
    # The three variances removed by conditioning on successively less
    # information at completion. Compare as fractions, including equalities.
    diffs = (
        sum(w*(1-r)**2*(R[j]-b[j]**2)/r for j, w, r in ARMS),
        sum(w*r*((1-r)*b[j]/r-weighted(b)/a)**2 for j, w, r in ARMS),
        weighted(b)**2*(q-a)/(a*q))
    require(min(diffs) >= 0, 'variance ordering')
    require((v['ipw']-v['independent'], v['independent']-v['audit_only'],
             v['audit_only']-v['pooled']) == diffs, 'conditioning gains')
    # Also test the boundary design that pays for every slot.
    rng = Stream(orders[0], (F(1),), 0, False)
    val, paid, fees = online(k, rng.read, rng, dict(method='pooled', weights={}, full=1.))
    near(val, y, 'full score')
    require((paid, fees) == (k, full), 'full payments')
    return data, tested+1, outside, diffs


def entrywise_dual(data, design):
    """Independent bound via a single supporting plane and all its LP vertices."""
    x = np.array([design['weights'].get(k, 0.) for k in data.names])
    cap = 1-FLOOR
    require(min(x) >= 0 and x.sum() <= cap+1e-10, 'simplex')
    near(x.sum()+design['full'], 1., 'sum')
    q = 1-data.e@x
    z = (data.b@x)/q
    risk = np.mean(data.R@x + q*z*z)
    grad = np.mean(data.R+2*z[:, None]*data.b+z[:, None]**2*data.e, axis=0)
    rhs = (design['limit']-risk+grad@x)/cap
    g = np.r_[grad, 0.]
    s = np.r_[data.savings(), 0.]
    candidates = []
    for i, gi in enumerate(g):
        if gi <= rhs:
            candidates.append(s[i])
            for j, gj in enumerate(g):
                if gj > rhs:
                    candidates.append(s[i]+(s[j]-s[i])*(rhs-gi)/(gj-gi))
    gap = 100*(max(candidates)*cap-data.savings()@x)
    near(gap, design['cost_gap_pp'], 'tangent LP', 2e-7)


def arm_dual(s, R, H, schedule, risk_limit, cost, floor):
    """Derive a supporting price from a returned interior audit rate.

    Then minimize each arm numerically over its entire rate interval, without
    relying on the optimizer's bisection or the arm chosen by that solver.
    """
    price = 0.
    for arm in schedule:
        j, r = arm['rule'], arm['audit']
        if floor < r < 1-1e-10:
            slope = H[j]/r**2 + R[j]-H[j]
            if slope > 0:
                price = s[j]/slope
                break
    def dual(j):
        def objective(r):
            v = (1-r)*(R[j]+(1-r)*H[j]/r)
            return 1-(1-r)*s[j]+price*(v-risk_limit)
        answer = minimize_scalar(objective, method='bounded', bounds=(floor, 1.),
                                 options={'xatol':1e-13})
        return min(answer.fun, objective(1.), objective(floor))
    bound = min(dual(j) for j in s)
    near(bound, cost, 'audit dual', 3e-8)


def verify_design(d, fitted):
    result = evaluate(d, fitted)
    require(result['per_item_mse'] <= fitted['limit'] + 1e-9, 'calibration limit')
    for key, value in result.items():
        near(value, fitted['calibration'][key], 'calibration '+key)
    if fitted['method'] == 'pooled':
        entrywise_dual(d, fitted)
        return
    near(sum(a['weight'] for a in fitted['mix']), 1., 'mix sum')
    names = d.names
    R = dict(zip(names, d.R.mean(0)))
    H = R if fitted['method'] == 'ipw' else dict(zip(names, (d.b**2).mean(0)))
    arm_dual(dict(zip(names, d.savings())), R, H, fitted['mix'],
             fitted['limit'], result['cost_pct']/100, FLOOR)


def stored_frontiers(directory):
    scores = json.loads((directory/'scores.json').read_text())
    results = json.loads((directory/'frontier.json').read_text())
    checked = 0
    for key, record in results.items():
        for label, limits in record.items():
            if label == 'veto3':
                continue
            method, menu = label.split('_')
            s, R, H = {}, {}, {}
            for j, row in scores[key]['rules'].items():
                if menu == 'existing' and j not in OLD:
                    continue
                # Reconstruct coefficients from a different rate than frontier.py.
                b = row['audits']['0.25']
                s[j] = 1-row['raw']['cost_pct']/100
                R[j] = b['ipw']['rmse_pp']**2/3
                H[j] = R[j] if method == 'ipw' else (b[method]['rmse_pp']**2-.75*R[j])/2.25
            for criterion, output in limits.items():
                limit = .25 if criterion == 'at_half' else record['veto3']['rmse_pp']**2
                v = cost = 0.
                near(sum(a['weight'] for a in output['mix']), 1., 'frontier sum', 2e-8)
                for a in output['mix']:
                    j, w, r = a['rule'], a['weight'], a['audit']
                    require(0 < r <= 1 and w > 0, 'frontier rates')
                    v += w*(1-r)*(R[j]+(1-r)*H[j]/r)
                    cost += w*(1-(1-r)*s[j])
                require(v <= limit+1e-7, 'frontier feasibility')
                near(output['cost_pct']/100, cost, 'frontier cost', 2e-8)
                arm_dual(s, R, H, output['mix'], limit, cost, 1.e-12)
                checked += 1
    print('Checked', checked, 'archived cost frontiers.')


def fitted_records(directory, data):
    report = json.loads((directory/'transfer.json').read_text())
    raw = (directory/'frozen.json').read_bytes()
    require(sha256(raw).hexdigest() == report['frozen_sha256'], 'frozen digest')
    frozen = json.loads(raw)
    combined = json.loads((directory/'combined.json').read_text())
    checked = 0
    for source, summary in report['sources'].items():
        d = extract(data, source)
        for key, entry in summary['frontier'].items():
            views = d.subset(OLD) if key.endswith('existing') else d
            for spec in entry.values():
                verify_design(views, spec)
                checked += 1
            verify_design(audit(views), combined['frontier'][source][key]['audit_only'])
            checked += 1
        if source == 'gsm':
            calibration_tokens = d.t.sum()
            for spec in frozen['design'].values():
                verify_design(d, spec)
                checked += 1
            verify_design(audit(d), combined['transfer']['audit_only_calibration'])
            checked += 1
        if source == 'gsm_new':
            require(len(d) == frozen['n'], 'held-out sample size')
            for method, spec in frozen['design'].items():
                metrics = evaluate(d, spec)
                for key, x in metrics.items():
                    near(x, report['transfer'][method][key], 'transfer '+key)
                fraction = (100*calibration_tokens+d.t.sum()*metrics['cost_pct'])/(calibration_tokens+d.t.sum())
                near(fraction, report['transfer'][method]['total_cost_pct'], 'all tokens')
    print('Checked', checked, 'calibration certificates and frozen transfer costs.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path)
    parser.add_argument('--data', type=Path)
    args = parser.parse_args()
    cases = [exhaustive(x) for x in panels()]
    data = Data(*(np.concatenate([getattr(z[0], key) for z in cases]) for key in
                  ('e', 'b', 'R', 'c', 't', 'y')), RULES)
    require(all(any(c[3][i] > 0 for c in cases) for i in range(3)), 'strict gains')
    outside = sum(c[2] for c in cases)
    require(outside > 0, 'unbounded scores')
    for method in ('pooled', 'ipw', 'independent', 'audit_only'):
        d = audit(data) if method == 'audit_only' else data
        verify_design(d, fit(d, .03, 'pooled' if method == 'audit_only' else method))
    print('Checked', sum(c[1] for c in cases), 'live calls,', outside,
          'outside [0,1], exact gains, and four synthetic dual bounds.')
    if args.results:
        stored_frontiers(args.results)
        if args.data:
            fitted_records(args.results, args.data)


if __name__ == '__main__':
    main()
