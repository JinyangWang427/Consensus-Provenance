"""Finite release prediction for the same batch's realized next ballots.

The design uses neither corpus frequencies nor audit labels. See finite_certificate.py
for separate rational checks at the four tabulated batch sizes.
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import linprog, minimize

from estimation import analytic_rules
from retention_forecast import rule

SIZES = (25, 100, 500, 2000)
POLICIES = {'full': np.ones(3), 'retained': rule(5)[0]}


def population(policy):
    return {'full': analytic_rules(5)['minimax_counts'], 'retained': rule(5)[1]}[policy]


def masses(z, accept):
    """Unnormalized chances of J and of (J, agreement), z=p(1-p)."""
    return ([accept[0]*(1-5*z+5*z**2), accept[1]*(5*z-15*z**2), accept[2]*10*z**2],
            [accept[0]*(1-6*z+9*z**2-2*z**3), accept[1]*(5*z-20*z**2+10*z**3),
             accept[2]*(10*z**2-20*z**3)])


def law(z, policy):
    q, r = [np.stack(a, axis=-1) for a in masses(np.asarray(z), POLICIES[policy])]
    d = q.sum(axis=-1, keepdims=True)
    return q/d, r/d


def scaled_risk(q, r, w, n):
    """N times MSE. Last axis indexes margins, w has one row per method."""
    mu = r.sum(axis=-1, keepdims=True)
    return q @ (w*w).T - 2*r @ w.T + mu + (n-1)*(q @ w.T - mu)**2


def worst(w, n, policy):
    """Maximize N*MSE on the full interval by stationary points and endpoints."""
    q, r = masses(Polynomial([0., .25]), POLICIES[policy])
    d, mu = sum(q), sum(r)
    bias = sum(a*b for a, b in zip(q, w)) - mu
    num = d*(mu + sum(a*b*b - 2*c*b for a, c, b in zip(q, r, w))) + (n-1)*bias**2
    roots = (num.deriv()*d - 2*num*d.deriv()).roots()
    z = np.array([0., .25] + [float(t.real)/4 for t in roots if abs(t.imag)<1e-7 and 0<t.real<1])
    risks = scaled_risk(*law(z, policy), w[None, :], n).ravel()
    i = risks.argmax()
    return float(z[i]), float(risks[i])


def gradient(q, r, w, n):
    return 2*(q*w - r + (n-1)*q*(q @ w - r.sum(axis=1))[:, None])


def lower(q, r, w, n):
    """Find a discrete prior with a small primal-dual gap, then minimize exactly
    for that prior in floating point. Any such prior gives a lower bound.
    """
    values = scaled_risk(q, r, w[None, :], n).ravel()
    constraints = np.vstack([np.ones(len(q)), gradient(q, r, w, n).T])
    lp = linprog(-values, A_eq=constraints, b_eq=[1., 0., 0., 0.],
                 options={'primal_feasibility_tolerance': 1e-9})
    if not lp.success:
        return -np.inf
    lam = np.maximum(0., lp.x)
    lam /= lam.sum()
    a = np.diag(lam @ q) + (n-1)*q.T @ (lam[:, None]*q)
    b = lam @ r + (n-1)*(lam*r.sum(axis=1)) @ q
    v = np.linalg.solve(a, b)
    return float(lam @ scaled_risk(q, r, v[None, :], n).ravel())


@lru_cache(maxsize=None)
def design(n, policy):
    """Exchange the worst violating mixture point into a finite epigraph problem."""
    if n < 1 or int(n) != n:
        raise ValueError('Batch size must be a positive integer')
    z = np.linspace(0., .25, 9)
    w = population(policy)
    for _ in range(55):
        q, r = law(z, policy)

        def slacks(x):
            return x[3] - scaled_risk(q, r, x[None, :3], n).ravel()

        def jacobian(x):
            return np.column_stack([-gradient(q, r, x[:3], n), np.ones(len(z))])

        start = np.r_[w, worst(w, n, policy)[1]]
        opt = minimize(lambda x: x[3], start, method='SLSQP',
                       jac=lambda x: np.array([0., 0., 0., 1.]),
                       constraints={'type': 'ineq', 'fun': slacks, 'jac': jacobian},
                       options={'ftol': 2e-13, 'maxiter': 250})
        w = opt.x[:3]
        new, upper = worst(w, n, policy)
        if upper - opt.x[3] < 2e-10:
            lo = lower(q, r, w, n)
            if -1e-10 <= upper-lo < 1e-8:
                return w, lo, upper
        z = np.append(z, new)
    raise ArithmeticError(f'Unresolved minimax gap for {policy=} {n=} {upper=} {opt.message}')


if __name__ == '__main__':
    for policy in POLICIES:
        for n in SIZES:
            w, lo, hi = design(n, policy)
            print(policy, n, w, 100*np.sqrt(hi/n), 100*np.sqrt(worst(population(policy), n, policy)[1]/n), hi-lo)
