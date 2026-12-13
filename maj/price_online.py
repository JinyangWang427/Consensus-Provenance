"""Consume a 32-slot stream using a frozen PRICE/GSM policy dictionary.

engine = Engine(offline=True)  # once per Python process
receipt = run(engine, read, rng, report['models']['qwen']['design']['pooled'])

'read' returns the next (answer ID, grade, token count) in uniform random
order. The random number generator for arm assignment must be independent.
Sampling and early exit never inspect the full panel. The same interface
also supports independently fitted combinations at other checkpoints.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb, fsum, isfinite
from operator import index

from . import score, screen
from .evaluate import RULES
from .open_baseline import Engine, full_score

K = 32
CHECKPOINTS = (8, 12, 16, 20, 24, 28)
ARMS = frozenset(RULES) | {'combined', 'truncated'} | {
    f'combined{i}' for i in CHECKPOINTS
} | {f'zero{i}' for i in range(1, K+1)}


@dataclass(frozen=True)
class Receipt:
    arm: str
    score: float
    calls: int
    tokens: int
    reason: str


def profile(rows, arm):
    """Return P(early), E[(score - target) I(early)] for a paid complete row."""
    if len(rows) != K:
        raise ValueError('Incomplete panel')
    if arm == 'full' or arm == 'zero32':
        return 0., 0.
    if arm not in ARMS:
        raise ValueError(arm)
    v, y, t = zip(*rows)
    if arm.startswith('zero'):
        horizon = int(arm[4:])
        p = F(comb(K-sum(y), horizon), comb(K, horizon))
        return float(p), -float(p)*full_score(rows)
    if arm in RULES:
        a = score.panel(v, y, t, arm)
    else:
        method = 'truncated' if arm == 'truncated' else 'combined'
        horizon = int(arm[8:]) if arm.startswith('combined') and arm[8:] else 16
        a = screen.design(v, y, t, horizon, method)
    return float(a.early), float(a.bias)


def _choose(design, rng):
    kind = design['kind']
    if kind not in ('pooled', 'active', 'raw', 'separate'):
        raise ValueError(kind)
    weights = design['weights']
    if any(k not in ARMS or not isfinite(v) or v < 0 for k, v in weights.items()):
        raise ValueError('Bad arm or weight')
    total = fsum(weights.values())
    full = 1.-total
    if full < -1.e-12 or abs(float(design.get('full', full))-full) > 1.e-12:
        raise ValueError('Invalid full probability')
    if kind == 'active' and full <= 0:
        raise ValueError('Active correction requires a positive audit rate')
    draw = float(rng.random())
    if not (0 <= draw < 1):
        raise ValueError('Expected independent U[0,1)')
    if draw < full:
        return 'full', full
    # Compare right tails so roundoff near 1 cannot create a zero-mass arm.
    tail = 1.-draw
    for k, mass in weights.items():
        if mass > 0:
            last = k
            if tail <= mass:
                return k, full
            tail -= mass
    return last, full


def _observe(engine, read, arm):
    """Obtain the uncorrected path outcome and exit reason."""
    if arm == 'zero32':
        arm = 'full'
    if arm in engine.methods:
        obs = engine.run(arm, read)
        return obs.raw, obs.reason
    counts, first = Counter(), {}
    zero = arm.startswith('zero')
    combo = arm.startswith('combined')
    horizon = int(arm[4:]) if zero else int(arm[8:]) if combo else K-1
    positive = False
    panel = []
    for n in range(1, K+1):
        v, g, t = read()
        panel.append((v, g, t))
        if n > horizon:
            continue
        positive |= bool(g)
        if not zero and v >= 0:
            first.setdefault(v, g)
            counts[v] += 1
            top = counts.most_common(2)
            label, a = top[0]
            b = top[1][1] if len(top) > 1 else 0
            if arm == 'four':
                stop = n <= 6 and a >= 4
            else:
                margin = 3 if combo else int(arm[4:])
                stop = a-b >= margin and b < margin
            if stop:
                return float(first[label]), 'vote'
        if (zero or combo) and n == horizon and not positive:
            return 0., 'no_positive'
    return full_score(panel), 'complete'


def run(engine: Engine, read, rng, design):
    """Return one realized score and bill. Do not clip scores to [0,1]."""
    arm, forced = _choose(design, rng)
    kind = design['kind']
    rows = []

    def consume():
        if len(rows) >= K:
            raise ArithmeticError('Attempted to read past cap')
        v, g, t = read()
        v, t = index(v), index(t)
        if v < -1 or g not in (0, 1) or (v == -1 and g) or t < 0:
            raise ValueError('Invalid response')
        rows.append((v, int(g), t))
        return rows[-1]

    value, reason = _observe(engine, consume, arm)
    if len(rows) == K and kind != 'raw' and (kind != 'active' or arm == 'full'):
        weights = {arm: 1.} if kind == 'separate' else design['weights']
        moments = [(w, *profile(rows, k)) for k, w in weights.items() if w]
        q = forced if kind == 'active' else 1.-fsum(w*e for w, e, b in moments)
        if q <= 0:
            raise ArithmeticError('Reached a zero-probability completion')
        value -= fsum(w*b for w, e, b in moments)/q
    return Receipt(arm, value, len(rows), sum(t for v, g, t in rows), reason)
