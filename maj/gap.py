"""Ablate the veto on the runner-up, leaving only a three-vote lead.

    python3 -B maj/gap.py --data data/maj --out results/maj/gap.json

Count permutations of distinct valid slots. Unlike score.words, this recursion
aggregates all classes of each size and transfers counts when deleting the last
valid slot. Each first-32 panel is also evaluated with the veto switched on and
checked against the production implementation, including billed token counts.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations
import json
from math import factorial
from pathlib import Path
import numpy as np

if __package__:
    from .evaluate import ROOT, load, summarize
    from .score import Panel, panel
else:
    from evaluate import ROOT, load, summarize
    from score import Panel, panel


K = 32
SOURCES = ('qwen', 'llama', 'hard', 'gsm', 'gsm_new')


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


@lru_cache(None)
def counts(h, veto):
    """Count surviving orders, final crossings, wins and paid valid slots."""
    if not h:
        return 1, 0, {}, {}
    alive = last = 0
    win = dict.fromkeys(h, 0)
    paid = dict.fromkeys(h, 0)
    for x, multiplicity in Counter(h).items():
        # Choose the identity of the final slot. Among the remaining valid
        # orders a surviving prefix pays for that last slot unconditionally.
        ways = x*multiplicity
        smaller = list(h)
        smaller.remove(x)
        if x > 1:
            smaller.append(x-1)
        live, _, w, c = counts(tuple(sorted(smaller, reverse=True)), veto)
        alive += ways*live
        paid[x] += ways*live
        for source, dest in ((w, win), (c, paid)):
            for size, total in source.items():
                if size != x-1:
                    dest[size] += ways*total
                    continue
                # One of these equal-sized classes is the shortened class.
                own, rem = divmod(total, smaller.count(size))
                require(rem == 0, 'class symmetry')
                dest[x] += ways*own
                if own != total:
                    dest[size] += ways*(total-own)
    runner = h[1] if len(h) > 1 else 0
    if h[0]-runner >= 3 and (not veto or runner < 3):
        last = alive
        win[h[0]] += last
        alive = 0
    require(alive+sum(win.values()) == factorial(sum(h)), 'lost positions')
    return alive, last, win, paid


def profile(groups, grades, fees, veto):
    vals = Counter(x for x in groups if x >= 0)
    h = tuple(sorted(vals.values(), reverse=True))
    k, n = len(groups), sum(h)
    orders = factorial(n)
    live, last, hits, charged = counts(h, veto)
    e = a = y = calls = tokens = F(0)
    for x in set(groups):
        size = vals[x]
        if x < 0:
            # A marked invalid slot is uniformly located in one of n+1 gaps.
            chance = F(sum(charged.values())+live, orders*(n+1))
            calls += (k-n)*chance
        else:
            mult = h.count(size)
            chance = F(charged[size], orders*mult*size)
            calls += size*chance
            hit = F(hits[size], orders*mult)
            if last and size == h[0]:
                # The last valid position is slot K with probability n/K.
                hit -= F(last*n, orders*k)
            good = F(sum(v for p, v in zip(groups, grades) if p == x), size)
            e += hit
            a += hit*good
            if size == h[0]:
                y += good/mult
        tokens += chance*sum(f for p, f in zip(groups, fees) if p == x)
    return Panel(y, e, a-y*e, a*(1-y)**2+(e-a)*y**2, calls, tokens, sum(fees))


def exhaustive():
    """Check gap-only and veto by direct prefix scans of every slot ordering."""
    n = 0
    for groups in [(-1,)*4, (1,)*5, (0, 0, 0, 1, 1, 1, -1), (1, 1, 1, 2, 2, -1),
                   (0, 0, 0, 0, 0, 1, 1, 2), (0, 0, 0, 0, 0, 0, 1, 1)]:
        k = len(groups)
        grades = tuple(int(i % 3 == 0 and x >= 0) for i, x in enumerate(groups))
        costs = tuple(i*i for i in range(k))
        for veto in (False, True):
            p = profile(groups, grades, costs, veto)
            require(p.target == panel(groups, grades, costs, 'veto3').target, 'full score')
            paid = fee = hit = good = 0
            for perm in permutations(range(k)):
                n += 1
                freq = Counter()
                first = {}
                for t, i in enumerate(perm, 1):
                    paid += 1
                    fee += costs[i]
                    x = groups[i]
                    if x < 0 or t == k:
                        continue
                    freq[x] += 1
                    first.setdefault(x, grades[i])
                    top = freq.most_common(2)
                    b = top[1][1] if len(top) > 1 else 0
                    if top[0][1] >= b+3 and (not veto or b < 3):
                        hit += 1
                        good += first[top[0][0]]
                        break
            den = factorial(k)
            require(F(paid, den) == p.calls and F(fee, den) == p.tokens, 'charged costs')
            require(F(hit, den) == p.early and F(good, den)-p.target*p.early == p.bias,
                    'exit probability or bias')
    return n


def analyze(data):
    result = dict(
        scope='Post hoc three-vote margin comparison. First 32 slots of every row. Uniform '
              'random reveal order. Invalid slots are paid. Both rules elect the first '
              'representative before slot 32 or average tied class means after full evaluation.',
        gap3='Exit on a lead of at least three over the runner-up.',
        veto3='Same criterion with the additional condition that the runner-up has fewer than three.',
        uncorrectable='Exact count of e=1 and b!=0. No completion-only correction is possible '
                      'at zero voluntary audits on these panels with this early score.',
        costs='Percent of full retokenized cost for GSM or supplied completion token counts '
              'elsewhere. Raw uses no audits. All audit_10pct estimates share a 10% audit schedule.',
        exhaustive_orders=exhaustive(), K=K, sources={})
    for key in SOURCES:
        g, y, c, _, _ = load(data, key, K)
        rec = result['sources'][key] = dict(n=len(g))
        for veto, name in [(False, 'gap3'), (True, 'veto3')]:
            values, bad, certain = [], 0, 0
            for groups, grades, fees in zip(g.tolist(), y.tolist(), c.tolist()):
                p = profile(groups, grades, fees, veto)
                if veto:
                    require(p == panel(groups, grades, fees, name), 'veto profile disagreement')
                certain += int(p.early == 1)
                bad += int(p.early == 1 and p.bias != 0)
                values.append((p.target, p.early, p.bias, p.risk, p.calls, p.tokens, p.full_tokens,
                               sum(grades)/K, sum(fees)/K))
            row = summarize(np.asarray(values, float), K, name)
            entry = rec[name] = dict(target_pct=row['target_pct'], always_early=certain,
                                     uncorrectable=bad, raw=row['raw'], audit_10pct=row['audits']['0.1'])
            if veto:
                require(bad == 0, 'veto design should admit correction')
                entry['no_audit_pooled'] = row['audits']['0.0']['pooled']
            print(key, name, 'uncorrectable', bad, 'raw and 10% pooled RMSE, cost',
                  [(round(s['rmse_pp'], 5), round(s['cost_pct'], 3))
                   for s in (entry['raw'], entry['audit_10pct']['pooled'])], flush=True)
        require(rec['gap3']['target_pct'] == rec['veto3']['target_pct'], 'different target')
        counts.cache_clear()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data'/'maj')
    parser.add_argument('--out', type=Path, default=ROOT/'results'/'maj'/'gap.json')
    args = parser.parse_args()
    out = analyze(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
