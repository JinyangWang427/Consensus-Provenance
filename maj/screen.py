"""Grade-aware early exits, using exact counts of distinguished slot permutations.

See screen_protocol.md and screen.md. Run from the project root. The table for
each class count refers to ONE designated class of that count. Missing votes
are retained as a separate symbol. All stopping decisions charge their slot.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations
import json
from math import comb, factorial
from pathlib import Path

import numpy as np

if __package__:
    from .evaluate import ROOT, load, summarize
    from .score import Panel, panel, words, trigger
else:
    from evaluate import ROOT, load, summarize
    from score import Panel, panel, words, trigger


@lru_cache(None)
def prefix(L, h, missing):
    """Return #survivors, total unused slots, and #first hits by class through L."""
    n = sum(h)
    k = n + missing
    assert k >= L
    if k == L:
        total, live, _, hits, seen = words('veto3', h)
        copies = factorial(k) // total
        valid_reads = sum(seen[x] for x in h)
        # A random gap before each valid read is charged. The last gap
        # is also charged on paths with no crossing through the checkpoint.
        numerator = missing * (valid_reads + live) * copies
        assert numerator % (n+1) == 0
        unused = k*factorial(k) - valid_reads*copies - numerator//(n+1)
        return live*copies, unused, {x: hits[x]*copies for x in hits}
    # Remove the final slot. Any child hit saves this extra slot.
    counts = Counter(h)
    live = unused = 0
    win = dict.fromkeys(counts, 0)
    if missing:
        u, s, w = prefix(L, h, missing-1)
        live += missing*u
        unused += missing*s
        for v in counts:
            win[v] += missing*w[v]
    for x, m in counts.items():
        j = h.index(x) + m
        child = h[:j-1] + ((x-1,) if x > 1 else ()) + h[j:]
        u, s, w = prefix(L, child, missing)
        live += x*m*u
        unused += x*m*s
        for v in counts:
            win[v] += x*(m-(x == v))*w.get(v, 0)
        win[x] += x*w.get(x-1, 0)
    assert live + sum(win[x] for x in h) == factorial(k)
    return live, unused + factorial(k) - live, win


def hist(counts):
    return tuple(sorted((v for x,v in counts.items() if x >= 0 and v), reverse=True))


def minus(h, missing, size):
    if not size:
        return h, missing-1
    i = h.index(size) + h.count(size)
    return h[:i-1] + ((size-1,) if size > 1 else ()) + h[i:], missing


@lru_cache(None)
def free(L, k, h, missing):
    # Survival of a marked slot under early veto, averaging its insertion
    # position among k places in a uniformly random order of the other slots.
    live, unused, _ = prefix(L, h, missing)
    return F(unused + factorial(k-1) - live, factorial(k))


@lru_cache(None)
def screen_prob(L, k, h, missing, vote):
    n = sum(h) + missing
    if n < L:
        return F(0)
    p = F(comb(n, L), comb(k, L))
    if vote:
        p *= F(prefix(L, h, missing)[0], factorial(n))
    return p


def design(groups, grades, costs, L, variant):
    """Compute exact moments and expected costs for a fully observed panel."""
    vote = variant in ('truncated', 'combined')
    screen = variant in ('zeros', 'combined')
    k = len(groups)
    assert 7 <= L < k and (vote or screen)
    counts, neg, fees = Counter(), Counter(), Counter()
    for v, g, t in zip(groups, grades, costs, strict=True):
        v, g, t = int(v), int(g), int(t)
        assert v >= -1 and g in (0,1) and t >= 0 and (v >= 0 or g == 0)
        counts[v] += 1
        neg[v] += 1-g
        fees[v,g] += t
    h, z = hist(counts), hist(neg)
    missing = counts[-1]
    wins = prefix(L, h, missing)[2] if vote else {}
    y = e = a = calls = tokens = F(0)
    for v, x in counts.items():
        if v >= 0:
            mu = F(x-neg[v], x)
            if x == h[0]:
                y += mu/h.count(x)
            p = F(wins.get(x, 0), factorial(k))
            e += p
            a += p*mu
        skip = free(L, k, *minus(h, missing, x if v >= 0 else 0)) if vote else 0
        for g, m in ((0, neg[v]), (1, x-neg[v])):
            if not m:
                continue
            use = 1-skip
            if screen:
                remaining = (z, missing) if g else minus(z, missing, neg[v] if v >= 0 else 0)
                use -= F(k-L, k)*screen_prob(L, k-1, *remaining, vote)
            assert 0 <= use <= 1
            calls += m*use
            tokens += fees[v,g]*use
    if screen:
        e += screen_prob(L, k, z, missing, vote)
    b = a-e*y
    risk = a*(1-y)**2+(e-a)*y**2
    assert 0 <= a <= e <= 1 and (e < 1 or not b) and calls >= 1
    return Panel(y,e,b,risk,calls,tokens,sum(fees.values()))


def run(read, K=32, L=16, variant='combined'):
    """Return estimate, number of slots read, fee and early flag. No hidden inputs."""
    if not 7 <= L < K or variant not in ('combined','truncated','zeros'):
        raise ValueError('invalid checkpoint or policy')
    rows, seen, first = [], Counter(), {}
    paid = correct = 0
    for i in range(1, K+1):
        v,g,t = row = read()
        if v < -1 or g not in (0,1) or t < 0 or (v == -1 and g):
            raise ValueError('invalid observation')
        rows.append(row)
        paid += int(t)
        correct += int(g)
        if i <= L and v >= 0 and variant != 'zeros':
            seen[v] += 1
            first.setdefault(v, int(g))
            top = seen.most_common(2)
            a,x = top[0]
            if trigger('veto3',x,top[1][1] if len(top) > 1 else 0):
                return float(first[a]),i,paid,True
        if i == L and not correct and variant != 'truncated':
            return 0.,i,paid,True
    p = design(*zip(*rows), L, variant)
    return float(p.complete(0)),K,paid,False


def exhaust():
    # Count all distinct orders using their exact multiplicities. Include
    # conflicts, invalid slots and a low-frequency class with a positive grade.
    a,b,c,d,f,m = (0,1,2),(0,0,5),(1,0,7),(1,1,11),(2,0,1),(-1,0,3)
    checks = 0
    for rows in ((a,)*8, (m,)*8, (b,)*7+(a,), (b,)*3+(c,)*3+(f,m),
                 (a,b,b,c,c,c,f,m), (a,a,a,c,c,c,d,m), (a,c,c,f,f,m,m,b),
                 (a,c,c,c,c,m,m,m,m)):
        k = len(rows)
        orders = set(permutations(rows))
        for variant in ('zeros','truncated','combined'):
            p = design(*zip(*rows), 7, variant)
            assert p.target == panel(*zip(*rows),'veto3').target
            measured = np.array([run(iter(order).__next__, k, 7, variant) for order in orders])
            x, n, cost, hit = measured.T
            delta = x-float(p.target)
            np.testing.assert_allclose([delta.mean(),n.mean(),cost.mean(),hit.mean(),
                                        (delta*hit).mean(),(delta**2*hit).mean()],
                np.array([0,p.calls,p.tokens,p.early,p.bias,p.risk],float),atol=1.e-12,rtol=0)
            checks += len(orders)
    return checks


def collections(data):
    for name in ('qwen','llama','hard','gsm','gsm_new','gsm-explicit','gsm_new-explicit',
                 'qwen@32','qwen@64','qwen@96','llama@32','llama@64','llama@96','hard@32'):
        yield name, load(data,name,32)[:3]
    with np.load(data/'gsm_repeat.npz',allow_pickle=False) as rep:
        with np.load(data/'gsm.npz',allow_pickle=False) as old, np.load(data/'gsm_new.npz',allow_pickle=False) as new:
            assert np.array_equal(rep['ids'],np.concatenate([old['ids'],new['ids']]))
    for start in (0,32):
        for suffix in ('','-explicit'):
            full = load(data, 'gsm_repeat'+suffix+'@'+str(start),32)[:3]
            for key, subset in [('gsm',slice(0,726)), ('gsm_new',slice(726,None))]:
                yield key+suffix+'@'+str(start+64), tuple(t[subset] for t in full)


def evaluate(arrays):
    rows = {variant: [] for variant in ('veto3','zeros','truncated','combined')}
    for g,y,t in zip(*arrays):
        base = panel(g,y,t,'veto3')
        for variant, vals in rows.items():
            p = base if variant == 'veto3' else design(g,y,t,16,variant)
            assert p.target == base.target
            vals.append([p.target,p.early,p.bias,p.risk,p.calls,p.tokens,p.full_tokens,
                         y.mean(),t.mean()])
    return {k:np.asarray(v, float) for k,v in rows.items()}


def stats(rows):
    ans = {}
    for k,v in rows.items():
        result = summarize(v,32,'veto3')
        corrected = result['audits']['0.0']['pooled']
        assert abs(result['raw']['cost_pct']-corrected['cost_pct']) < 1.e-10
        ans[k] = dict(raw=result['raw'],corrected=corrected,
                      passes=bool(corrected['rmse_pp']<=.5 and corrected['cost_pct']<=75))
    return dict(n=len(v),target_pct=result['target_pct'],methods=ans)


def main(data):
    out = dict(scope='Post hoc on earlier panels. GSM offset 64 and 96 use fresh slots on known questions. '
                     'K=32, L=16, no paid audits, no cost assigned to grading. GSM tokens are re-encoded.',
               exhaustive_orders_by_policy_total=exhaust(),sources={})
    earlier = {}
    for name,arrays in collections(data):
        rows = evaluate(arrays)
        item = out['sources'][name] = stats(rows)
        print(name,[(k,round(100-v['corrected']['cost_pct'],2),round(v['corrected']['rmse_pp'],3))
                    for k,v in item['methods'].items()],flush=True)
        if name.startswith('gsm') and '@' in name:
            if name.startswith('gsm_new'):
                merged = {k:np.vstack([earlier[k],v]) for k,v in rows.items()}
                out['sources'][name.replace('gsm_new','gsm_all')] = stats(merged)
            else:
                earlier = rows
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/screen.json')
    args = p.parse_args()
    result = main(args.data)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
