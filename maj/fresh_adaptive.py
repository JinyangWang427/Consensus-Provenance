"""Exact prefix strata for adaptive Bernoulli audits on strict QA panels.

The oracle optimizes directly on the six initial groups. For a separate
transfer experiment we fit a smoothed policy before loading any test panels.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import comb, fsum, isclose, lcm, sqrt

from .fresh_controls import K, N, METHODS, OUT
from .fresh_review_exact import key as panel_key

# All possible tie scores in these data are integers on this lattice.
SCALE = lcm(*range(1, K+1))
SQUARE = SCALE**2


def empty():
    return [0, 0, 0]


def add_panel(groups, rows):
    """Aggregate subset counts, scaled squared errors and unread tokens."""
    classes, invalid, invalid_cost = panel_key(rows)
    k = len(rows)
    bill = sum(c for _, _, c in rows)
    winners = [g for a, g, fee in classes if a == classes[0][0]]
    y = sum(winners) * (SCALE//len(winners)) if winners else 0
    limit = max(groups)
    # Valid slots selected, first and second counts, number of tied leaders,
    # number correct among leaders. Each state tracks multiplicity and fees.
    states = {(0, 0, 0, 0, 0): (1, 0)}
    for a, grade, fee in classes:
        choices = [(j, comb(a, j), fee*comb(a-1, j-1)) for j in range(1, min(a, limit)+1)]
        nxt = states.copy()
        for (t, first, second, ties, good), (num, paid) in states.items():
            for j, ways, cost in choices:
                if t+j > limit:
                    break
                if j > first:
                    state = t+j, j, first, 1, grade
                elif j == first:
                    state = t+j, first, first, ties+1, good+grade
                else:
                    state = t+j, first, max(second, j), ties, good
                count, value = nxt.get(state, (0, 0))
                nxt[state] = (count + num*ways, value + paid*ways + num*cost)
        states = nxt

    blanks = [(comb(invalid, j), invalid_cost*comb(invalid-1, j-1) if j else 0)
              for j in range(invalid+1)]
    for (t, first, second, ties, good), (num, paid) in states.items():
        z = good*(SCALE//ties) if ties else 0
        h = z, first, second, t
        square = (z-y)**2
        for m in range(t, min(limit, t+invalid)+1):
            if m not in groups:
                continue
            ways, cost = blanks[m-t]
            count = num*ways
            unread = (num*bill-paid)*ways - num*cost
            assert count*(k-m) <= unread <= count*(k-m)*16
            entry = groups[m][h]
            entry[0] += count
            entry[1] += square*count
            entry[2] += unread
    return bill, y


def aggregate(items, ms):
    groups = {m: defaultdict(empty) for m in sorted(set(ms))}
    bill = total = 0
    assert len(items) == len({i for i, _ in items})
    for i, panel in items:
        assert len(panel) == K
        rows = []
        for vote, grade, c, ended in panel:
            assert type(vote) is int and -1 <= vote < K and (vote >= 0 or grade == 0)
            assert grade in (0, 1) and ended in (0, 1)
            assert type(c) is int and 1 <= c <= 16 and (ended or c == 16)
            rows.append((vote, grade, c) if ended else (-1, 0, c))
        fee, y = add_panel(groups, rows)
        bill += fee
        total += y
    for m, group in groups.items():
        ways = comb(K, m)
        assert sum(c[0] for c in group.values()) == ways * len(items)
        assert sum(c[2] for c in group.values()) * K == (K-m) * bill * ways
    return groups, bill, 100*total/(len(items)*SCALE)


def allocate(loss, costs, budget):
    """Solve capped square-root allocation. Surplus can go to zero-loss strata."""
    full = fsum(costs)
    assert 0 < budget < full
    scores = [sqrt(a/c) for a, c in zip(loss, costs)]
    active = fsum(c for a, c in zip(loss, costs) if a)
    if budget >= active:
        rates = [1. if a else (budget-active)/(full-active) for a in loss]
        factor = None
    else:
        # Solve in order of saturation. Recompute the tail to avoid cancellation.
        order = sorted((i for i, v in enumerate(scores) if v), key=scores.__getitem__, reverse=True)
        tail = [0.] * (len(order)+1)
        for j in reversed(range(len(order))):
            i = order[j]
            tail[j] = tail[j+1]+scores[i]*costs[i]
        rest = budget
        for j, i in enumerate(order):
            factor = rest/tail[j]
            if factor*scores[i] <= 1:
                break
            rest -= costs[i]
        rates = [min(1., factor*s) for s in scores]
    assert all(0 <= r <= 1 and (r > 0 or a == 0) for r, a in zip(rates, loss))
    assert isclose(fsum(c*r for c, r in zip(costs, rates)), budget, rel_tol=1e-10, abs_tol=1e-8)
    return rates, factor


def train(group, m, bill, saving, smooth):
    ways = comb(K, m)
    loss = [sq/(SQUARE*ways) for num, sq, fee in group.values()]
    costs = [fee/ways for num, sq, fee in group.values()]
    if smooth:
        # One pseudo-observation per stratum. Mass is measured in questions.
        prior = (fsum(loss)+.25)/(N+1)
        loss = [(a+prior)*n/(n+ways) for a, (n, _, _) in zip(loss, group.values())]
    budget = bill*(1-saving-m/K)
    rates, factor = allocate(loss, costs, budget)
    risk = fsum((1/r-1)*a for r, a in zip(rates, loss) if a)
    if not smooth:
        fixed = budget/fsum(costs)
        assert risk <= (1/fixed-1)*fsum(loss)+1e-9
    summary = dict(m=m, strata=len(group), rmse_pp=100*sqrt(risk)/N,
                   saturated=rates.count(1.), zero_rate=rates.count(0.),
                   positive_loss_strata=sum(a > 0 for a in loss),
                   expected_prefix_tokens=bill*m/K,
                   expected_audit_tokens=fsum(c*r for c, r in zip(costs, rates)),
                   positive_loss_remaining_tokens=fsum(c for c, a in zip(costs, loss) if a))
    if not smooth:
        return summary, None
    fallback = min(1., factor*sqrt(prior*N/fsum(costs)))
    assert fallback > 0 and min(rates) > 0
    return summary, (dict(zip(group, rates)), fallback)


def select(groups, bill, ref, smooth):
    saving = ref['saving_pct']/100
    cells = []
    best = policy = None
    for m, group in groups.items():
        if m/K >= 1-saving:
            break
        row, fit = train(group, m, bill, saving, smooth)
        cells.append(row)
        if best is None or row['rmse_pp'] < best['rmse_pp']:
            best = row
            policy = fit
    if smooth:
        return best, policy
    assert best['rmse_pp'] <= ref['fixed_oracle']['best']['rmse_pp']+1e-10
    return dict(saving_pct=ref['saving_pct'], expected_tokens=bill*(1-saving),
                corrected_rmse_pp=ref['corrected_rmse_pp'],
                fixed_oracle_rmse_pp=ref['fixed_oracle']['best']['rmse_pp'],
                best=best, candidates=cells)


def transfer(group, m, bill, n, policy):
    rates, fallback = policy
    ways = comb(K, m)
    saved, errors = [], []
    unseen = 0
    for h, (count, sq, cost) in group.items():
        r = rates.get(h, fallback)
        assert 0 < r <= 1
        if h not in rates:
            unseen += count
        saved.append((1-r)*cost/ways)
        errors.append((1/r-1)*sq/(SQUARE*ways))
    return dict(m=m, fallback_rate=fallback, unseen_prefix_pct=100*unseen/(ways*n),
                saving_pct=100*fsum(saved)/bill, rmse_pp=100*sqrt(fsum(errors))/n)


def load_votes(stem):
    raw = (OUT/(stem+'_votes.json')).read_bytes()
    votes = json.loads(raw)
    assert votes['collection']['K'] == K and votes['collection']['cap'] == 16
    return votes, sha256(raw).hexdigest()


def pilot():
    refs = json.loads((OUT/'fresh_controls.json').read_bytes())['datasets']
    oracle, fitted = {}, {}
    for stem, data in refs.items():
        votes, digest = load_votes(stem)
        assert digest == data['votes_sha256']
        tasks = {}
        oracle[stem] = dict(votes_sha256=digest, model=votes['model'], tasks=tasks)
        for task, items in votes['tasks'].items():
            assert len(items) == N
            ref = data['tasks'][task]
            groups, bill, target = aggregate(items, range(1, K))
            assert bill == ref['full_tokens'] and isclose(target, ref['target_pct'])
            for m, group in groups.items():
                loss = sum(c[1] for c in group.values())/(SQUARE*N*comb(K, m))
                assert isclose(loss, ref['mean_prefix_loss_by_m'][m], abs_tol=1e-14)
            tasks[task] = cells = {}
            for method in METHODS:
                base = ref['methods'][method]
                cells[method] = cell = select(groups, bill, base, False)
                if task in ('nq', 'squad'):
                    fit, policy = select(groups, bill, base, True)
                    fitted[stem, task, method] = fit['m'], policy, bill, {i for i, p in items}
                print('Oracle', stem, task, method, f"{cell['saving_pct']:.2f}",
                      f"rule {cell['corrected_rmse_pp']:.4f} oracle {cell['best']['rmse_pp']:.4f}",
                      'm', cell['best']['m'], flush=True)
    assert len(fitted) == 8
    return oracle, fitted


def heldout(oracle, fitted):
    out = {}
    for stem, source in oracle.items():
        name = stem.replace('fresh_qa', 'extra')
        votes, digest = load_votes(name)
        assert votes['model'] == source['model']
        results = json.loads((OUT/(name+'.json')).read_bytes())
        assert results['votes_sha256'] == digest
        tasks = {}
        out[name] = dict(votes_sha256=digest, model=votes['model'], tasks=tasks)
        assert set(votes['tasks']) == {'nq', 'squad'}
        for task, items in votes['tasks'].items():
            assert len(items) == 3*N
            plans = {rule: fitted[stem, task, rule] for rule in METHODS}
            groups, bill, target = aggregate(items, [v[0] for v in plans.values()])
            ref = results['tasks'][task]['strict']
            assert bill == ref['full_tokens'] and isclose(target, ref['target_pct'])
            tasks[task] = cells = {}
            for rule, (m, policy, pilot_bill, ids) in plans.items():
                assert ids.isdisjoint(i for i, _ in items)
                estimate = transfer(groups[m], m, bill, len(items), policy)
                corrected = ref['methods'][rule]
                charge = 100*pilot_bill/bill
                cells[rule] = dict(pilot_saving_pct=source['tasks'][task][rule]['saving_pct'],
                                   pilot_tokens=pilot_bill, test_tokens=bill,
                                   adaptive=estimate, corrected=corrected,
                                   adaptive_net_saving_pct=estimate['saving_pct']-charge,
                                   corrected_net_saving_pct_if_pilot_charged=corrected['saving_pct']-charge)
                print('Transfer', stem, task, rule, 'm', m,
                      f"rule {corrected['saving_pct']:.2f}/{corrected['rmse_pp']:.4f}",
                      f"audit {estimate['saving_pct']:.2f}/{estimate['rmse_pp']:.4f}", flush=True)
    return out


def test():
    # Independently enumerate all subsets, including mixed grades, ties,
    # abstentions and different fees even within the same answer class.
    a, b, c, d = (0, 1, 2), (1, 0, 4), (2, 1, 1), (-1, 0, 6)
    for panel in [(a, (0,1,5), b, b, c, c, d), (a, b, b, d, (-1,0,8)), (d,d,d)]:
        def feature(rows):
            cnt = Counter(v for v, g, c in rows if v >= 0)
            top, nxt = sorted([*cnt.values(), 0, 0], reverse=True)[:2]
            winners = {v:g for v,g,c in rows if v in cnt and cnt[v] == top}
            value = sum(winners.values())*(SCALE//len(winners)) if winners else 0
            return value, top, nxt, sum(cnt.values())
        groups = {m: defaultdict(empty) for m in range(len(panel)+1)}
        bill, y = add_panel(groups, panel)
        assert y == feature(panel)[0] and bill == sum(c for v,g,c in panel)
        for m, group in groups.items():
            enumerated = defaultdict(empty)
            for sub in combinations(panel, m):
                h = feature(sub)
                cell = enumerated[h]
                cell[0] += 1
                cell[1] += (h[0]-y)**2
                cell[2] += bill-sum(c for v,g,c in sub)
            assert group == enumerated
    for budget, target in [(3, [.5,.25,0]), (8, [1.,.75,0]), (11, [1.,1.,.5])]:
        rates, _ = allocate([1, 1, 0], [2, 8, 2], budget)
        assert all(isclose(a, b) for a, b in zip(rates, target))


def main(write, oracle_only):
    test()
    oracle, fitted = pilot()
    path = OUT/'fresh_adaptive.json'
    if oracle_only:
        assert oracle == json.loads(path.read_bytes())['oracle']
        print('Oracle controls verified.')
        return
    result = dict(protocol='strict', pilot_n=N, test_n=3*N, oracle=oracle,
                  transfer=heldout(oracle, fitted))
    if write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    else:
        assert result == json.loads(path.read_bytes())
        print('Adaptive controls verified.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Verification requires assertions.')
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', action='store_true', help='Regenerate the released summary')
    mode.add_argument('--oracle-only', action='store_true', help='Verify without accessing test panels')
    args = parser.parse_args()
    main(args.write, args.oracle_only)
