"""Direct independent 32-slot replay of the grade-aware and zero-only screens.

Run at the repository root with NumPy and numba==0.59.1 on CPU. This optional
test reads frozen JSON as reference. The direct simulator never calls the
production rules, histogram recurrence, sampler, scoring or cost code. The
only analytical quantity applied to a simulated outcome is the completion
score under test, which is used only when all 32 slots were read. The
zero-only score is computed separately from a hypergeometric probability.

    python3 -B maj/check_screen_replay.py --data data/maj --out results/maj/screen_replay.json

All Monte Carlo comparisons are diagnostics on fixed archives, conditional
on their supplied parsing and grades. They do not validate those inputs.
"""
import argparse
from math import comb
from pathlib import Path
import json

import numpy as np
from numba import njit

if __package__:
    from . import screen
else:
    import screen


ROOT = Path(__file__).resolve().parents[1]
MODELS = ('qwen', 'llama', 'hard', 'gsm', 'gsm_new')
POLICIES = ('combined', 'zeros')
TRIALS = 2048
SEED = 321503
RECHECK_TRIALS = 65536
RECHECK_SEED = 293841


def full_score(labels, grades):
    """Independently implement the uniform tied-class score."""
    valid = labels >= 0
    if not valid.any():
        return 0.
    _, index, counts = np.unique(labels[valid], return_inverse=True, return_counts=True)
    leaders = counts == counts.max()
    return np.mean(np.bincount(index, weights=grades[valid])[leaders]/counts[leaders])


@njit
def direct(g, y, cost, order):
    """Compute both terminal prefixes from the same order of original slots.

    A margin hit is possible only for the arriving letter. For every rival
    its count must be at most min(2, arriving count - 3). Count invalid slots
    in the clock, the zero check and the bill, never in the letter counts.
    Return number of calls, fee and early grade (-1 denotes completion).
    """
    votes = np.zeros(32, dtype=np.int8)
    first = np.zeros(32, dtype=np.int8)
    total = 0
    positive = False
    early_count = 0
    early_bill = 0
    early_score = -1
    for t in range(16):
        i = order[t]
        total += cost[i]
        positive = positive or y[i]
        x = g[i]
        if x < 0 or early_count:
            continue
        votes[x] += 1
        if votes[x] == 1:
            first[x] = y[i]
        if votes[x] >= 3:
            threshold = min(2, votes[x] - 3)
            for rival in range(32):
                if rival != x and votes[rival] > threshold:
                    break
            else:
                early_count, early_bill, early_score = t+1, total, int(first[x])
    zeros_calls = 16
    zeros_grade = 0
    if positive:
        for t in range(16, 32):
            total += cost[order[t]]
        zeros_calls, zeros_grade = 32, -1
    if not early_count:
        early_count, early_bill, early_score = zeros_calls, total, zeros_grade
    return ((early_count, early_bill, early_score), (zeros_calls, total, zeros_grade))


@njit
def replay(labels, grades, costs, orders, truth, complete, totals):
    """Aggregate benchmark-level trials after directly replaying each draw."""
    for i in range(len(labels)):
        for t in range(len(orders[i])):
            result = direct(labels[i], grades[i], costs[i], orders[i, t])
            for j in range(2):
                calls, bill, grade = result[j]
                totals[j, t, 0] += calls
                totals[j, t, 1] += bill
                totals[j, t, 2] += (grade >= 0)
                if grade >= 0:
                    totals[j, t, 3] += grade - truth[i]
                    totals[j, t, 4] += grade - truth[i]
                else:
                    totals[j, t, 4] += complete[i, j] - truth[i]


def path_check(labels, grades, costs, order, truth, context):
    """Compare two actual production callbacks to one direct replay per row."""
    ref = direct(labels, grades, costs, order)
    completed = []
    # The zero-only rule observes full data with probability 1-P(all negative).
    q = 1 - comb(32-int(grades.sum()),16)/comb(32,16)
    for j,policy in enumerate(POLICIES):
        n, fee, mark = ref[j]
        slots = iter(order)
        seen = []
        def read():
            idx = next(slots)
            seen.append(idx)
            return int(labels[idx]), int(grades[idx]), int(costs[idx])
        score, calls, bill, hit = screen.run(read, variant=policy)
        where = context + (policy,)
        assert len(seen) == calls == n and bill == fee and hit == (mark >= 0), where
        assert fee == costs[order[:n]].sum(), where
        # Offline, full-panel calculation only for the correction being tested.
        if j == 0:
            p = screen.design(labels, grades, costs, 16, policy)
            assert abs(float(p.target)-truth) < 1.e-12, where
            correction = float(p.complete(0))
        else:
            correction = truth/q if q else 0.
        expected = correction if mark < 0 else mark
        assert abs(score-expected) < 1.e-12, (where,score,expected)
        completed.append(correction)
    return completed, [r[0] < 32 for r in ref]


def diagnostics(totals, n, total_cost, stored):
    calls,bill,hit,raw,corrected = totals.T
    obs = {'calls':calls/n, 'cost_pct':100*bill/total_cost, 'hit_pct':100*hit/n,
           'raw_bias_pp':100*raw/n, 'raw_mse_pp2':(100*raw/n)**2,
           'corrected_bias_pp':100*corrected/n, 'corrected_mse_pp2':(100*corrected/n)**2}
    z = stored['corrected']
    expect = {'calls':z['mean_calls'], 'cost_pct':z['cost_pct'],
              'hit_pct':100*(1-z['completion_chance']),
              'raw_bias_pp':stored['raw']['bias_pp'], 'raw_mse_pp2':stored['raw']['rmse_pp']**2,
              'corrected_bias_pp':0., 'corrected_mse_pp2':z['rmse_pp']**2}
    checks = {}
    for key, vec in obs.items():
        mcse = float(vec.std(ddof=1)/np.sqrt(len(vec)))
        error = abs(vec.mean()-expect[key])
        checks[key] = dict(observed=vec.mean(), theory=expect[key], mcse=mcse,
                           beyond_six_mcse=bool(error > 6*mcse+1.e-10))
    rmse = float(np.sqrt(obs['corrected_mse_pp2'].mean()))
    cost = float(obs['cost_pct'].mean())
    return dict(metrics=checks, corrected_rmse_pp=rmse,
                analytic_pass=stored['passes'], replay_pass=(rmse<=.5 and cost<=75))


def test_cell(path, stored, rng, trials=TRIALS):
    with np.load(path, allow_pickle=False) as f:
        g,y,c = [np.ascontiguousarray(f[key][:,:32],dtype=dtype) for key,dtype in
                 [('group',np.int32),('grade',np.bool_),('tokens',np.int64)]]
    n = len(g)
    assert n==stored['n'] and g.shape==y.shape==c.shape==(n,32)
    assert g.min() >= -1 and g.max()<32 and not y[g<0].any() and c.min()>=0
    truth = np.array([full_score(v,b) for v,b in zip(g,y)])
    assert abs(100*truth.mean()-stored['target_pct']) < 1.e-10
    totals = np.zeros((2,trials,5))
    callback_hits = np.zeros(2,dtype=int)
    step = max(1, (80*TRIALS)//trials)
    for start in range(0,n,step):
        sl = slice(start,min(start+step,n))
        ordering = np.broadcast_to(np.arange(32,dtype=np.uint8),(len(g[sl]),trials,32))
        orders = rng.permuted(ordering,axis=2)
        complete = np.empty((len(orders),2))
        for row, order in enumerate(orders):
            i = start + row
            values,hits = path_check(g[i],y[i],c[i],order[0],truth[i],(path.stem,i))
            complete[row] = values
            callback_hits += hits
        replay(g[sl], y[sl], c[sl], orders, truth[sl], complete, totals)
    out = {'rows':n,'target_pct':100*truth.mean()}
    for j,key in enumerate(POLICIES):
        out[key] = diagnostics(totals[j], n, c.sum(), stored['methods'][key])
        out[key]['callback_hits'] = int(callback_hits[j])
    return out


def main(data):
    rng = np.random.default_rng(SEED)
    read = lambda name: json.loads((ROOT/'results/maj'/(name+'.json')).read_text())
    math,mt = read('screen')['sources'],read('mt')['cells']
    assert len(mt)==42
    targets = [(data/(name+'.npz'),math[name]) for name in MODELS]
    targets += [(data/'mt'/(name+'.npz'), mt[name]) for name in sorted(mt)]
    cells = {}
    alerts = []
    for path,ref in targets:
        item = cells[path.stem] = test_cell(path,ref,rng)
        for name in POLICIES:
            for metric,check in item[name]['metrics'].items():
                if check['beyond_six_mcse']:
                    alerts.append([path.stem,name,metric])
        print(path.stem,*(round(item[k]['corrected_rmse_pp'],4) for k in POLICIES),flush=True)
    rows = sum(v['rows'] for v in cells.values())
    overview = dict(rows=rows, callback_checks=2*rows, simulated_orders=rows*TRIALS,
                    method_trajectories=2*rows*TRIALS, six_mcse_alerts=alerts)
    for name in POLICIES:
        overview[name] = dict(
            mt_analytic_passes=sum(cells[k][name]['analytic_pass'] for k in mt),
            mt_simulated_passes=sum(cells[k][name]['replay_pass'] for k in mt),
            mt_threshold_crossings=[k for k in mt if cells[k][name]['replay_pass']!=cells[k][name]['analytic_pass']],
            callback_early=sum(cell[name]['callback_hits'] for cell in cells.values()),
            max_abs_corrected_bias_pp=max(abs(cell[name]['metrics']['corrected_bias_pp']['observed'])
                                         for cell in cells.values()))
    # Post hoc follow-up, keeping all original estimates. The first replay
    # had one threshold crossing and a 4.15-MCSE squared-error difference.
    # Repeat every affected archive with fresh randomness and more draws.
    again = np.random.default_rng(RECHECK_SEED)
    repeats = {}
    for path,ref in targets:
        old = cells[path.stem]
        selected = any(old[k]['replay_pass'] != old[k]['analytic_pass']
                       or any(abs(v['observed']-v['theory']) > 4*v['mcse']+1.e-10
                              for v in old[k]['metrics'].values()) for k in POLICIES)
        if not selected:
            continue
        item = test_cell(path,ref,again,RECHECK_TRIALS)
        repeats[path.stem] = item
        for policy in POLICIES:
            for metric,check in item[policy]['metrics'].items():
                if check['beyond_six_mcse']:
                    alerts.append(['recheck',path.stem,policy,metric])
            print('Recheck',path.stem,policy,item[policy]['corrected_rmse_pp'],flush=True)
    print(overview,flush=True)
    return dict(scope='First 32 slots of each fixed archive. Independent direct permutation replay. '
                'The combined estimator uses its production full-panel correction only on completions. '
                'Monte Carlo threshold crossings do not replace exact decisions. No test of input parsing.',
                trials=TRIALS,seed=SEED,summary=overview,cells=cells,
                post_hoc_recheck=dict(trials=RECHECK_TRIALS,seed=RECHECK_SEED,
                    criterion='First pass threshold crossing or difference over four estimated MCSE.',
                    cells=repeats))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/screen_replay.json')
    args=p.parse_args()
    r=main(args.data)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    if r['summary']['six_mcse_alerts']:
        raise SystemExit('Inspect Monte Carlo discrepancies in the saved file.')
