"""PRICE replay of PPAT and LURE with a frozen prefix surrogate.

Use python3 -B -m maj.ppat --cache ../exp_idea4_gp_condorcet/data.
The finite-pool estimator and a stepwise sampling check use pinned upstream
functions. See ppat.md for changes to the original experimental setup.
"""
import argparse
import ast
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from types import ModuleType

import numpy as np

from . import data, price_phase2 as phase, price_transfer as pt
from .price_checks import inputs
from . import ppat_prefix as proxy

ROOT = Path(__file__).resolve().parents[1]
REV = 'ca8f0f0202999221051163ca9c442d9e4faa6522'
SOURCE = 'acquisitions/acquisition_functions.py'
SHA = '6d9474e11c512d61c930c47dc474ab2350820bee771265bd4b6368ccfdde3245'
SEED, BATCHES = 639402, 4
METHODS = ('lure', 'ppat', 'shifted')
N, K = pt.SIZE, pt.K
assert N * 2 == pt.CAL and K == 32


def load(args):
    """Only the direct NumPy functions, without the unrelated ML training stack."""
    url = f'https://raw.githubusercontent.com/kiaashour/PPAT/{REV}/{SOURCE}'
    mirror = args.data/'ppat'/'upstream'/SOURCE
    src, meta = data.fetch(args.data/'ppat'/REV/SOURCE, url, 24329, SHA, args.offline, mirror)
    parsed = ast.parse(src.read_bytes())
    names = {'_sample_position_from_scores', 'acquire_via_lure', 'acquire_ppat', 'lure_risk_estimate'}
    parsed.body = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(parsed.body) == len(names)
    mod = ModuleType('ppat_upstream')
    mod.np, mod.Array = np, np.ndarray
    exec(compile(parsed, SOURCE, 'exec'), mod.__dict__)
    return mod, dict(meta, functions=sorted(names))


def remaining(a):
    return np.cumsum(a[:, ::-1], axis=1)[:, ::-1]


def gather(x, order):
    return np.take_along_axis(x, order, axis=1)


def trajectory(order, scores, losses):
    """Each column corresponds to one acquisition. No statistic informs a draw.

    Conditional expectations of squared error use the martingale variance.
    This diagnostic sees hidden losses only AFTER the entire race is decided.
    """
    n = order.shape[1]
    left = np.arange(n, 0, -1)
    w, z = gather(scores, order), gather(losses, order)
    W = remaining(w)
    q = w/W
    second = W*remaining(z*z/w) - remaining(z)**2
    assert second.min() >= -1e-6
    A = np.maximum(0., second) / (left*np.maximum(1, left-1))**2
    V = np.cumsum(A, axis=1)*((left-1)/(n-left+1))**2
    return q, z, V


def estimator(up, q, z, m):
    """Call the original LURE implementation on every reported Monte Carlo run."""
    n = q.shape[1]
    native = np.array([up.lure_risk_estimate(losses=x[:m], weights=y[:m], n_total=n)
                       for x, y in zip(z, q, strict=True)])
    # Cross-check via the martingale representation instead of the author's weights.
    if m == n:
        expected = z.mean(axis=1)
    else:
        left = np.arange(n, n-m, -1)
        weighted = z[:, :m]/q[:, :m] + np.cumsum(z[:, :m], axis=1)-z[:, :m]
        expected = (weighted/(left*(left-1))).sum(axis=1)*(n-m)/m
    assert np.allclose(expected, native, atol=1e-11, rtol=0.)
    return native


def check_small(up):
    """Enumerate every sampling order and stopping budget in a signed toy pool."""
    n = 5
    order = np.array(list(permutations(range(n))))
    w = np.broadcast_to([.1, 1., .35, .6, 1.5], order.shape)
    z = np.broadcast_to([-.4, .3, .9, .5, -.1], order.shape)
    probs, chosen, pred = trajectory(order, w, z)
    measure = probs.prod(axis=1)
    assert np.isclose(measure.sum(), 1.)
    maxerr = 0.
    for m in range(1, n+1):
        err = estimator(up, probs, chosen, m)-z.mean()
        maxerr = max(maxerr, abs(measure@err), abs(measure@(err**2-pred[:, m-1])))
    assert maxerr < 1.e-12
    return dict(orders=len(order), budgets=n, max_moment_discrepancy=maxerr)


def lookup(g, y, t, rng, adaptive):
    truth = phase.truth(g, y)
    model = {}
    feature, options = (proxy.features, proxy.ADAPTIVE) if adaptive else (phase.features, phase.KS)
    for k, a, z, _, _ in feature(g, y, t, truth, rng, options):
        def group(x):
            return np.bincount(a, weights=x, minlength=phase.NUM*(2 if adaptive else 1))/phase.R
        n = group(None)
        h = (group(z)+.5)/(n+1)
        mse = (group((z-h[a])**2)+.025)/(n+1)
        model[k] = h, mse
    return model


def experiments(g, y, t, truth, model, keys, rng):
    """Compute observable scores before making labels available to accounting."""
    def rows(x):
        return x.reshape(N, phase.R).T

    feature = proxy.features if min(model) >= 100 else phase.features
    for _ in range(BATCHES):
        for k, a, _, b, d in feature(g, y, t, truth, rng, sorted(keys)):
            htab, mtab = model[k]
            h, mse = rows(htab[a]), rows(mtab[a])
            mean = h.mean(axis=1, keepdims=True)
            race = rng.exponential(size=h.shape)
            for method in sorted(keys[k]):
                if method == 'lure':
                    control, offset = np.zeros_like(h), np.zeros(phase.R)
                elif method == 'ppat':
                    control, offset = h-mean, np.zeros(phase.R)
                elif method == 'shifted':
                    control, offset = h, mean[:, 0]
                # Eq. 13, with strictly positive smoothed moments. Frozen scores
                # give successive PPSWOR via independent exponential clocks.
                scores = np.sqrt(mse+(h-control)**2)
                order = (race/scores).argsort(axis=1)
                q, z, v = trajectory(order, scores, truth[None, :]-control)
                billed = rows(b).sum(axis=1, keepdims=True) + np.cumsum(gather(rows(d), order), axis=1)
                assert (billed[:, -1] == t.sum()).all()
                yield k, method, q, z, v, billed, offset, scores, order


def tune(g, y, t, model, rng):
    """Search the prefix and number of full questions on 500 calibration items only."""
    methods = ('shifted',) if min(model) >= 100 else METHODS
    keys = {k: methods for k in model}
    stats = {(k, m): np.zeros((2, N)) for k in model for m in methods}
    for k, m, _, _, v, bill, *_ in experiments(g, y, t, phase.truth(g, y), model, keys, rng):
        stats[k, m] += np.array([bill.mean(axis=0)/t.sum(), v.mean(axis=0)])/BATCHES
    best = {}
    trace = []
    for (k, m), (cost, variance) in stats.items():
        for goal in phase.GOALS:
            if goal == 'budget40':
                if cost[0] > .40:
                    continue
                j = int(np.argmin(np.where(cost <= .40, variance, np.inf)))
                rank = variance[j]
            else:
                j = int(np.flatnonzero(variance <= .0045**2)[0])
                rank = cost[j]
            label = m+'_'+goal
            rec = dict(method=m, k=k, goal=goal, m=j+1, val_cost=float(cost[j]),
                       val_rmse_pp=float(100*np.sqrt(variance[j])))
            if k >= 100:
                rec.update(lead=k//100, cap=k%100)
            trace.append(rec)
            if label not in best or rank < best[label][0]:
                best[label] = (rank, rec)
    return {label: rec for label, (_, rec) in best.items()}, trace


def check_draws(up, method, scores, q, order):
    """Replay a fast race through the authors' sampler, checking every denominator."""
    class Replay:
        def choice(self, n, p):
            self.p = p
            return self.index

    rng = Replay()
    rem = np.arange(N)
    for j, item in enumerate(order):
        rng.index = int(np.searchsorted(rem, item))
        kwargs = dict(remaining_idxs=rem, rng=rng, precomputed_scores=scores[rem])
        if method == 'lure':
            idx, prob = up.acquire_via_lure(None, None, None, **kwargs)
        else:
            idx, prob = up.acquire_ppat(None, None, None, None, lam=1., **kwargs)
        assert idx == item and abs(q[j]-prob) < 1e-12
        rem = np.delete(rem, rng.index)


def evaluate(up, g, y, t, model, chosen, source, rng):
    truth = phase.truth(g, y)
    assert abs(100*truth.mean()-source['target_pct']) < 1e-9
    assert t.sum() == source['full_tokens']
    keys = {}
    for label, rec in chosen.items():
        keys.setdefault(rec['k'], {}).setdefault(rec['method'], {})[label] = rec['m']
    rows = {label: [] for label in chosen}
    count = 0
    for k, kind, q, z, v, bill, offset, scores, order in experiments(g, y, t, truth, model, keys, rng):
        budgets = keys[k][kind]
        if not rows[next(iter(budgets))]:
            check_draws(up, kind, scores[0], q[0], order[0])
            count += N
        for label, m in budgets.items():
            estimate = estimator(up, q, z, m)+offset
            rows[label].append(np.stack([bill[:, m-1]/t.sum(), estimate-truth.mean(), v[:, m-1]], axis=1))
    return {name: np.concatenate(batches, axis=0) for name, batches in rows.items()}, count


def summary(arrays):
    """Aggregate equal-sized cells with separate independent RNG streams."""
    out = {}
    for label in arrays[0]:
        obs = np.stack([a[label] for a in arrays])
        cost, error, v = (obs[:, :, i] for i in range(3))
        rmse = np.sqrt(v.mean())*100
        def mcse(x):
            return float(x.mean(axis=0).std(ddof=1)/np.sqrt(x.shape[1]))
        out[label] = dict(saving_pct=float(100*(1-cost.mean())), rmse_pp=float(rmse),
                          mc_se_saving_pp=100*mcse(cost), mc_se_rmse_pp=float(rmse*.5*mcse(v)/v.mean()),
                          native_mc_bias_pp=float(100*error.mean()), native_mc_rmse_pp=float(100*np.sqrt((error**2).mean())),
                          native_mc_bias_se_pp=100*mcse(error), native_mc_mse_se_pp2=10000*mcse(error**2),
                          tail_gt_half_pct=float(100*(np.abs(error)>.005).mean()))
    return out


def run(args):
    up, meta = load(args)
    check = check_small(up)
    if args.adaptive:
        check['prefix_checks'] = proxy.test()
    print('Small-pool verification', check, flush=True)
    if args.check_only:
        return
    refdata = (ROOT/'results/maj/price_transfer.json').read_bytes()
    ref = json.loads(refdata)
    loc, files = pt.paths(args)
    ids, split = pt.indices(loc)
    assert split == ref['split'] and files == ref['files']
    out = dict(source=meta, ref_sha256=sha256(refdata).hexdigest(), seed=SEED,
               split=split, n_fit=N, n_val=N, paths_per_cell=BATCHES*phase.R,
               fit_permutations=phase.R, small=check, upstream_draw_checks=0, models={},
               scope='Post hoc. Frozen prefix surrogate, fixed coefficient, no replacement. '
                     'RMSE from predictable variances. Direct upstream MC is reported separately. '
                     'MC errors condition on fitted policies and fixed pools. Main savings exclude calibration.')
    total = []
    for pos, name in enumerate(pt.MODELS):
        g, y, t, _ = inputs(loc[name], ids)
        rng = lambda *keys: np.random.default_rng([SEED, pos, *keys])
        sel = slice(0, N), slice(0, K)
        model = lookup(g[sel], y[sel], t[sel], rng(0), args.adaptive)
        sel = slice(N, pt.CAL), slice(0, K)
        chosen, traces = tune(g[sel], y[sel], t[sel], model, rng(1))
        print(name, chosen, flush=True)
        cal = int(t[:pt.CAL, :K].sum())
        assert cal == ref['models'][name]['calibration_tokens']
        rec = dict(chosen=chosen, tuning=traces, calibration_tokens=cal, cells=[])
        records = []
        for start in (0, K):
            cells = ref['models'][name]['blocks'][f'original{start}']['cells']
            for j, src in enumerate(cells):
                a = pt.CAL+j*N
                sel = slice(a, a+N), slice(start, start+K)
                rows, count = evaluate(up, g[sel], y[sel], t[sel], model, chosen, src, rng(2, start, j))
                out['upstream_draw_checks'] += count
                records.append(rows)
                rec['cells'].append(dict(index=j, start=start, full_tokens=src['full_tokens'], metrics=summary([rows])))
        rec['summary'] = summary(records)
        for label in chosen:
            T = np.array([c['full_tokens'] for c in rec['cells'][:12]])
            spent = np.array([a[label][:, 0].mean() for a in records[:12]])@T
            rec['summary'][label]['first_6000_net_saving_pct'] = float(100*(1-(spent+cal)/T.sum()))
        print(name, rec['summary'], flush=True)
        out['models'][name] = rec
        total.extend(records)
    out['summary'] = summary(total)
    out['native_estimates'] = len(total)*BATCHES*phase.R*len(chosen)
    print(out['summary'], flush=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=ROOT/'data/maj')
    p.add_argument('--cache', type=Path)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--adaptive', action='store_true', help='PPAT Eq. 23 with a variable prefix')
    p.add_argument('--out', type=Path)
    opts = p.parse_args()
    if opts.out is None:
        opts.out = ROOT/'results/maj'/('ppat_adaptive.json' if opts.adaptive else 'ppat.json')
    run(opts)
