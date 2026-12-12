"""Post hoc diagnostics on fixed GSM panels using an unchanged calibrated schedule.

    OPENBLAS_NUM_THREADS=1 python3 -B maj/stability.py --data data/maj --results results/maj

Each diagnostic runs both estimators on the independent control's allocation
from frozen.json. The only variants are slot ranges and whether to suppress
numeric fallback parses. Whole questions are resampled with matching indices
across methods, blocks and parsing choices. Intervals describe sensitivity to
question composition. They do not assume or establish independent generations.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .score import panel
else:
    from score import panel


ROOT = Path(__file__).resolve().parents[1]
K, SEED, REPS = 32, 347129, 10000
VARIANTS = {'original': (0, False), 'strict': (0, True),
            'second': (32, False), 'second_strict': (32, True)}
METHODS = ('raw_no_audit', 'audited_naive', 'ipw', 'independent', 'audit_only', 'pooled')


def require(ok, what):
    if not ok:
        raise ValueError(what)


def moments(g, y, tokens, mix):
    """Per-question variance, bias and cost under the actual frozen assignments."""
    n = len(g)
    total = tokens.sum(axis=1).astype(float)
    raw_cost, raw_b, raw_r, ind, ipw, e, b, r, cost = np.zeros((9, n))
    audited = 0.
    target = None
    for arm in mix:
        w, a = arm['weight'], arm['audit']
        require(w > 0 and 0 < a <= 1, 'bad frozen arm')
        stats = [panel(x, z, t, arm['rule']) for x, z, t in zip(g, y, tokens)]
        E, B, R, C, Y = np.array([(p.early, p.bias, p.risk, p.tokens, p.target)
                                    for p in stats], dtype=float).T
        if target is not None:
            np.testing.assert_array_equal(target, Y)
        target = Y
        raw_cost += w*C
        raw_b += w*B
        raw_r += w*R
        u = w*(1-a)
        e += u*E
        b += u*B
        r += u*R
        cost += u*C+w*a*total
        audited += w*a
        ind += u*(R+(1-a)*B**2/a)
        ipw += u*R/a
    require(abs(sum(arm['weight'] for arm in mix)-1) < 1e-12 and audited > 0, 'invalid mixture')
    require(np.all(1-e >= audited-1e-12), 'impossible completion probability')
    audit_only = r+b**2/audited
    pooled = r+b**2/(1-e)
    for left, right in ((pooled, audit_only), (audit_only, ind), (ind, ipw)):
        require(np.all(left <= right+1e-12), 'conditional variance ordering')
    zero = np.zeros(n)
    bias = np.array([raw_b, b, zero, zero, zero, zero])
    variance = np.array([raw_r-raw_b**2, r-b**2, ipw, ind, audit_only, pooled])
    require(variance.min() >= -1e-12, 'negative variance')
    costs = np.array([raw_cost, cost, cost, cost, cost, cost])
    return target, total, bias, np.maximum(variance, 0.), costs


def estimate(args, weights):
    """For repeated questions in a resample, assign separate order and policy coins."""
    y, total, bias, variance, costs = args
    count = weights.sum(axis=1)
    means = (weights @ bias.T)/count[:, None]
    mse = (weights @ variance.T)/count[:, None]**2 + means**2
    price = (weights @ costs.T)/(weights @ total)[:, None]
    return dict(target_pct=100*(weights @ y)/count, bias_pp=100*means,
                rmse_pp=100*np.sqrt(mse), cost_pct=100*price)


def compare(stats):
    idx = METHODS.index
    err = stats['rmse_pp']
    pooled = err[:, idx('pooled')]
    contrasts = {m+'_minus_pooled_pp': err[:, idx(m)]-pooled
                 for m in ('independent', 'audit_only', 'audited_naive', 'raw_no_audit')}
    return {**contrasts, 'pooled_rmse_pp': pooled,
            'independent_rmse_pp': err[:, idx('independent')],
            'pooled_cost_pct': stats['cost_pct'][:, idx('pooled')]}


def point(stats, explicit, groups):
    y, _, _, variance, _ = stats
    agg = estimate(stats, np.ones((1, len(y))))
    record = dict(target_pct=agg['target_pct'][0], explicit_pct=100*explicit.mean(),
                  invalid_pct=100*(groups < 0).mean())
    for i, m in enumerate(METHODS):
        record[m] = {key: agg[key][0, i] for key in ('bias_pp', 'rmse_pp', 'cost_pct')}
    effects = {}
    for name in ('independent', 'audit_only'):
        gain = variance[METHODS.index(name)]-variance[METHODS.index('pooled')]
        require(gain.sum() > 0, 'no variance improvement to decompose')
        share = np.sort(gain)[::-1].cumsum()/gain.sum()
        effects[name] = dict(rows_gain_above_1e_10=int((gain > 1e-10).sum()),
                             fraction_from_largest={str(k): share[k-1] for k in (1, 5, 10, 25)})
    record['variance_gain_concentration'] = effects
    return record


def quantiles(values):
    return np.percentile(values, [2.5, 50., 97.5]).tolist()


def bootstrap(cases):
    n = len(cases['original'][0])
    rng = np.random.default_rng(SEED)
    # A shared matrix keeps each prompt's two blocks and both parsers together.
    weights = rng.multinomial(n, np.full(n, 1/n), size=REPS).astype(float)
    effects = {name: compare(estimate(stats, weights)) for name, stats in cases.items()}
    within = {name: {contrast: quantiles(values) for contrast, values in row.items()}
              for name, row in effects.items()}
    shifts = {}
    for name in ('strict', 'second', 'second_strict'):
        shifts[name+'_minus_original'] = {
            key: quantiles(values-effects['original'][key]) for key, values in effects[name].items()}
    return dict(repeats=REPS, seed=SEED, percentiles=[2.5, 50., 97.5],
                resampling='Resample 483 whole questions with replacement. The same frequency '
                           'vector applies to all methods, both blocks and both parsers. Compute '
                           'the exact order-integrated risk within each resample, assigning fresh '
                           'independent audit and permutation coins to duplicates. Descriptive only.',
                by_panel=within, paired_shifts=shifts)


def analyze(data, results):
    raw = (results/'frozen.json').read_bytes()
    design = json.loads(raw)
    mix = design['design']['independent']['mix']
    path = data/'gsm_new.npz'
    with np.load(path, allow_pickle=False) as src:
        ids = src['ids']
        require(len(set(ids)) == len(ids) == design['n'] == 483, 'non-unique test IDs')
        groups, grades, costs, explicit = (src[k] for k in ('group', 'grade', 'tokens', 'explicit'))
    require(all(x.shape == (len(ids), 2*K) for x in (groups, grades, costs, explicit)),
            'unexpected slot matrix')
    with np.load(data/'gsm.npz', allow_pickle=False) as source:
        require(not set(source['ids']) & set(ids), 'calibration overlap')
    rows, cases = {}, {}
    for name, (start, strict) in VARIANTS.items():
        ix = slice(start, start+K)
        keep = explicit[:, ix]
        g = np.where(keep, groups[:, ix], -1) if strict else groups[:, ix]
        # Treat a suppressed parse as an invalid paid generation. Its grade
        # cannot affect panel(), so zero it as a check of that convention.
        y = grades[:, ix] & (g >= 0)
        stats = moments(g, y, costs[:, ix], mix)
        cases[name] = stats
        rows[name] = point(stats, keep, g)
        print(name, *(m+' %.5f'%rows[name][m]['rmse_pp'] for m in METHODS),
              'cost %.4f%%'%rows[name]['pooled']['cost_pct'], flush=True)
    transfer = json.loads((results/'transfer.json').read_text())
    combined = json.loads((results/'combined.json').read_text())['transfer']
    require(transfer['frozen_sha256'] == sha256(raw).hexdigest(), 'different transfer calibration')
    for method, ref in [('independent', transfer['transfer']['independent']),
                        ('audit_only', combined['original_independent_mix_audit_only']),
                        ('pooled', combined['original_independent_mix_pooled'])]:
        for key in ('rmse_pp', 'cost_pct'):
            np.testing.assert_allclose(rows['original'][method][key], ref[key], rtol=1e-11, atol=1e-11)
    return dict(scope='Post hoc diagnostics on two disjoint slot blocks from the same 483 test '
                      'questions, one checkpoint, and one archive. No claim of independent '
                      'generations, prompts, new training runs, or population coverage.',
                protocol='Original and strict use slots 1–32. Second and second_strict use slots '
                         '33–64. Strict keeps only numeric box or #### answers, billing all calls. '
                         'Costs are percentages of retokenized completion tokens on each block. '
                         'Calibration is shared and excluded. The complete score can change by panel.',
                schedule='Frozen independent-control arm weights and audit probabilities for all '
                         'methods except raw_no_audit, which switches off audits. Audited_naive uses '
                         'the full grade on every completion. Audit_only averages over arms when a '
                         'voluntary audit is selected. Pooled also uses natural completions. '
                         'No refit or selection on these test questions.',
                frozen_sha256=sha256(raw).hexdigest(), panel_sha256=sha256(path.read_bytes()).hexdigest(),
                n=len(ids), K=K, mix=mix, variants=rows, sensitivity=bootstrap(cases))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'data'/'maj')
    p.add_argument('--results', type=Path, default=ROOT/'results'/'maj')
    args = p.parse_args()
    report = analyze(args.data, args.results)
    (args.results/'stability.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
