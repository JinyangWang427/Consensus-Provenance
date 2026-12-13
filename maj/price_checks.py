"""Independently replay PRICE deployment and audit the frozen result file.

From the repository root, after price_transfer and upstream data preparation:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m maj.price_checks \
        --cache ../exp_idea4_gp_condorcet/data
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import comb, fsum, sqrt
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import check_upstream, price_online as online, price_transfer as price, screen, score
from .compare_audit import alternate
from .evaluate import ROOT
from .open_baseline import Engine

TRACE = 100
SEED = 718145
K = 32


def close(a, b, tol=1.e-9):
    if not abs(a-b) <= tol:
        raise AssertionError((a, b))
    return abs(a-b)


def inputs(path, ids):
    """Read only source metadata. Label by lexicographic order, not first occurrence."""
    cols = ['query_id', 'rollout_id', 'answer_canonical', 'correct', 'ell_tokens', 'finish_reason']
    file = pq.ParquetFile(path)
    tab = file.read(columns=cols, use_threads=False)
    keep = np.asarray(ids)[:, None]*64+np.arange(64)
    bank = tab.take(pa.array(keep.ravel()))
    def vec(key):
        return bank[key].to_numpy().reshape(len(ids), 64)
    assert (vec('query_id') == ids[:, None]).all()
    assert (vec('rollout_id') == np.arange(64)).all()
    keys = vec('answer_canonical')
    vote = np.full(keys.shape, -1, dtype=int)
    for i, row in enumerate(keys):
        labels = {v for v in row if v and v.strip() and v != '<none>'}
        lookup = {s:j for j,s in enumerate(sorted(labels))}
        vote[i] = [lookup.get(v, -1) for v in row]
    return vote, vec('correct') & (vote >= 0), vec('ell_tokens'), vec('finish_reason') == 'stop'


def target(g, y):
    c = Counter(v for v in g if v >= 0)
    if not c:
        return 0.
    top = max(c.values())
    s = [a for v,a in zip(g,y) if c[v] == top]
    return sum(s)/len(s)


def zero(good, fees, horizon):
    """Count unpaid marked slots directly, including grade-dependent fees."""
    neg = K-sum(good)
    if horizon == K or neg < horizon:
        return 0., sum(fees)
    chance = comb(neg, horizon)/comb(K, horizon)
    skipped = sum(t*comb(neg-1+a, horizon) for t,a in zip(fees,good))
    return chance, sum(fees)-skipped/comb(K,horizon)


def profiles(g, y, cost, truth, bank, index, checks):
    """Obtain early zero and one masses and unconditional expected bill."""
    result = {'full': (0., 0., float(sum(cost)))}
    for j, key in enumerate(bank.names):
        if key.startswith('zero'):
            e, paid = zero(y, cost, int(key[4:]))
            one = 0.
            checks['zero_horizons'] += 1
        elif key in ('combined', 'f2r'):
            full, e, one, _, paid, _ = alternate(g, y, cost, key == 'f2r')
            close(float(full), truth)
            e, one, paid = map(float, (e, one, paid))
            checks['alternate_counts'] += 1
        else:
            p = (screen.design(g,y,cost,16,'truncated') if key == 'truncated'
                 else score.panel(g,y,cost,key))
            e, one, paid = map(float, (p.early, p.bias+p.target*p.early, p.tokens))
        result[key] = (e-one, one, paid)
        close(bank.e[index,j], e)
        close(bank.b[index,j], one-truth*e)
        close(bank.R[index,j], one*(1-truth)**2+(e-one)*truth**2)
        close(bank.c[index,j], paid)
        checks['arm_profiles'] += 1
    return result


def outcomes(design, masses, truth):
    """Direct distribution of all exits, bypassing the matrix risk expression."""
    mode = design['kind']
    mix = {**design['weights'], 'full': max(0., design['full'])}
    early_ones = fsum(w*masses[k][1] for k,w in mix.items())
    completions = {k: w*(1.-z-o) for k,w in mix.items() for z,o,_ in [masses[k]]}
    total_complete = fsum(completions.values())
    done = {}
    if mode == 'pooled' and total_complete > 0:
        shared = (truth-early_ones)/total_complete
        done = {k:shared for k in mix}
    elif mode == 'active':
        leftover = truth-early_ones-truth*fsum(v for k,v in completions.items() if k != 'full')
        done = dict.fromkeys(mix, truth)
        done['full'] = leftover/mix['full']
    elif mode == 'separate':
        for k in mix:
            z,o,_ = masses[k]
            if z+o < 1.:
                done[k] = (truth-o)/(1.-z-o)
    else:
        done = dict.fromkeys(mix, truth)
    prob = [(fsum(w*masses[k][0] for k,w in mix.items()), 0.), (early_ones, 1.)]
    prob += [(p, done[k]) for k,p in completions.items() if p > 0]
    close(fsum(p for p,s in prob), 1.)
    mean = fsum(p*s for p,s in prob)
    if mode != 'raw':
        close(mean, truth)
    var = fsum(p*(s-mean)**2 for p,s in prob)
    bill = fsum(w*masses[k][2] for k,w in mix.items())
    return done, mean-truth, var, bill


class Draw:
    def __init__(self, u):
        self.u = u

    def random(self):
        return self.u


def trace(engine, rows, design, u, expected, checks, arm=None):
    """Forbid any reads beyond the independent first-hit reference."""
    if arm is None:
        mix = [('full', design['full']), *reversed(list(design['weights'].items()))]
        arm = next(k for j,(k,w) in enumerate(mix) if u < fsum(v for _,v in mix[:j+1]))
    labels = [str(k) if k >= 0 else None for k,_,_ in rows]
    early = None
    n = K
    if arm.startswith('asc') or arm == 'f2r':
        upstream = engine.f2r
        answer, n = (upstream.f2r(labels) if arm == 'f2r' else
                     upstream.adaptive_consistency(labels, int(arm[3:])/100))
        if n < K:
            early = rows[labels.index(answer)][1]
        checks['upstream_'+arm] += 1
    elif arm.startswith('zero'):
        horizon = int(arm[4:])
        if horizon < K and not any(s[1] for s in rows[:horizon]):
            early, n = 0., horizon
        if arm == 'zero16':
            ref = engine.run('zeros', iter(rows).__next__)
            assert ref.calls == n
            checks['existing_zeros'] += 1
    elif arm.startswith('combined') or arm == 'truncated':
        horizon = int(arm[8:]) if arm.startswith('combined') and arm[8:] else 16
        variant = 'truncated' if arm == 'truncated' else 'combined'
        val, n, paid, hit = screen.run(iter(rows).__next__, L=horizon, variant=variant)
        if hit:
            early = val
        assert paid == sum(t for _,_,t in rows[:n])
        checks['existing_'+arm] += 1
    elif arm != 'full':
        val, n, paid, hit = score.run(K, arm, iter(rows).__next__, Draw(.5), 0., method='raw')
        if hit:
            early = val
        checks['existing_'+arm] += 1
    index = 0
    def read():
        nonlocal index
        assert index < n
        index += 1
        return rows[index-1]
    obs = online.run(engine, read, Draw(u), design)
    assert obs.arm == arm and index == n == obs.calls
    assert obs.tokens == sum(t for _,_,t in rows[:n])
    assert (obs.reason == 'complete') == (n == K)
    close(obs.score, expected[arm] if n == K else early, 1.e-8)
    checks['stream_traces'] += 1
    checks['paths_'+obs.reason] += 1


def check_streams(engine, rows, bundle, policies, truth, rng, checks):
    stream = [rows[i] for i in rng.permutation(K)]
    for method, design in policies.items():
        done = bundle[method]
        trace(engine, stream, design, rng.random(), done, checks)
        if 0 < design['full'] < 1 and design['kind'] in ('active','pooled'):
            trace(engine, stream, design, 0., done, checks, 'full')
            checks['forced_'+design['kind']] += 1
    for key in ('four', 'veto2','veto4','veto5','truncated','zero1','zero31','zero32'):
        trace(engine, stream, {'kind':'raw','weights':{key:1.}}, .5, {key:truth}, checks, key)
    for h in online.CHECKPOINTS:
        key = f'combined{h}'
        val, n, paid, hit = screen.run(iter(stream).__next__, L=h)
        trace(engine, stream, {'kind':'pooled','weights':{key:1.}}, .5, {key:val}, checks, key)


def first_block(engine, arrays, cell, policies, rng, checks):
    d = price.extract(*arrays)
    summary = defaultdict(list)
    for i, panel in enumerate(zip(*arrays)):
        g, y, cost = (list(map(int, x)) for x in panel)
        truth = target(g,y)
        close(truth, d.y[i])
        masses = profiles(g,y,cost,truth,d,i,checks)
        bundle = {}
        for key, p in policies.items():
            done, bias, variance, bill = outcomes(p,masses,truth)
            summary[key].append((bias, variance, bill))
            bundle[key] = done
            checks['policy_distributions'] += 1
        if i < TRACE:
            check_streams(engine, list(zip(g,y,cost)), bundle, policies, truth, rng, checks)
            checks['stream_panels'] += 1
    max_gap = 0.
    for key, table in summary.items():
        ref = cell['methods'][key]
        bias, variance, tokens = np.array(table).T
        n = len(table)
        for k,value in [('bias_pp',100*bias.mean()),
                        ('rmse_pp',100*sqrt(max(0.,variance.sum()+bias.sum()**2))/n),
                        ('saving_pct',100*(1-tokens.sum()/cell['full_tokens']))]:
            max_gap = max(max_gap, close(ref[k], value))
        checks['saved_policy_metrics'] += 1
    return max_gap


def audit(args):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    src = args.reference.read_bytes()
    archive = json.loads(src)
    loc, files = price.paths(args)
    assert archive['files'] == files
    ids, split = price.indices(loc)
    assert split == archive['split'] and len(ids) == len(set(ids)) == 7000
    engine = Engine(data=args.data, cache=args.cache, offline=args.offline)
    rng = np.random.default_rng(SEED)
    result = dict(price_sha256=sha256(src).hexdigest(), asc=check_upstream.asc_data.REV,
                  f2r=check_upstream.REV, seed=SEED, split=split, models={},
                  scope='All archived full bills, target scores, net charges and primary paired differences. '
                        'All 14 policy metrics reconstructed by terminal outcome masses on first holdout '
                        'block (500 rows) per model, slot block and parser. Upstream traces on first 100 '
                        'of those rows. The two slot blocks and the two scoring modes reuse prompts. '
                        'Only F2R, combined and zero horizons have independent profile derivations.')
    totals = Counter()
    for model, saved in archive['models'].items():
        g,y,c,ok = inputs(loc[model],ids)
        assert saved['calibration_tokens'] == int(c[:1000,:32].sum())
        report = result['models'][model] = {}
        for phase, output in saved['blocks'].items():
            j = 32 if phase.endswith('32') else 0
            valid = ok[:,j:j+K] if phase.startswith('finished') else True
            a, b, t = (np.where(valid,g[:,j:j+K],-1), y[:,j:j+K] & valid, c[:,j:j+K])
            counts = Counter()
            for block, cell in enumerate(output['cells']):
                start = 1000+500*block
                arrays = tuple(x[start:start+500] for x in (a,b,t))
                assert cell['full_tokens'] == int(arrays[2].sum())
                truth = fsum(target(x.tolist(),r.tolist()) for x,r in zip(*arrays[:2]))
                close(cell['target_pct'], 100*truth/500)
                counts['full_blocks'] += 1
                if block == 0:
                    delta = first_block(engine, arrays, cell, saved['design'], rng, counts)
            for method, metrics in output['summary'].items():
                cells = output['cells']
                total = sum(z['full_tokens'] for z in cells)
                paid = sum(z['full_tokens']*(1-z['methods'][method]['saving_pct']/100) for z in cells)
                if method in ('pooled','active','asc_f2r_pool','zero_lp','tuned_raw'):
                    paid += saved['calibration_tokens']
                close(metrics['net_saving_pct'], 100*(1-paid/total))
                counts['net_costs'] += 1
            totals.update(counts)
            report[phase] = dict(counts, max_abs_metric_gap_pp=delta)
            print(model,phase,delta,flush=True)
    for mode in ('original','finished'):
        gains = []
        for i in range(split['blocks']):
            scores = [m['blocks'][mode+k]['cells'][i]['methods']
                      for m in archive['models'].values() for k in ('0','32')]
            gains.append(fsum(r['pooled']['saving_pct']-r['active']['saving_pct'] for r in scores)/4)
        close(archive[mode]['mean_gain_pp'], fsum(gains)/len(gains))
        bootstrap = np.random.default_rng(18291).choice(gains, (10000,len(gains))).mean(1)
        lo, hi = np.percentile(bootstrap,[2.5,97.5])
        for u,v in zip(archive[mode]['paired_95_pct'], (lo,hi), strict=True):
            close(u,v)
    result['totals'] = totals
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/maj')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--reference', type=Path, default=ROOT/'results/maj/price_transfer.json')
    parser.add_argument('--out', type=Path, default=ROOT/'results/maj/price_checks.json')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    result = audit(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['totals'])
