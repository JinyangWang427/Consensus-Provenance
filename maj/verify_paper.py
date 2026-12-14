"""Check archived paper evidence without a GPU, network or third-party packages.

Run python3 -B -m maj.verify_paper. Recomputes numerical summaries and sign
statistics from stored conditions. It cannot reconstruct individual response
pools, Monte Carlo paths or exact bootstrap quantiles from these aggregates.
"""
import ast
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite, prod, sqrt
from pathlib import Path
from statistics import fmean as mean

from . import holdout_verify, verify_transfer

MAJ = Path(__file__).resolve().parent
DATA = MAJ.parent/'results'/'maj'
MODELS = ('qwen', 'llama')
GOALS = ('budget40', 'error045')


def read(name):
    return json.loads((DATA/f'{name}.json').read_bytes())


def digest(name):
    path = MAJ/name if '.' in name else DATA/f'{name}.json'
    return sha256(path.read_bytes()).hexdigest()


def literal(module, key):
    """Read an upstream pin without importing the data-loading module."""
    tree = ast.parse((MAJ/f'{module}.py').read_text())
    node, = [n for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == key for t in n.targets)]
    return ast.literal_eval(node.value)


def close(x, y):
    assert isfinite(x) and isfinite(y) and isclose(x, y, rel_tol=1e-9, abs_tol=1e-10), (x, y)


def rms(values):
    return sqrt(mean(v*v for v in values))


def metrics(rows, summary):
    """Equal-weight conditions. Token-weighted net costs are checked separately."""
    assert rows and all(0 <= r['saving_pct'] <= 100 and r['rmse_pp'] >= 0 for r in rows)
    close(mean(r['saving_pct'] for r in rows), summary['saving_pct'])
    close(rms(r['rmse_pp'] for r in rows), summary['rmse_pp'])
    if 'passed' in summary:
        assert sum(r['rmse_pp'] <= .5 and r['saving_pct'] >= 25 for r in rows) == summary['passed']
    if 'native_mc_bias_pp' in summary:
        for k in ('native_mc_bias_pp', 'tail_gt_half_pct'):
            close(mean(r[k] for r in rows), summary[k])
        close(rms(r['native_mc_rmse_pp'] for r in rows), summary['native_mc_rmse_pp'])
        # Cross-check the direct PPAT simulations against martingale variance.
        assert abs(summary['native_mc_bias_pp']) <= 7*summary['native_mc_bias_se_pp']+1e-10
        assert abs(summary['native_mc_rmse_pp']**2-summary['rmse_pp']**2) <= (
            7*(summary['native_mc_mse_se_pp2']+2*summary['rmse_pp']*summary['mc_se_rmse_pp'])+1e-10)


def size_record(row, n):
    assert row['n'] == n and 0 <= row['never_complete'] <= n
    pair, penalty = row['pair'], row['mean_penalty']
    assert row['mean_R'] >= 0 and penalty >= 0
    if pair > 0:
        close(row['crossover'], 1+penalty/pair)
    else:
        assert row['crossover'] is None
    assert {'1', '500', str(n)} <= row['subsets'].keys()
    for size, rec in row['subsets'].items():
        k = int(size)
        assert 1 <= k <= n
        close(rec['raw'], 100*sqrt((row['mean_R']+(k-1)*pair)/k))
        close(rec['corrected'], 100*sqrt((row['mean_R']+penalty)/k))


def sizes(price, lite):
    data = read('size_effect')
    assert data['split'] == price['split']
    rows, curves = [], []
    for model in MODELS:
        bank = data['models'][model]
        assert len(bank) == 6
        for start in (0, 32):
            for k in (16, 24, 32):
                curve = bank[f'{start}_{k}']
                size_record(curve, 6000)
            curves.append(curve)
            ref = price['models'][model]['blocks'][f'original{start}']['cells']
            blocks = curve['blocks']
            assert len(blocks) == len(ref) == 12
            close(curve['target_pct'], mean(c['target_pct'] for c in ref))
            close(curve['bias_pp'], mean(c['bias_pp'] for c in blocks))
            close(curve['saving_pct'], sum(b['saving_pct']*r['full_tokens'] for b,r in zip(blocks,ref))
                  /sum(r['full_tokens'] for r in ref))
            for block, reference in zip(blocks, ref):
                method = reference['methods']['combined']
                close(block['corrected'], method['rmse_pp'])
                close(block['saving_pct'], method['saving_pct'])
                close(block['raw']**2-block['corrected']**2,
                      block['bias_pp']**2-block['variance_cost_pp2'])
            summary = curve['subsets']['6000']
            close(summary['raw']**2, curve['bias_pp']**2+
                  sum(c['raw']**2-c['bias_pp']**2 for c in blocks)/12**2)
            close(summary['corrected'], rms(c['corrected'] for c in blocks)/sqrt(12))
            rows.extend(blocks)
    paired = data['paired']
    for name in ('raw', 'corrected'):
        close(rms(r[name] for r in rows), paired[name])
    close(paired['reduction'], paired['raw']-paired['corrected'])
    assert paired['bootstrap_95'][0] < paired['reduction'] < paired['bootstrap_95'][1]
    assert sum(r['raw'] > r['corrected'] for r in rows) == paired['lower']
    external = list(lite['size_diagnostic'].values())
    for rec in external:
        size_record(rec, 3500)
    for name, bank in [('PRICE', curves), ('SuperGPQA', external)]:
        cross = 1+mean(r['mean_penalty'] for r in bank)/mean(r['pair'] for r in bank)
        print(f'{name} subset crossover {cross:.2f}')
    return rows


def gain(price_rows, external):
    data = read('gain')
    draws = data['draws_per_condition']
    assert draws == 4096
    # Independent exact enumeration of the observable difference estimator.
    cases = [[(.2,1,1),(.5,0,0),(.3,1,8/3)],[(.4,1,1),(.6,0,-2/3)],[(1.,0,0)]]
    direct = observed = 0.
    for events in product(*cases):
        p, raw, adj = zip(*events)
        d = [r-a for r,a in zip(raw,adj)]
        observed += prod(p)*(sum(d)**2-2*sum(v*v for v in d))/len(d)**2
        direct += prod(p)*((mean(raw)-1/3)**2-(mean(adj)-1/3)**2)
    close(observed, direct)
    close(data['enumerated'], direct)
    pairs = {'price': [(r['raw'],r['corrected']) for r in price_rows]}
    for source, obj in external.items():
        pairs[source] = [(r['methods']['raw']['rmse_pp'],r['methods']['combined']['rmse_pp'])
                         for r in obj['conditions']['published']]
    for key, values in pairs.items():
        block = data['sources'][key]
        cells, s = block['cells'], block['summary']
        assert len(values) == len(cells) == s['conditions']
        correct, truth = [], []
        for (raw, adj), r in zip(values, cells):
            delta = raw**2-adj**2
            close(delta, r['delta_mse_pp2'])
            assert delta != 0 and delta*r['delta_mse_pp2'] > 0
            truth.append(delta)
            p = [r['predict_'+x] for x in ('gain','loss','tie')]
            close(sum(p), 1.)
            assert all(0 <= v <= 1 and (v*draws).is_integer() for v in p)
            correct.append(p[0] if delta > 0 else p[1])
            close(r['sd_pp2']/sqrt(draws), r['mc_se_pp2'])
            assert abs(delta-r['mean_estimated_pp2']) <= 7*r['mc_se_pp2']+1e-10
        wins = sum(v > 0 for v in truth)
        assert wins == s['positive_truth']
        close(mean(truth), s['truth_pp2'])
        close(mean(correct), s['correct_sign'])
        close(max(wins,len(cells)-wins)/len(cells), s['majority_sign_accuracy'])
        close(mean(c['predict_tie'] for c in cells), s['abstain'])
        close(mean(c['sd_pp2'] for c in cells), s['mean_within_sd_pp2'])
        close(mean(c['mean_estimated_pp2'] for c in cells), s['estimated_pp2'])
        close(rms(c['mc_se_pp2'] for c in cells)/sqrt(len(cells)), s['mean_mc_se_pp2'])
        print(f'{key} correction improves {wins}/{len(values)}, diagnostic sign {mean(correct):.2%}')


def holdouts():
    out = {}
    for source in ('lite', 'trace'):
        holdout_verify.verify(source)
        obj = out[source] = read('holdout_'+source)
        totals = sum((Counter(x) for x in obj['audit'].values()),Counter())
        assert totals == Counter(obj['audit_totals'])
        for kind, cells in obj['conditions'].items():
            for field in ('task','model'):
                by = obj['summaries'][kind][field]
                assert set(by) == {c[field] for c in cells}
                for label, rec in by.items():
                    rows = [r for r in cells if r[field] == label]
                    assert len(rows) == rec['conditions']
                    for key, summary in rec['methods'].items():
                        metrics([c['methods'][key] for c in rows], summary)
            diff = [r['methods']['raw']['rmse_pp']-r['methods']['combined']['rmse_pp'] for r in cells]
            overall = obj['summaries'][kind]['overall']
            assert overall['lower'] == sum(x>1e-10 for x in diff)
            assert overall['higher'] == sum(x< -1e-10 for x in diff)
            assert overall['tied'] == sum(abs(x)<=1e-10 for x in diff)
    assert len(set(out['lite']['unused_uuids'])) == 100
    assert out['lite']['evalscope_sha256'] == literal('holdout','DIGEST')
    return out


def random_sampling(row, reference):
    n,m,f = row['n'],row['m_lower'],row['probability_upper']
    assert n == 500 and 1 <= m < n and 0 <= f < 1
    close(row['expected_draws'], m+f)
    close(row['saving_pct'], 100*(1-(m+f)/n))
    close(row['saving_pct'], reference['methods']['combined']['saving_pct'])
    close(row['combined_rmse_pp'], reference['methods']['combined']['rmse_pp'])
    close(row['full_pct'], reference['target_pct'])
    def risk(size):
        return 1e4*row['variance_Y']*(1/size-1/n)
    close(row['srs_rmse_pp']**2,(1-f)*risk(m)+f*risk(m+1))
    need = row['min_fixed_m_at_half']
    assert risk(need) <= .25+1e-12 and risk(need-1) > .25
    close(row['srs_saving_pct_at_half'],100*(1-need/n))


def srs_summary(rows, summary):
    assert summary['conditions']==len(rows)
    for field, key in [('mean_draws','expected_draws'), ('mean_saving_pct','saving_pct'),
                       ('srs_mean_saving_pct_at_half','srs_saving_pct_at_half'),
                       ('srs_mean_fixed_m_at_half','min_fixed_m_at_half')]:
        close(summary[field],mean(r[key] for r in rows))
    for k in ('srs','combined'):
        close(summary[k+'_rms_pp'],rms(r[k+'_rmse_pp'] for r in rows))
    assert summary['combined_lower_rmse']==sum(r['combined_rmse_pp']<r['srs_rmse_pp'] for r in rows)


def paired_difference(left, right, rec):
    for key, field in [('saving','saving_pct'), ('rmse','rmse_pp')]:
        value = left[field]-right[field]
        close(value,rec[key]['delta_pp'])
        lo,hi = rec[key]['percentile95_pp']
        assert lo <= value <= hi


def price_costs(price):
    charged = {'pooled','active','asc_f2r_pool','tuned_raw','zero_lp'}
    for kind in ('original','finished'):
        gains = [[] for _ in range(price['split']['blocks'])]
        for model in MODELS:
            obj = price['models'][model]
            for start in (0,32):
                block = obj['blocks'][kind+str(start)]
                rows = block['cells']
                for group,r in zip(gains,rows,strict=True):
                    methods = r['methods']
                    group.append(methods['pooled']['saving_pct']-methods['active']['saving_pct'])
                for k,s in block['summary'].items():
                    saved = sum(r['methods'][k]['saving_pct']*r['full_tokens'] for r in rows)
                    fee = obj['calibration_tokens'] if k in charged else 0
                    close((saved-100*fee)/sum(r['full_tokens'] for r in rows),s['net_saving_pct'])
        for group,ref in zip(gains,price[kind]['per_group_gain_pp'],strict=True):
            close(mean(group),ref)
        lo,hi = price[kind]['paired_95_pct']
        assert lo <= price[kind]['mean_gain_pp'] <= hi


def active_checks(price):
    for name in ('price_srs','price_phase2','cost_opt','ppat','ppat_adaptive'):
        obj = read(name)
        pp = name.startswith('ppat')
        assert obj['split'] == price['split']
        assert obj['ref_sha256' if pp else 'reference_sha256'] == digest('price_transfer')
        assert set(obj['models']) == set(MODELS)
        if pp:
            assert obj['source']['sha256'] == literal('ppat','SHA')
            assert literal('ppat','REV') in obj['source']['url']
            assert obj['n_fit']+obj['n_val'] == obj['split']['calibration']
            assert obj['small']['max_moment_discrepancy'] < 1e-12 and obj['small']['orders'] == 120
            assert obj['native_estimates'] == 48*obj['paths_per_cell']*len(obj['summary'])
            if name == 'ppat_adaptive':
                assert obj['small']['prefix_checks'] == 256*30
        if name == 'cost_opt':
            assert obj['glide_sha256'] == literal('cost_opt','GLIDE_SHA')
        all_rows, checks = [], 0
        for model, rec in obj['models'].items():
            base = price['models'][model]
            if 'calibration_tokens' in rec:
                assert rec['calibration_tokens'] == base['calibration_tokens']
            cells = rec['cells']
            assert len(cells)==24
            if pp:
                selected = rec['chosen']
                assert set(selected) == set(obj['summary'])
                assert all(r in rec['tuning'] and 1<=r['m']<=500 for r in selected.values())
                checks += len({(r['k'],r['method']) for r in selected.values()})*24*500
            rows = []
            for i, cell in enumerate(cells):
                start,j = 32*(i//12),i%12
                assert (start,j) == (cell['start'],cell['index'])
                src = base['blocks']['original'+str(start)]['cells'][j]
                assert src['full_tokens'] == cell['full_tokens']
                if name == 'price_srs':
                    random_sampling(cell, src)
                    rows.append(cell)
                else:
                    methods = cell['metrics'] if pp else cell.get('methods',cell)
                    for k in obj['summary']:
                        r = methods[k]
                        if 'asi_abs_diff' in r:
                            assert r['asi_abs_diff'] < 1e-12
                        if 'tokens' in r:
                            close(r['tokens'],cell['full_tokens']*(1-r['saving_pct']/100))
                    rows.append(methods)
            all_rows.extend(rows)
            if name == 'price_srs':
                srs_summary(rows,rec['summary'])
                continue
            for k, summary in rec['summary'].items():
                metrics([r[k] for r in rows], summary)
                bills = [c['full_tokens'] for c in cells[:12]]
                saved = sum(v*r[k]['saving_pct'] for v,r in zip(bills,rows[:12]))
                close((saved-100*base['calibration_tokens'])/sum(bills),
                      summary['first_6000_net_saving_pct' if pp else 'net_first6000_saving_pct'])
        if pp:
            assert obj['upstream_draw_checks']==checks
        if name == 'price_srs':
            srs_summary(all_rows,obj['summary'])
        else:
            for k, summary in obj['summary'].items():
                metrics([r[k] for r in all_rows], summary)
    audit = read('cost_opt_checks')
    for k in ('cost_opt','price_phase2'):
        assert audit[k+'_sha256'] == digest(k)
    ref = read('price_srs')['summary']
    left = dict(saving_pct=ref['mean_saving_pct'],rmse_pp=ref['combined_rms_pp'])
    policies = read('cost_opt')['summary']
    assert audit['paired'].keys() == policies.keys()
    for k,summary in policies.items():
        paired_difference(left,summary,audit['paired'][k])
    assert audit['scalar_adaptive_paths'] == 48*500*2*2
    assert audit['glide_max_abs_diff'] < 1e-12 and max(audit['phase2_max_diff_pp'].values()) < 1e-8


def lite_controls(lite):
    cal, active, checks = map(read,('holdout_cal','cost_opt_lite','cost_opt_lite_checks'))
    assert active['reference_sha256'] == cal['holdout_lite_sha256'] == digest('holdout_lite')
    assert cal['plan_sha256'] == digest('holdout_cal_protocol.md')
    assert active['protocol_sha256'] == digest('cost_opt_lite_protocol.md')
    for key in ('holdout_cal','cost_opt_lite'):
        assert checks[key+'_sha256'] == digest(key)
    assert active['glide_sha256'] == literal('cost_opt','GLIDE_SHA')
    assert active['ppat'] == read('ppat_adaptive')['source']
    assert active['fit']+active['val'] == len(lite['unused_uuids'])
    ref = {(r['model'],r['start'],r['group']):r for r in lite['conditions']['published']}
    fitted = {'pooled','active','tuned_raw'}
    draws = 0
    assert active['models'].keys()==cal['models'].keys()
    for model, rec in cal['models'].items():
        ctl = active['models'][model]
        assert rec['calibration_tokens'] == ctl['calibration_tokens'] > 0
        draws += len({r['k'] for r in ctl['selected']['ppat'].values()})*14*500
        for k in fitted:
            pol = rec['policies'][k]
            close(sum(pol['weights'].values())+pol['full'],1.)
            assert pol['calibration']['rmse_pp'] <= .45001
        for i,(a,b) in enumerate(zip(rec['conditions'],ctl['cells'],strict=True)):
            key = model,32*(i//7),i%7
            src = ref.pop(key)
            for r in (a,b):
                assert key==(r['model'],r['start'],r['group']) and src['full_tokens']==r['full_tokens']
            close(a['target_pct'],src['target_pct'])
            assert a['cal_tokens']==rec['calibration_tokens']
            for k in ('combined','asc90','asc95','f2r'):
                for field in ('rmse_pp','bias_pp','saving_pct'):
                    close(a['methods'][k][field],src['methods'][k][field])
            for k in ('veto4','veto5'):
                assert a['methods'][k]['bias_pp']==0
                close(a['methods'][k]['saving_pct'],a['methods'][k+'_raw']['saving_pct'])
            for k in GOALS:
                assert b['methods']['adaptive_'+k]['asi_abs_diff'] < 1e-11
    assert not ref and draws == active['ppat_draw_checks']
    for obj, field in [(cal,'conditions'),(active,'cells')]:
        for method, summary in obj['summary'].items():
            rows, first, blocks = [], [], []
            for rec in obj['models'].values():
                fee = rec['calibration_tokens'] if obj is active or method in fitted else 0
                cells = rec[field]
                assert len(cells) == 14
                stats = [r['methods'][method] for r in cells]
                metrics(stats, rec['summary'][method])
                rows.extend(stats)
                first.extend(v['saving_pct']-100*fee/r['full_tokens'] for r,v in zip(cells,stats))
                for idx in (0,7):
                    block = cells[idx:idx+7]
                    spent = sum(r['full_tokens'] for r in block)
                    saved = sum(r['full_tokens']*r['methods'][method]['saving_pct'] for r in block)
                    blocks.append((saved-100*fee)/spent)
            metrics(rows,summary)
            net = checks['net'][method] if obj is active else summary
            close(mean(first),net['net_once_500_pct'])
            close(mean(blocks),net['net_once_3500_pct'])
    for left, pairs in checks['paired'].items():
        for right, pair in pairs.items():
            paired_difference(cal['summary'][left],active['summary'][right],pair)


def main():
    if not __debug__:
        raise RuntimeError('Run without -O to enable archive assertions')
    verify_transfer.check()
    price = read('price_transfer')
    external = holdouts()
    rows = sizes(price,external['lite'])
    gain(rows,external)
    price_costs(price)
    active_checks(price)
    lite_controls(external['lite'])
    from . import verify_extensions
    verify_extensions.check()
    print('Verified archived summaries, paired gains, upstream pins and calibration bills.')


if __name__ == '__main__':
    main()
