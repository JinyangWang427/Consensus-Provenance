"""Replay prespecified fixed-judge selection policies with prompt and worker reweighting."""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from estimation import panel_draws
from forecast import split
from prepare import binary_benchmarks, check_inputs, digest, split_hash
from reddit_evaluate import read_scores
from retained_baselines import coefficients


def enumerate_identity():
    """Exhaust the extreme exchangeable vote laws, U supporters of a fixed judge."""
    cases = 0
    for n in range(3, 18, 2):
        m = n//2
        a = Fraction(m,n)
        for u in range(n+2):
            for delta in (0, a/2, a, -a):
                err = minority = Fraction(0)
                for future, count in ((0,n+1-u), (1,u)):
                    if not count:
                        continue
                    p = Fraction(count,n+1)
                    k = u-future
                    j = min(k,n-k)
                    keep = (a + delta*(1 if k>m else -1)) if j==m else 1
                    err += p * keep * (future != int(k>m))
                    minority += p*Fraction(j,n)
                if err!=minority:
                    raise ArithmeticError((n,u,delta,err,minority))
                cases += 1
    return cases


def load(data, public):
    check_inputs(public)
    source = defaultdict(list)
    index = {}
    for line in (data/'independent-source.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['dataset']=='Reddit' and row['mode']=='reserved' and row['source'][0]>=5:
            source[split(row['group'])].append(row)
            index[row['item']] = row
    votes = {}
    held = json.loads((data/'audit-counts.json').read_text())
    for name, group, k, v in binary_benchmarks(public):
        if name!='Reddit':
            continue
        key = digest('Reddit\0reserved\0'+k)
        if key in index:
            ballot = {w:y for w,y in v.items() if split_hash('reserved-worker:'+w)%3==0}
            src = [y for w,y in v.items() if w not in ballot]
            if ([len(ballot),sum(ballot.values())] != held[key] or group!=index[key]['group'] or
                    [len(src),sum(src)] != list(index[key]['source'])):
                raise ValueError('Inconsistent archived votes')
            votes[key] = ballot
    if set(index)!=set(votes):
        raise ValueError('Missing reserved ballots')
    return source, votes


def signed_optimum(h):
    """Post hoc diagnostic. Optimize coverage over all identifiable signed rules.

    Index k counts votes in the judge's direction, integrating model ties fairly.
    This only uses source ballot histograms and does not choose our tested rule.
    """
    np.testing.assert_allclose(h.sum(), 1., rtol=0, atol=1e-12)
    fit = linprog(-h, A_eq=[[1,-5,10,10,-5,1]], b_eq=[0.], bounds=(0.,1.))
    if not fit.success:
        raise ArithmeticError(fit.message)
    wide = h[0]+h[1]+h[4]+h[5]
    best_wide = wide+.8*max(h[2:4])
    best = best_wide+sum(max(0., max(h[2:4])/10-p) for p in (h[0],h[5]))
    np.testing.assert_allclose(best, -fit.fun, rtol=0, atol=1e-12)
    return {'signed_source_mass':h.tolist(), 'optimal_coverage':float(best),
            'optimal_wide_preserving_coverage':float(best_wide), 'lp_accept':fit.x.tolist(),
            'optimal_minus_guided':float(best-(wide+.8*h[3]))}


def compare(rows, train, votes, scores, seed):
    """Mass columns are wide, narrow, aligned narrow and opposed narrow.
    A tied model score puts half of each narrow outcome on either side.
    """
    methods = coefficients(train)
    k = np.arange(6)
    j = np.minimum(k,5-k)
    mass = np.stack([panel_draws(*r['source'],5) for r in rows])
    signs = np.sign([scores[r['item']] for r in rows])
    if not np.isfinite(signs).all():
        raise ValueError('Invalid model scores')
    alignment = .5 + .5*signs[:,None]*np.sign(k-2.5)
    wide = mass*(j<2)
    narrow = mass*(j==2)
    panels = np.stack([wide, narrow, narrow*alignment, narrow*(1-alignment)], axis=1)
    total = panels.sum(axis=2)
    winner_yes = panels[:,:,3:].sum(axis=2)
    guided = wide + .8*narrow*alignment
    # All predictors below use sources only. The first column is joint disagreement.
    forecast = np.column_stack([mass @ (j/5)] + [guided @ methods[m][j] for m in
                                ('vote_share','ordinary_LOO_random_tie','crossfit_beta_binomial')])
    prompts = sorted({r['group'] for r in rows})
    workers = sorted({w for r in rows for w in votes[r['item']]})
    gp = {v:i for i,v in enumerate(prompts)}
    wp = {v:i for i,v in enumerate(workers)}
    groups = np.array([gp[r['group']] for r in rows])
    sizes = np.bincount(groups)
    direction = (.5 + .5*signs)[:,None]
    signed = mass*direction + mass[:,::-1]*(1-direction)
    optimum = signed_optimum((signed/sizes[groups,None]).sum(axis=0)/len(prompts))
    ratings = [(i,wp[w],v) for i,r in enumerate(rows) for w,v in votes[r['item']].items()]
    ii, ww, yy = zip(*ratings)
    shape = (len(rows),len(workers))
    yes = csr_matrix((yy,(ii,ww)),shape=shape)
    counts = csr_matrix((np.ones(len(yy)),(ii,ww)),shape=shape)

    def batch(pw, tw):
        weight = (pw/pw.sum(axis=0))[groups]/sizes[groups,None]
        b = (yes@tw)/(counts@tw)
        # Hit mass equals P(winner=B)*b + P(winner=A)*(1-b).
        hits = winner_yes.T @ (weight*b) + (total-winner_yes).T @ (weight*(1-b))
        w, c, aligned, opposed = total.T @ weight
        wh, ch, ah, oh = hits
        d0, h0 = w+.4*c, wh+.4*ch
        d, h = w+.8*aligned, wh+.8*ah
        matched = .8*aligned/c
        dm, hm = w+matched*c, wh+matched*ch
        du, hu = w+aligned, wh+ah
        np.testing.assert_allclose(dm, d, rtol=0,atol=1e-12)
        np.testing.assert_allclose(d-d0,.4*(aligned-opposed),rtol=0,atol=1e-12)
        np.testing.assert_allclose(d-h-(d0-h0),.4*((aligned-ah)-(opposed-oh)),rtol=0,atol=1e-12)
        err, raw, loo, beta = forecast.T @ weight
        return {'symmetric_coverage':d0, 'symmetric_support':h0/d0, 'symmetric_error_mass':d0-h0,
                'narrow_aligned_fraction':aligned/c, 'guided_coverage':d,
                'coverage_change':d-d0, 'guided_error_mass':d-h, 'error_mass_change':d-h-(d0-h0),
                'guided_support':h/d, 'support_change':h/d-h0/d0,
                'matched_narrow_rate':matched, 'matched_support':hm/dm,
                'guided_minus_matched_support':h/d-hm/dm,
                'unthinned_coverage':du, 'unthinned_support':hu/du,
                'unthinned_error_mass':du-hu, 'unthinned_error_mass_change':du-hu-(d0-h0),
                'guided_forecast':1-err/d, 'forecast_error':1-err/d-h/d,
                'raw_error':(raw-h)/d, 'loo_error':(loo-h)/d, 'beta_error':(beta-h)/d}

    point = batch(np.ones((len(prompts),1)),np.ones((len(workers),1)))
    np.testing.assert_allclose(point['guided_coverage']+optimum['optimal_minus_guided'],
                               optimum['optimal_coverage'], rtol=0,atol=1e-12)
    rng = np.random.default_rng(seed)
    boot = defaultdict(list)
    for _ in range(30):
        draws = batch(rng.exponential(size=(len(prompts),100)),rng.exponential(size=(len(workers),100)))
        for name, values in draws.items():
            boot[name].extend(values)
    return {'pairs':len(rows),'prompts':len(prompts),'workers':len(workers),'model_ties':int((signs==0).sum()),
            'posthoc_signed_coverage_check':optimum,
            'metrics':{k:{'estimate':float(v[0]), 'crossed_95':np.quantile(boot[k],[.025,.975]).tolist()}
                       for k,v in point.items()}}


def run(data, public, refs):
    cases = enumerate_identity()
    rows, votes = load(data,public)
    audit = json.loads((data/'retention_audit.json').read_text())
    output = {}
    for fold, prefix in ((0,'reddit-fold0-'),(1,'reddit-')):
        ref = audit[f'Reddit/reserved/fold{fold}']['point']
        for judge in ('qwen','sky'):
            scores = read_scores(refs/(prefix+judge+'.jsonl.gz'))
            result = compare(rows[fold],rows[1-fold],votes,scores,812041+fold)
            metrics = result['metrics']
            np.testing.assert_allclose([metrics['symmetric_coverage']['estimate'],metrics['symmetric_support']['estimate']],
                                       [ref['coverage'],ref['observed']],rtol=0,atol=1e-12)
            output[f'fold{fold}/{judge}'] = result
    return {'scope':'Retrospective on two dependent Reddit folds. Ranges reweight prompts and reserved workers '
                    'with source pools and fitted priors fixed. Differences and rates are on a 0 to 1 scale.',
            'protocol':'study/guided_protocol.md','exchangeable_configurations_and_rules':cases,
            'replicates':3000,'cohorts':output}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--public',type=Path,required=True)
    parser.add_argument('--refs',type=Path,default=Path('results'))
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    a.out.write_text(json.dumps(run(a.data,a.public,a.refs),indent=2,allow_nan=False)+'\n')
