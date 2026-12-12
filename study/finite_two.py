"""Single-release retrospective replay of three five-voter policies.

Run after study/curve_replay.py. Score one realized panel, release coin and
reserved pair per item. Also integrate out the reserved pair alone to isolate
the effect of sampling source ballots and selecting items.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from curve_replay import ROOT, close, policies
from full_panel import project, rows
from panel_transfer import predict, read
from wiki_forecast import predictors

REPS = 2000
SEEDS = {'Wikimedia/all': 830427, 'Reddit/official/validation': 830428}
RULES = ('exact', 'budget_0.0025', 'full')


def summary(x):
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                q95=float(np.quantile(x, .95)),
                central95=np.quantile(x, [.025, .975]).tolist())


def score(pred, fitted, reference):
    def tv(f):
        return np.abs(f-reference).sum(axis=1)/2
    a,b = tv(pred),tv(fitted)
    return dict(tv=summary(a), beta_tv=summary(b), tv_minus_beta=summary(a-b))


def counts(values, weights):
    """Weighted frequencies of the categories 0, 1 and 2 in each row."""
    return np.column_stack([(weights*(values==j)).sum(axis=1) for j in range(3)])


def simulate(eligible, held, rules, seed):
    # Keep every item and its original pre-release weight throughout the run.
    groups, idx, sizes = np.unique([r['group'] for r in eligible],return_inverse=True,
                                   return_counts=True)
    weights = 1/(len(groups)*sizes[idx])
    close(np.bincount(idx, weights),np.full(len(groups),1/len(groups)))
    n, y = np.array([r['source'] for r in eligible]).T
    m, a = np.array([held[r['item']] for r in eligible]).T
    if np.any(n<5) or np.any(m<2):
        raise ValueError('Insufficient ballots')
    # The reserved yes count in a uniform pair is hypergeometric. For a
    # source yes majority the number of opponents is two minus that count.
    b = m-a
    den = m*(m-1)
    all_yes, split, all_no = a*(a-1)/den, 2*a*b/den, b*(b-1)/den
    close(all_yes+split+all_no, 1.)
    rng = np.random.default_rng(seed)
    masses = {r:[] for r in RULES}
    for start in range(0,REPS,25):
        shape = (min(REPS-start,25),len(n))
        k = rng.hypergeometric(y,n-y,5,size=shape)
        j = np.minimum(k,5-k)
        coin = rng.random(shape)
        yes = rng.hypergeometric(a,b,2,size=shape)
        dissent = np.where(k>=3,2-yes,yes)
        zero = np.where(k>=3,all_yes,all_no)
        two = np.where(k>=3,all_no,all_yes)
        for name in RULES:
            keep = coin < np.asarray(rules[name]['policy'])[j]
            weight = weights*keep
            margins = counts(j,weight)
            fixed = np.column_stack([(weight*x).sum(1) for x in (zero,split,two)])
            sampled = counts(dissent,weight)
            masses[name].append(np.column_stack([margins,fixed,sampled]))
    return {name:np.concatenate(values) for name,values in masses.items()}


def evaluate(masses, rule, integrated, q, beta):
    margins, fixed, sampled = np.split(masses,3,axis=1)
    coverage = margins.sum(axis=1)
    close(fixed.sum(1),coverage)
    close(sampled.sum(1),coverage)
    if np.any(coverage<=0):
        raise ArithmeticError('Empty release')
    # Compare the averages of the *unnormalized* simulated masses against
    # independent exact integration. A ratio of averages is different from
    # an average of ratios when the retained batch size varies.
    s = np.asarray(rule['policy'])
    expected = np.asarray(integrated['observed'])*integrated['coverage']
    target = np.r_[q*s,expected,expected]
    deviations = np.abs(masses.mean(0)-target)
    se = masses.std(axis=0,ddof=1)/np.sqrt(REPS)
    if np.any(deviations>8*se+1.e-11):
        raise ArithmeticError('Simulated masses disagree with exact integration')
    # Only the actually released margin histogram is used by either model.
    # Undo the release factors on the rows of the pre-release linear map.
    table = np.asarray(rule['decoder'])/s[:,None]
    close(table.sum(1),1.)
    close((q*s)@table/integrated['coverage'],integrated['unprojected'])
    close((q*s)@beta/integrated['coverage'],integrated['beta_predicted'])
    retained = margins/coverage[:,None]
    raw = retained@table
    pred, fitted = project(raw), retained@beta
    if rule['worst_tv']==0:
        close(pred,retained)
    return dict(coverage=summary(coverage), max_abs_mass_gap=float(deviations.max()),
                fraction_outside_simplex=float((raw < -1e-12).any(1).mean()),
                integrated_tv=integrated['tv'], integrated_beta_tv=integrated['beta_tv'],
                all_reserved_pairs=score(pred,fitted,fixed/coverage[:,None]),
                one_reserved_pair=score(pred,fitted,sampled/coverage[:,None]))


def run(data,dpo,packets,wiki,results):
    rules = policies(read(results/'coverage_curve.json'))
    reference = read(results/'curve_replay.json')['cohorts']
    cohorts = {}
    for key,test,train,held,alpha in rows(data,dpo,packets,wiki):
        if key not in SEEDS:
            continue
        if {r['group'] for r in test} & {r['group'] for r in train}:
            raise ValueError('Overlapping training prompts')
        if alpha is None:
            alpha,_,_ = predict([(r['group'],r['source']) for r in train])
        beta = predictors(alpha)['fitted_beta']
        eligible = sorted((r for r in test if held[r['item']][0]>=2),key=lambda r:r['item'])
        ref = reference[key]
        close(alpha,ref['beta_alpha'])
        close(len(eligible),ref['pairs'])
        close(len({r['group'] for r in eligible}),ref['prompts'])
        masses = simulate(eligible,held,rules,SEEDS[key])
        if np.any(np.diff([masses[k][:,:3].sum(1) for k in RULES],axis=0)<-1e-11):
            raise ArithmeticError('Paired releases must be nested')
        q = np.asarray(ref['histogram'])
        scores = {k:evaluate(masses[k],rules[k],ref['rules'][k],q,beta) for k in RULES}
        cohorts[key] = dict(items=len(eligible), prompts=ref['prompts'], beta_alpha=alpha,
                            source_ballots=sum(r['source'][0] for r in eligible),
                            reserved_ballots=sum(held[r['item']][0] for r in eligible),
                            seed=SEEDS[key], rules=scores)
    if set(cohorts)!=set(SEEDS):
        raise ValueError('Missing cohort')
    return dict(
        scope='Post hoc variation over random draws from the fixed archives. '
              'No resampling of items, prompts, worker pools or fitted priors. '
              'Quantiles describe individual simulated releases, not confidence bounds.',
        sampling='One uniform subset of five distinct source voters per item and one independent '
                 'uniform release draw. The same draws and reserved pair are shared across policies. '
                 'Equal pre-release weight per prompt, then per eligible item within prompt. '
                 'Normalize by realized retained weight in each replicate.',
        predictions='Projected uniform decoder from the realized retained histogram compared with '
                    'a symmetric beta-binomial fitted on separate prompts. Both use the same releases.',
        references='all_reserved_pairs integrates over distinct reserved pairs for each realized '
                   'source majority. one_reserved_pair draws two distinct reserved voters per item. '
                   'Integrated TV from curve_replay also integrates source panels and release coins '
                   'before normalizing by expected coverage and scoring.',
        units='Unit scale for TV and coverage. central95 uses the 2.5 and 97.5 percentiles.',
        replicates=REPS, policies={k:rules[k]['policy'] for k in RULES}, cohorts=cohorts)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/acl-selection-replay')
    parser.add_argument('--dpo',type=Path,default=ROOT/'data/dpo')
    parser.add_argument('--packets',type=Path,default=ROOT/'data/community-transfer/packets')
    parser.add_argument('--wiki',type=Path,default=ROOT/'data/wiki')
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--out',type=Path,default=ROOT/'results/finite_two.json')
    args = parser.parse_args()
    out = run(args.data,args.dpo,args.packets,args.wiki,args.results)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
