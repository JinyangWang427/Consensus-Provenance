"""Post hoc replay of seven fixed five-vote release rules against two reserved votes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from full_panel import project, rows
from panel_transfer import SEED, grouped, predict, read
from wiki_forecast import panels, predictors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.frontier import FILES, policy, radius
from theory.curve_decoder import decoder

DRAWS = 2000
FOCUS = ('Wikimedia/all','Wikimedia/blocked','Wikimedia/random','Reddit/official/validation')
NAMES = ('exact','budget_0.001','budget_0.0025','budget_0.004','budget_0.005','full','one_voter')


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0)


def policies(curve):
    specs = curve['frontier']
    close([r['worst_tv'] for r in specs], [0,.001,.0025,.004,.005,3/512])
    rules = {}
    for name,row in zip(NAMES, specs+[None], strict=True):
        s = policy(row['t']) if row else (1,1,.4)
        if row:
            close(s,row['policy'])
        bound = radius(s)
        close(bound,row['worst_tv'] if row else curve['one_voter_rule_tv'])
        matrix = decoder(s)
        close(matrix.sum(1),s)
        rules[name] = dict(policy=s,worst_tv=bound,decoder=matrix.tolist())
    return rules


def prompt_joint(eligible,held):
    """Joint mass of source minority count J and future dissent H before release."""
    n,y = np.asarray([r['source'] for r in eligible]).T
    src = panels(n,y)
    source_hist = src[:,5:2:-1]+src[:,:3]
    m,a = np.asarray([held[r['item']] for r in eligible]).T
    if np.any((m<2)|(a<0)|(a>m)):
        raise ValueError('Invalid reserved vote counts')
    b = m-a
    if_yes = np.column_stack([a*(a-1), 2*a*b, b*(b-1)])/(m*(m-1))[:,None]
    # If the minority count is j, yes either won with 5-j votes or lost with j.
    joint = (src[:,5:2:-1,None]*if_yes[:,None,:]
             + src[:,:3,None]*if_yes[:,None,::-1])
    close(joint.sum(2),source_hist)
    # Keep the prediction inputs separate from the reserved ballot outcomes.
    combined = np.concatenate([source_hist[:,:,None],joint],axis=2)
    return grouped((r['group'],mass) for r,mass in zip(eligible,combined))


def aggregate(x,draws):
    rng = np.random.default_rng(SEED)
    samples = [x.mean(0,keepdims=True)]
    for i in range(0,draws,20):
        index = rng.integers(len(x),size=(min(20,draws-i),len(x)))
        samples.append(x[index].mean(axis=1))
    return np.concatenate(samples,axis=0)


def evaluate(joint,q,beta,rule):
    s = np.asarray(rule['policy'])
    coverage = q@s
    observed = np.einsum('j,ijh->ih',s,joint)/coverage[:,None]
    raw = (q@rule['decoder'])/coverage[:,None]
    forecast = project(raw)
    fitted = ((q*s)@beta)/coverage[:,None]
    for p in [observed,forecast,fitted,raw]:
        close(p.sum(1),1.)
    tv = np.abs(forecast-observed).sum(1)/2
    tv_beta = np.abs(fitted-observed).sum(1)/2
    exterior = (raw < -1e-12).any(axis=1)
    result = dict(coverage=float(coverage[0]),observed=observed[0].tolist(),
                  predicted=forecast[0].tolist(),tv=float(tv[0]),
                  beta_predicted=fitted[0].tolist(),beta_tv=float(tv_beta[0]),
                  outside_simplex=bool(exterior[0]),unprojected=raw[0].tolist())
    if len(joint)>1:
        def ci(x):
            return np.quantile(x[1:],[.025,.975],axis=0).tolist()
        result['prompt_bootstrap'] = dict(
            coverage_95=ci(coverage), observed_95=ci(observed), predicted_95=ci(forecast),
            tv_95=ci(tv),tv_q95=float(np.quantile(tv[1:],.95)),
            beta_tv_95=ci(tv_beta),beta_tv_q95=float(np.quantile(tv_beta[1:],.95)),
            tv_minus_beta_95=ci(tv-tv_beta),fraction_outside=float(exterior[1:].mean()))
    return result


def check_endpoints(key,result,refs):
    """Reconcile both release policies with the earlier independently run analyses."""
    full = refs['full_panel'][key]
    close(result['histogram'],full['histogram'])
    close(result['beta_alpha'],full['beta_alpha'])
    a,b = result['rules']['exact'],result['rules']['full']
    for field in ('observed','coverage'):
        close(b[field],full[field])
    for prefix,method in [('', 'minimax'),('beta_', 'fitted_beta')]:
        close(b[prefix+'predicted'],full['methods'][method]['forecast'])
        close(b[prefix+'tv'],full['methods'][method]['tv'])
    if key.startswith('Wikimedia/'):
        part = key.split('/')[1]
        retained = refs['wiki_audit'][part]
        pred = refs['wiki_predictions'][part]['predictions']
        for prefix,method in [('', 'hidden_two'),('beta_', 'fitted_beta')]:
            close(a[prefix+'predicted'],pred[method])
            close(a[prefix+'tv'],retained['tv'][method])
    else:
        retained = refs['panel_transfer'][key]
        for prefix,method in [('', 'hidden_two'),('beta_', 'beta_binomial')]:
            close(a[prefix+'predicted'],retained['methods'][method]['forecast'])
            close(a[prefix+'tv'],retained['methods'][method]['tv'])
    for field in ('observed','coverage'):
        close(a[field],retained[field])


def run(data,dpo,packets,wiki,results):
    curve = read(results/'coverage_curve.json')
    rules = policies(curve)
    refs = {k:read(results/(k+'.json'))['cohorts']
            for k in ['full_panel','panel_transfer','wiki_audit','wiki_predictions']}
    out,excluded = {},{}
    for key,test,train,held,alpha in rows(data,dpo,packets,wiki):
        if {r['group'] for r in train} & {r['group'] for r in test}:
            raise ValueError('Training and test prompts overlap')
        eligible = [r for r in test if held[r['item']][0]>=2]
        if not eligible:
            excluded[key] = dict(pairs=len(test),reason='No item has two reserved ballots.')
            continue
        if alpha is None:
            alpha,_,_ = predict([(r['group'],r['source']) for r in train])
        beta = predictors(alpha)['fitted_beta']
        prompts = prompt_joint(eligible,held)
        draws = DRAWS if key in FOCUS else 0
        data_rows = aggregate(prompts,draws)
        q,joint = data_rows[:,:,0],data_rows[:,:,1:]
        close(q,joint.sum(2))
        scores = {k:evaluate(joint,q,beta,rule) for k,rule in rules.items()}
        out[key] = dict(pairs=len(eligible),prompts=len(prompts),beta_alpha=alpha,
                        replicates=draws,histogram=q[0].tolist(),rules=scores)
        check_endpoints(key,out[key],refs)
    if len(out)!=17 or set(out) != {k for k,r in refs['full_panel'].items() if r['pairs']}:
        raise ValueError('Unexpected cohort roster')
    for label,key in FILES.items():
        for name,row in zip(NAMES[:-1],curve['frontier'],strict=True):
            close(out[key]['rules'][name]['coverage'],row['coverage'][label])
    return {
        'scope':'Exploratory replay. Cohorts overlap. Each rule changes the retained population. '
                'Worst-case TV applies to population laws under a common conditionally iid model. '
                'An archive discrepancy includes sampling noise and possible population shifts.',
        'sampling':'Equal prompts then equal eligible items. Integrate exactly over five distinct '
                   'source ballots, two distinct reserved ballots and the release coin. Compare '
                   'the projected aggregate decoder with a symmetric beta-binomial fitted on '
                   'other prompts and averaged over the same retained source panels.',
        'order':'Zero, one, two people opposing the five-person majority.',
        'bootstrap':'The four focus cohorts use paired resamples of prompts with replacement, '
                    'shared across all rules and both methods within a cohort, with fixed workers '
                    'and fitted priors. Intervals are central percentile ranges. Other rows are point estimates.',
        'seed':SEED, 'focus':FOCUS, 'policies':rules, 'cohorts':out, 'excluded':excluded,
    }


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/acl-selection-replay')
    parser.add_argument('--dpo',type=Path,default=ROOT/'data/dpo')
    parser.add_argument('--packets',type=Path,default=ROOT/'data/community-transfer/packets')
    parser.add_argument('--wiki',type=Path,default=ROOT/'data/wiki')
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--out',type=Path,default=ROOT/'results/curve_replay.json')
    args = parser.parse_args()
    report = run(args.data,args.dpo,args.packets,args.wiki,args.results)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
