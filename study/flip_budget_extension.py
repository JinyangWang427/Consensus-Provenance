"""Paired finite-release simulation after the earlier exploratory results.

See study/flip_budget_extension.md for the fixed comparison and uncertainty rule.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from flip_audit import ALPHA, ALPHA_HASH, ROOT, alpha_votes, read, zero
from flip_release import AD_HASH, TRANSFER, ads
from flip_certified_release import LIMIT, draw
from mixture_replay import likelihood
from theory.flip_certificate import PRECISION, deploy, policies, posterior, round_p

SEED, DRAWS, CHECKS = 130247, 10000, 8
ADAPTIVE = {'adaptive54': 54, 'adaptive58': 58, 'adaptive64': 64}
MAIN, REFERENCE = 'adaptive58', 'fixed65'
Z = NormalDist().inv_cdf(1-.01/4)


def tables(priors):
    lookup = {}
    for key, b in {**ADAPTIVE, REFERENCE: 65}.items():
        kind = 'fixed' if key == REFERENCE else 'follow'
        lookup[key] = {(a, d, f): x/(3*PRECISION)
                       for a, d, f, _, x in policies(b, kind, priors[key])}
    return lookup


def check_live(budget, prior, y, z, expected):
    calls = [0, 0]

    def take():
        i = calls[0]
        calls[0] += 1

        def second():
            calls[1] += 1
            return int(z[i])

        return int(y[i]), second

    score = float(deploy(budget, prior, take))
    assert (score, sum(calls), calls[0]) == expected


def forecasts(q, y, z, lookup, priors, em5, check):
    # An item costs one vote after an objection, two after endorsement,
    # unless the budget ends just after the first endorsement.
    spent = np.cumsum(2-y)
    hits = np.cumsum(np.maximum(y, z))
    out = {}
    for key, b in ADAPTIVE.items():
        n = int(np.searchsorted(spent, b)) + 1
        f = int(spent[n-1] > b)
        complete = n-f
        a = int(hits[complete-1])
        out[key] = lookup[key][a, complete-a, f], b, n
        if check:
            check_live(b, priors[key], y, z, out[key])
    k, final = int(hits[31]), int(y[32])
    state = (k+final, 32-k, 1-final)
    out[REFERENCE] = lookup[REFERENCE][state], 65, 33
    # The uniform iid approximation uses only the observed histogram.
    v, w = q[1:]
    joint = 1-(509/512-37*v/320-463*w/640)-(.2*v+.3*w)
    out['iid_uniform'] = min(.25, max(0., (joint/w-.1)/1.2)), 0, 0
    out['constant'] = .20, 0, 0
    out['EM5'] = em5['value'], 0, 0
    if check:
        moments = posterior(priors[REFERENCE])(*state)
        assert out[REFERENCE][0] == round_p(moments)/(3*PRECISION)
        free = zero(q, {'EM5': em5['fit']})
        for key in ('iid_uniform', 'constant', 'EM5'):
            assert abs(out[key][0]-free[key]) < 1e-14
    return out


def contrast(loss, other):
    """Paired RMSE difference in percentage points, differentiated jointly."""
    a, b = sqrt(loss.mean()), sqrt(other.mean())
    influence = loss/(2*a)-other/(2*b)
    se = influence.std(ddof=1)/sqrt(len(loss))
    # Equivalent covariance calculation checks the pairing in the delta method.
    gradient = np.array([1/(2*a), -1/(2*b)])
    variance = gradient @ np.cov(loss, other) @ gradient/len(loss)
    np.testing.assert_allclose(se**2, variance, rtol=1e-10, atol=1e-18)
    return dict(rmse_diff_pp=100*(a-b), paired_mcse_pp=100*se)


def simulate(first, total, lookup, priors, em5):
    rng = np.random.default_rng(SEED)
    sizes, target, forecasts_by_method = [], [], defaultdict(list)
    for _ in range(DRAWS):
        count, sample = draw(first, total, rng)
        sizes.append(count)
        if sample is None:
            continue
        q, _, beta, _, y, z = sample
        rows = forecasts(q, y, z, lookup, priors, em5, len(target) < CHECKS)
        target.append(beta)
        for key, row in rows.items():
            forecasts_by_method[key].append(row)
    if len(target) < CHECKS:
        raise ValueError('Too few usable releases for the live checks')
    scores, losses = {}, {}
    base = 5*len(first)
    for key, records in forecasts_by_method.items():
        pred, cost, items = np.asarray(records).T
        assert len(pred) == len(target) and np.all((items <= cost) & (cost <= 2*items))
        assert np.all(cost == ADAPTIVE.get(key, 65 if key == REFERENCE else 0))
        err = pred-np.asarray(target)
        losses[key] = err**2
        scores[key] = dict(rmse_pp=100*sqrt(losses[key].mean()), bias_pp=100*err.mean(),
                           mean_items_queried=items.mean(), mean_followups=(cost-items).mean(),
                           extra_cost=int(cost[0]), total_cost=int(base+cost[0]))
    comparisons = {k: contrast(losses[MAIN], losses[k]) for k in scores if k != MAIN}
    main = comparisons[REFERENCE]
    upper = main['rmse_diff_pp'] + Z*main['paired_mcse_pp']
    main.update(simultaneous_upper_pp=upper, lower_error_supported=bool(upper < 0))
    return dict(items=len(first), draws_used=len(target), insufficient_close=DRAWS-len(target),
                min_close=min(sizes), mean_close=np.mean(sizes), mean_target_pp=100*np.mean(target),
                original_cost=base, total_saving_percent=100*7/(base+65),
                scores=scores, adaptive58_minus=comparisons)


def run(data, results):
    design, extension = results/'flip_design.json', results/'flip_curve_design.json'
    priors = read(design)['priors']
    priors[MAIN] = read(extension)['priors'][MAIN]
    lookup = tables(priors)
    fit = read(results/'mixture_replay.json')['cohorts'][TRANSFER]['fitted']['EM5']
    # Frozen EM posteriors depend on the close margin alone.
    probabilities = np.asarray(fit['p'])
    posterior_mass = likelihood(probabilities)[2]*np.asarray(fit['weights'])
    em5 = dict(fit=fit, value=posterior_mass@(probabilities**2)/posterior_mass.sum())
    args = lookup, priors, em5
    votes = alpha_votes(data/'chaosNLI_alphanli.jsonl')
    cohorts = {ALPHA: simulate(votes, np.full_like(votes, 100), *args)}
    for minimum in (10, 7):
        rows, _ = ads(data/'adparaphrase_v2_pt.csv', minimum)
        groups = {'complete' if minimum == 10 else 'directional7': rows}
        if minimum == 10:
            groups['complete/LLM-LLM'] = [r for r in rows if r[2]]
        for name, batch in groups.items():
            first, total = np.asarray([(r[0], r[1]) for r in batch]).T
            cohorts['AdParaphrase/PT/'+name] = simulate(first, total, *args)
    assert len(cohorts) == 4 and LIMIT == 78
    passes = [c['adaptive58_minus'][REFERENCE]['lower_error_supported'] for c in cohorts.values()]
    return dict(
        scope='Exploratory analysis after viewing the prior releases on the same four '
              'overlapping archives. No independent test set or new raters.',
        protocol='study/flip_budget_extension.md at 34f86ec',
        seed_per_group=SEED, draws_requested=DRAWS, common_prefix=LIMIT,
        sampling='Same filters and without-replacement draw as flip_certified_release.py. '
                 'The target is the mean conditional probability of two objections among '
                 'remaining votes for realized 3-2 items. EM5 transfers from Reddit train.',
        costs='One unit per requested ballot. Total includes five per initial item. '
              'The directional7 group omits skips and cannot measure billed requests.',
        primary='Adaptive58 minus fixed65, in percentage points of RMSE. Negative favors '
                'adaptive58. Only the four primary differences receive simultaneous bounds. '
                'Other comparisons are descriptive. There is no equivalence test.',
        uncertainty='Paired delta-method Monte Carlo standard errors conditional on the '
                    'archives. One-sided normal upper bounds use Bonferroni correction '
                    'across four groups with nominal 99% simultaneous coverage.',
        bonferroni_z=Z, extra_saving_percent=100*7/65, groups_with_lower_error=sum(passes),
        lower_error_in_all_groups=all(passes), live_checks_per_group=CHECKS,
        alpha_sha256=ALPHA_HASH, ad_sha256=AD_HASH,
        design_sha256=sha256(design.read_bytes()).hexdigest(),
        curve_design_sha256=sha256(extension.read_bytes()).hexdigest(), cohorts=cohorts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, default=ROOT/'results/flip_budget_extension.json')
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.data, args.results), indent=2, allow_nan=False)+'\n')
