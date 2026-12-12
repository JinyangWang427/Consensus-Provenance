"""Exploratory two-round audit on the same tapes as flip_budget_extension."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from flip_audit import ALPHA, ALPHA_HASH, ROOT, alpha_votes, read
from flip_release import AD_HASH, TRANSFER, ads
from flip_certified_release import LIMIT, draw
from flip_budget_extension import (CHECKS, DRAWS, MAIN, REFERENCE, SEED, Z,
                                   contrast, forecasts, tables)
from mixture_replay import likelihood
from theory.flip_certificate import PRECISION, posterior, round_p

METHOD = 'two_rounds'
CONTROLS = (REFERENCE, MAIN, 'constant', 'iid_uniform', 'EM5')
Z8 = NormalDist().inv_cdf(1-.01/8)


def loop_state(y, z, budget, opening, threshold=0):
    """Read ballots one by one with all second-round assignments made up front."""
    waiting = []
    hits = 0
    for i in range(opening):
        if y[i]:
            hits += 1
        else:
            waiting.append(i)
    follow = waiting[:budget-opening] if hits >= threshold else []
    fresh = budget-opening-len(follow)
    both_support = 0
    for i in follow:
        if z[i]:
            hits += 1
        else:
            both_support += 1
    unfinished = len(waiting)-len(follow)
    for i in range(opening, opening+fresh):
        if y[i]:
            hits += 1
        else:
            unfinished += 1
    return (hits, both_support, unfinished), follow, opening+fresh


def two_rounds(y, z, budget, opening, moments, threshold=0):
    """All choices in round two depend only on the opening votes."""
    pending = np.flatnonzero(y[:opening] == 0)
    follow = pending[:budget-opening] if opening-len(pending) >= threshold else pending[:0]
    items = budget-len(follow)
    later_hits = int(z[follow].sum())
    a = int(y[:items].sum()) + later_hits
    d = len(follow)-later_hits
    f = items-a-d
    state = (a, d, f)
    assert min(state) >= 0 and opening <= items <= budget
    assert (state, follow.tolist(), items) == loop_state(y, z, budget, opening, threshold)
    score = round_p(moments(*state))/(3*PRECISION)
    return score, items+len(follow), items


def simulate(first, total, budget, opening, threshold, moments, lookup, priors, em5):
    rng = np.random.default_rng(SEED)
    sizes, target, estimates = [], [], defaultdict(list)
    below_threshold = 0
    for _ in range(DRAWS):
        count, sample = draw(first, total, rng)
        sizes.append(count)
        if sample is None:
            continue
        q, _, beta, _, y, z = sample
        old = forecasts(q, y, z, lookup, priors, em5, len(target) < CHECKS)
        target.append(beta)
        below_threshold += int(y[:opening].sum() < threshold)
        estimates[METHOD].append(two_rounds(y, z, budget, opening, moments, threshold))
        for key in CONTROLS:
            estimates[key].append(old[key])
    if len(target) < CHECKS:
        raise ValueError('Too few releases for the live checks')
    scores, losses = {}, {}
    base = 5*len(first)
    for key, rows in estimates.items():
        pred, cost, items = np.asarray(rows).T
        expected = {METHOD: budget, MAIN: 58, REFERENCE: 65}.get(key, 0)
        assert len(pred) == len(target) and np.all(cost == expected)
        assert np.all((items <= cost) & (cost <= 2*items))
        err = pred-np.asarray(target)
        losses[key] = err**2
        scores[key] = dict(rmse_pp=100*sqrt(losses[key].mean()), bias_pp=100*err.mean(),
                           mean_items_queried=items.mean(), mean_followups=(cost-items).mean(),
                           extra_cost=int(cost[0]), total_cost=int(base+cost[0]))
        if key == METHOD:
            fresh = items-opening
            assert np.all(fresh >= 0)
            scores[key].update(draws_below_threshold=below_threshold,
                               mean_second_round_fresh=fresh.mean(),
                               share_second_round_with_fresh=(fresh > 0).mean())
    comparisons = {k: contrast(losses[METHOD], losses[k]) for k in CONTROLS}
    for k in (REFERENCE, MAIN):
        row = comparisons[k]
        upper = row['rmse_diff_pp']+Z8*row['paired_mcse_pp']
        row.update(simultaneous_upper_pp=upper, lower_error_supported=bool(upper < 0),
                   four_group_upper_pp=row['rmse_diff_pp']+Z*row['paired_mcse_pp'])
    return dict(items=len(first), draws_used=len(target), insufficient_close=DRAWS-len(target),
                min_close=min(sizes), mean_close=np.mean(sizes), mean_target_pp=100*np.mean(target),
                original_cost=base, total_saving_percent=100*(65-budget)/(base+65),
                scores=scores, two_rounds_minus=comparisons)


def run(data, results, batch=None):
    if batch is None:
        batch = results/'flip_batches_design.json'
    elif batch.parent == Path('.') and not batch.exists():
        batch = results/batch
    design = read(batch)
    budget, opening = design['budget'], design['opening']
    if not (type(opening) is int and type(budget) is int and 0 < opening < budget <= LIMIT):
        raise ValueError('Invalid two-round allocation for the shared audit prefix')
    threshold = design.get('threshold', 0)
    if type(threshold) is not int or not 0 <= threshold <= opening:
        raise ValueError('Invalid first-round objection threshold')
    moments = posterior(design['prior'])
    initial, curve = results/'flip_design.json', results/'flip_curve_design.json'
    priors = read(initial)['priors']
    priors[MAIN] = read(curve)['priors'][MAIN]
    fit = read(results/'mixture_replay.json')['cohorts'][TRANSFER]['fitted']['EM5']
    p = np.asarray(fit['p'])
    mass = likelihood(p)[2]*np.asarray(fit['weights'])
    em5 = dict(fit=fit, value=mass@(p**2)/mass.sum())
    args = budget, opening, threshold, moments, tables(priors), priors, em5
    votes = alpha_votes(data/'chaosNLI_alphanli.jsonl')
    cohorts = {ALPHA: simulate(votes, np.full_like(votes, 100), *args)}
    for minimum in (10, 7):
        rows, _ = ads(data/'adparaphrase_v2_pt.csv', minimum)
        groups = {'complete' if minimum == 10 else 'directional7': rows}
        if minimum == 10:
            groups['complete/LLM-LLM'] = [r for r in rows if r[2]]
        for name, batch_rows in groups.items():
            first, total = np.asarray([(r[0], r[1]) for r in batch_rows]).T
            cohorts['AdParaphrase/PT/'+name] = simulate(first, total, *args)
    assert len(cohorts) == 4 and LIMIT == 78 and SEED == 130247 and DRAWS == 10000
    return dict(
        scope='Exploratory two-round follow-up on the same data and random releases as '
              'flip_budget_extension. These overlapping cohorts provide no fresh workers '
              'or independent test set. No equivalence or population risk claim.',
        sampling='Reuse the exact eligibility and without-replacement tapes of the earlier '
                 'replay. Each release fixes five ballots on each item. The target is the '
                 'conditional probability of two objections averaged over 3-2 items. '
                 'Omit releases with fewer than 78 such items for every method.',
        strategy='Round one queries one ballot on each opening item. If fewer objections '
                 'than the threshold occur, all second-round requests go to fresh items. '
                 'Otherwise round two follows '
                 'initial endorsements in item order until these or the budget run out, '
                 'using any residual budget for one vote each on fresh items. The estimate '
                 'uses the rounded posterior mean from the supplied integer prior.',
        controls='Fixed65 uses 32 pairs then a single. Adaptive58 can decide after each '
                 'ballot. EM5 uses frozen Reddit training parameters. All five reference '
                 'scores use the earlier budget extension implementation.',
        costs='One charge per requested ballot. Total includes five votes per initial item. '
              'Savings use fixed65 as reference. Directional7 counts decisive votes only '
              'and excludes the cost of skips.',
        comparison='Two-round minus reference RMSE in percentage points. Paired delta-method '
                   'MCSE reflects simulation uncertainty conditional on these archives. '
                   'The one-sided normal Bonferroni upper bound covers both paid comparisons '
                   'across all four groups at nominal 99%. The four-group upper bound applies '
                   'separately within one reference. Free comparisons are descriptive.',
        budget=budget, opening=opening, threshold=threshold, second_round=budget-opening,
        seed_per_group=SEED,
        draws_requested=DRAWS, common_prefix=LIMIT, loop_checks='all usable releases',
        live_control_checks_per_group=CHECKS, extra_saving_percent=100*(65-budget)/65,
        bonferroni_z=Z8, four_group_z=Z, alpha_sha256=ALPHA_HASH, ad_sha256=AD_HASH,
        design_sha256=sha256(initial.read_bytes()).hexdigest(),
        curve_design_sha256=sha256(curve.read_bytes()).hexdigest(),
        batch_design_sha256=sha256(batch.read_bytes()).hexdigest(), cohorts=cohorts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--design', type=Path, help='Two-round design path or file in --results. '
                        'Defaults to flip_batches_design.json.')
    parser.add_argument('--out', type=Path, default=ROOT/'results/flip_batches_release.json')
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.data, args.results, args.design), indent=2, allow_nan=False)+'\n')
