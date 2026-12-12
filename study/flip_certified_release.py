"""Exploratory follow-up to flip_release.py for the population minimax policies.

Conditional on one release, observations may differ from the independent
exchangeable experiment. Each competitor sees the same shuffled 3-2 items.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np

from flip_audit import ALPHA, ALPHA_HASH, ROOT, alpha_votes, read, zero
from flip_release import AD_HASH, MIDPOINTS, TRANSFER, ads, live
from theory.flip_certificate import PRECISION, TARGET, deploy, policies, posterior, round_p

SEED, DRAWS = 691327, 1000
DESIGNS = {'adaptive54': (54, 'follow'), 'adaptive64': (64, 'follow'),
           'single78': (78, 'single')}
LIMIT, PAIRS = 78, 33
THRESHOLD = sqrt(TARGET)


def enumerate_paths(priors):
    """Enumerate terminal path counts for arbitrary theta=P(1), beta=P(11)."""
    tables = {}
    for name, (budget, kind) in DESIGNS.items():
        counts, estimates = [], {}
        for a, d, f, scaled, numerator in policies(budget, kind, priors[name]):
            # a counts all objections, y counts those elicited by first votes.
            y = a if kind == 'single' else 2*a + 2*d + f - budget
            k = a-y
            paths, remainder = divmod(scaled, 2**y)
            assert min(y, k, d, f) >= 0 and y+2*k+2*d+f == budget and not remainder
            estimate = numerator/(3*PRECISION)
            estimates[a, d, f] = estimate
            counts.append((y, k, d, f, paths, estimate))
        tables[name] = estimates, np.array(counts, dtype=float).T
    lookup, counts = {}, []
    for a, d, f, scaled, numerator in policies(65, 'fixed', priors['fixed65']):
        k, y = 32-d, 1-f
        paths, remainder = divmod(scaled, 3**k * 2**y)
        assert a == k+y and remainder == 0
        lookup[k, y] = numerator/(3*PRECISION)
        counts.append((k, y, paths, lookup[k, y]))
    tables['fixed65'] = lookup, np.array(counts, dtype=float).T
    return tables


def run_deploy(name, y, z, prior, estimates):
    """Count real callbacks, independently reconstruct the terminal state."""
    budget, kind = DESIGNS[name]
    calls = [0, 0]

    def take():
        i = calls[0]
        calls[0] += 1

        def second():
            calls[1] += 1
            return int(z[i])

        return int(y[i]), second

    value = float(deploy(budget, prior, take, kind))
    if kind == 'single':
        n = budget
        a = int(y[:n].sum())
        state = (a, 0, n-a)
    else:
        # A complete job costs 1 on objection and 2 on endorsement.
        used = np.cumsum(2-y)
        n = int(np.searchsorted(used, budget)) + 1
        f = int(used[n-1] > budget)
        completed = n-f
        a = int(np.maximum(y[:completed], z[:completed]).sum())
        state = (a, completed-a, f)
    assert calls == [n, budget-n] and value == estimates[state]
    return value, sum(calls), n


def risks(theta, beta, tables):
    """Conditional MSE under independent item draws, preserving the within-item pair."""
    out = {}
    for name in DESIGNS:
        terms = tables[name][1]
        y, k, d, f, paths, pred = terms
        t, g = theta[:, None], beta[:, None]
        prob = paths * t**y * (t-g)**k * (1-2*t+g)**d * (1-t)**f
        np.testing.assert_allclose(prob.sum(1), 1., rtol=0, atol=2e-13)
        out[name] = np.sum(prob*(pred-g)**2, axis=1)
    p = 2*theta-beta
    k, y, paths, pred = tables['fixed65'][1]
    u, t = p[:, None], theta[:, None]
    mass = paths * u**k * (1-u)**(32-k) * t**y * (1-t)**(1-y)
    np.testing.assert_allclose(mass.sum(1), 1., atol=2e-13, rtol=0)
    out['fixed65'] = np.sum(mass*(pred-beta[:, None])**2, axis=1)
    den = 3*(PAIRS+sqrt(PAIRS))
    out['pairs66'] = (PAIRS*p*(1-p)/den**2
                      + ((PAIRS*p + sqrt(PAIRS)/2)/den-beta)**2)
    return out


def draw(first, total, rng):
    k = rng.hypergeometric(first, total-first, 5)
    j = np.minimum(k, 5-k)
    ids = np.flatnonzero(j == 2)
    if len(ids) < LIMIT:
        return len(ids), None
    m = total[ids]-5
    h = np.where(k[ids] == 2, first[ids]-2, total[ids]-first[ids]-2)
    assert np.all((0 <= h) & (h <= m)) and m.min() >= 2
    theta = (h/m).mean()
    both = h*(h-1)/(m*(m-1))
    beta = both.mean()
    # Heterogeneity in the probability of at least one objection gives the
    # exact finite-population correction for a simple random sample of pairs.
    correction = (PAIRS-1)*np.var(2*h/m-both)/(len(ids)-1)
    u = rng.permutation(len(ids))[:LIMIT]
    y = (rng.integers(m[u]) < h[u]).astype(int)
    z = (rng.integers(m[u]-1) < h[u]-y).astype(int)
    q = np.bincount(j, minlength=3)/len(j)
    return len(ids), (q, theta, beta, correction, y, z)


def comparisons(y, z, q, transfer, alpha, priors, tables):
    out = {key: (pred, 0, 0) for key, pred in zero(q, transfer, alpha).items()}
    for key in MIDPOINTS:
        out.setdefault(key, (np.nan, 0, 0))
    for name in DESIGNS:
        out[name] = run_deploy(name, y, z, priors[name], tables[name][0])
    k = int(np.maximum(y[:32], z[:32]).sum())
    last = int(y[32])
    score = round_p(posterior(priors['fixed65'])(k+last, 32-k, 1-last))/(3*PRECISION)
    assert score == tables['fixed65'][0][k, last]
    out['fixed65'] = score, 65, 33
    count = int(np.maximum(y[:PAIRS], z[:PAIRS]).sum())
    out['pairs66'] = (count+sqrt(PAIRS)/2)/(PAIRS+sqrt(PAIRS))/3, 2*PAIRS, PAIRS
    for b in (54, 64, 66, 78):
        n = b//2
        out[f'paired{b}'] = (y[:n]*z[:n]).mean(), 2*n, n
        out[f'early{b}'] = live(y, z, b, False)
        if b in (54, 64):
            out[f'stop{b}'] = live(y, z, b, True)
            out[f'single_raw{b}'] = y[:b].mean()/2, b, b
    return out


def summarize(records, target, base):
    scored, contrasts = {}, {}
    errors = {key: np.asarray(vals)[:, 0]-target for key, vals in records.items()}
    for key, vals in records.items():
        ok = np.isfinite(errors[key])
        if not ok.any():
            scored[key] = dict(draws=0)
            continue
        err = errors[key][ok]
        pred, cost, jobs = np.asarray(vals)[ok].T
        assert np.all((jobs <= cost) & (cost <= 2*jobs) & (cost <= LIMIT))
        mse = np.mean(err**2)
        scored[key] = dict(draws=len(err), mean=pred.mean(), mse=mse, rmse=np.sqrt(mse),
                           bias=err.mean(), mae=np.mean(abs(err)), cost=cost.mean(),
                           total_cost=base+cost.mean(), max_cost=int(cost.max()),
                           min_cost=int(cost.min()), queried_items=jobs.mean(),
                           followups=(cost-jobs).mean())
        if len(err) > 1:
            scored[key]['mse_mcse'] = np.std(err**2, ddof=1)/sqrt(len(err))
    for key in ('adaptive54', 'adaptive64'):
        contrasts[key] = {}
        for other in errors:
            ok = np.isfinite(errors[other])
            if other == key or ok.sum() < 2:
                continue
            diff = errors[key][ok]**2 - errors[other][ok]**2
            contrasts[key][other] = dict(draws=len(diff), mse_diff=diff.mean(),
                                          mcse=diff.std(ddof=1)/sqrt(len(diff)))
    return scored, contrasts


def diagnostics(targets, scores, tables):
    theta, beta, correction = np.asarray(targets).T
    defect = 2*beta-theta
    valid = beta <= 1/3
    eligible = beta[valid]
    ideal = risks(2*eligible, eligible, tables)
    actual = risks(theta, beta, tables)
    check = {}
    for name, loss in actual.items():
        score = scores[name]
        assert np.all(ideal[name] <= float(TARGET)+1e-14)
        check[name] = dict(
            empirical_rmse_pp=100*score['rmse'],
            empirical_minus_target_pp=100*(score['rmse']-THRESHOLD),
            empirical_mse_minus_target=score['mse']-float(TARGET),
            empirical_mse_mcse=score.get('mse_mcse'),
            ideal_independent_rmse_pp=100*np.sqrt(ideal[name].mean()) if valid.any() else None,
            measured_independent_rmse_pp=100*np.sqrt(loss.mean()),
            measured_independent_on_ideal_subset_rmse_pp=(
                100*np.sqrt(loss[valid].mean()) if valid.any() else None))
    den = 3*(PAIRS+sqrt(PAIRS))
    finite_pair_loss = actual['pairs66']-PAIRS*correction/den**2
    assert np.all(finite_pair_loss >= 0)
    check['pairs66']['analytical_without_replacement_rmse_pp'] = 100*np.sqrt(finite_pair_loss.mean())
    return dict(theta=theta.mean(), beta=beta.mean(), beta_sd=beta.std(),
                defect_mean=defect.mean(), defect_rms=np.sqrt(np.mean(defect**2)),
                defect_abs_p95=np.quantile(abs(defect), .95),
                ideal_feasible=int(valid.sum()), risks=check)


def replay(first, total, transfer, alpha, priors, tables):
    rng = np.random.default_rng(SEED)
    records, targets, sizes = defaultdict(list), [], []
    for _ in range(DRAWS):
        count, sample = draw(first, total, rng)
        sizes.append(count)
        if sample is None:
            continue
        q, theta, beta, correction, y, z = sample
        targets.append((theta, beta, correction))
        for name, val in comparisons(y, z, q, transfer, alpha, priors, tables).items():
            records[name].append(val)
    out = dict(items=len(first), close_min=min(sizes), close_mean=np.mean(sizes),
               draws_used=len(targets), insufficient_close=DRAWS-len(targets),
               original_cost=5*len(first))
    if targets:
        scores, paired = summarize(records, np.asarray(targets)[:, 1], out['original_cost'])
        out.update(scores=scores, paired=paired, diagnostic=diagnostics(targets, scores, tables))
    return out


def run(data, results):
    design = results/'flip_design.json'
    priors = read(design)['priors']
    tables = enumerate_paths(priors)
    transfer = read(results/'mixture_replay.json')['cohorts'][TRANSFER]['fitted']
    alpha = read(results/'curve_replay.json')['cohorts'][TRANSFER]['beta_alpha']
    fixed = (transfer, alpha, priors, tables)
    votes = alpha_votes(data/'chaosNLI_alphanli.jsonl')
    cohorts = {ALPHA: replay(votes, np.full_like(votes, 100), *fixed)}
    for minimum in (10, 7):
        rows, _ = ads(data/'adparaphrase_v2_pt.csv', minimum)
        groups = {'complete' if minimum == 10 else 'directional7': rows}
        if minimum == 10:
            groups['complete/LLM-LLM'] = [r for r in rows if r[2]]
        for label, batch in groups.items():
            first, total = np.array([(r[0], r[1]) for r in batch]).T
            cohorts['AdParaphrase/PT/'+label] = replay(first, total, *fixed)
    return dict(
        scope='Exploratory follow-up after the original flip_release experiment on the same '
              'archives. The 2.5 pp minimax RMSE target is for independent draws from a '
              'seven-position exchangeable population. It does not bound conditional '
              'single-release error. No new people or worker IDs. Groups overlap.',
        inputs='Same filters as flip_release.py. All alpha rows. PT combines all splits, '
               'requires 10 decisive votes (or at least 7 in directional7), removes equal '
               'NFKC and whitespace-normalized texts, keeps the first unordered output pair. '
               'LLM-LLM takes retained complete rows with neither output human.',
        sampling='Five ballots per item without replacement. Mean probability of two objections '
                 'among the remaining votes on realized 3-2 items. One common shuffled order '
                 'of up to 78 distinct items and a common ordered pair per item. Releases '
                 'with fewer than 78 close items are counted and omitted from all methods.',
        policies='adaptive54/64 and single78 use actual deploy and an independent terminal '
                 'state check for every call. fixed65 takes 32 complete pairs and only the '
                 'first ballot on item 33. Its prior gives the posterior mean at that '
                 'joint outcome. pairs66 shrinks 33 OR indicators by sqrt(33) '
                 'pseudo-observations centered at 1/2, then divides by 3. paired is direct '
                 'two-vote sampling. early is direct early stopping. stop and single_raw '
                 'are the earlier structural baselines. EM and Beta transfer from Reddit '
                 'official train. Midpoints use only feasible observed histograms.',
        units='Fractions unless suffixed pp. Mean extra cost counts only ballots requested. '
              'Total includes 5 per initial item. Directional7 counts only decisive votes '
              'and cannot represent billed costs with skips. Paired MSE differences are '
              'outer method minus inner method on common draws. MCSE concerns simulation only.',
        diagnostic='theta = P(first objection), beta = P(two objections), defect = 2 beta '
                   'minus theta for each fixed release. Ideal risks use theta = 2 beta for '
                   'feasible beta. Measured independent risks use the actual theta and beta. '
                   'Both sum over complete paths assuming fresh independent item draws with '
                   'replacement. Empirical risks use the actual finite shuffled order. '
                   'The exact pair check subtracts the covariance correction for distinct items.',
        seed_per_group=SEED, draws=DRAWS, target_rmse_pp=100*THRESHOLD,
        design_sha256=sha256(design.read_bytes()).hexdigest(),
        alpha_sha256=ALPHA_HASH, ad_sha256=AD_HASH, cohorts=cohorts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, default=ROOT/'results/flip_certified_release.json')
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.data, args.results), indent=2, allow_nan=False)+'\n')
