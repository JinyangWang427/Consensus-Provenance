"""Post hoc two-vote sensitivity on the official Reddit validation split.

Run from the repository root after preparing the source archive and DPO rosters:
OPENBLAS_NUM_THREADS=1 python3 -B study/reddit_two_workers.py --public data/public \
    --data data/reproduction --dpo data/dpo --out results/reddit_two_workers.json

Only aggregate results leave the local directory. The weighted pairs are unordered
sets of distinct reserved voters with probability proportional to w_i * w_j.
"""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from full_panel import project
from panel_transfer import grouped, lines, predict, read
from wiki_audit import REPARTS, REPS, SEED, reference, roster
from wiki_forecast import FOLD, TWO, panels, predictors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from theory.curve_decoder import decoder

POLICIES = {'exact': TWO, 'full': np.ones(3)}
MATRICES = {k: decoder(s) for k, s in POLICIES.items()}
COHORT = 'Reddit/official/validation'


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def ballots(public, split):
    """Rebuild canonical pair labels from the raw parquet, before splitting workers."""
    name = 'reddit-' + split + '.parquet'
    path = public / name
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != read(ROOT/'study/inputs.json')[name]['sha256']:
            raise ValueError('Changed public input')
    records = defaultdict(dict)
    groups = {}
    valid = ('train',) if split == 'train' else ('valid1', 'valid2')
    cols = ['split', 'info', 'summaries', 'worker', 'choice']
    for batch in pq.ParquetFile(path).iter_batches(columns=cols, batch_size=3000):
        for row in batch.to_pylist():
            if row['split'] not in valid:
                raise ValueError('Unexpected official split')
            info, answers = row['info'], row['summaries']
            worker, choice = row['worker'], row['choice']
            if (not info['post'] or len(answers) != 2 or choice not in (0, 1)
                    or worker is None or not str(worker).strip()):
                continue
            first, second = [ans['text'] for ans in answers]
            if first == second:
                continue
            a, b = sorted((first, second))
            prompt = json.dumps([info.get('subreddit'), info.get('title'), info['post']], ensure_ascii=False)
            group = digest('Reddit\0' + prompt)
            key = digest('Reddit\0reserved\0' + digest('\0'.join((group, a, b))))
            groups[key] = group
            # Vote 1 selects the lexicographically larger answer. Count an identical
            # repeat once. Permanently remove contradictory votes for this pair.
            vote = int((first, second)[choice] == b)
            if records[key].setdefault(str(worker), vote) != vote:
                records[key][str(worker)] = None
    # No partition can have five source workers and enough others below this size.
    minimum = 6
    candidates = {}
    for key, votes in records.items():
        kept = {w: v for w, v in votes.items() if v is not None}
        if len(kept) >= minimum:
            candidates[key] = (groups[key], kept)
    return candidates


def fit_mixture(hist, k=5):
    """Symmetric binomial EM, adapting mixture M of Liu et al. (HCOMP 2019).

    Folded pre-release five-vote train frequencies are reflected to six cells.
    Use a fixed initialization and component count. Several parameter settings
    can have identical five-vote margins, so the fitted solution may be nonunique.
    """
    j = np.arange(6)
    r = np.r_[hist, hist[::-1]] / 2
    p = (np.arange(k) + .5) / k
    pi = np.full(k, 1 / k)

    def joint():
        c = np.array([1, 5, 10, 10, 5, 1])
        return c[:, None] * p**j[:, None] * (1-p)**(5-j[:, None]) * pi

    for step in range(1, 30001):
        old = np.r_[p, pi]
        prob = joint()
        counts = (prob / prob.sum(axis=1, keepdims=True)) * r[:, None]
        pi = counts.sum(axis=0)
        p = (j @ counts) / (5*pi)
        p = (p + 1 - p[::-1]) / 2
        pi = (pi + pi[::-1]) / 2
        if np.max(np.abs(old - np.r_[p, pi])) < 1e-11:
            break
    else:
        raise ArithmeticError('Mixture EM failed to converge')
    prob = joint()
    post = prob / prob.sum(1, keepdims=True)
    future = np.column_stack([(1-p)**2, 2*p*(1-p), p*p])
    conditional = post[:3] @ future
    np.testing.assert_allclose(conditional, post[5:2:-1] @ future[:, ::-1], atol=2e-11, rtol=0)
    return conditional, dict(components=k, steps=step, p=p.tolist(), weights=pi.tolist(),
                             fitted_margins=(2 * prob[:3].sum(1)).tolist())


def verify(data, dpo, train, test, worker_mask, counts):
    """Require exact item-level direction, source counts, and reserved counts."""
    source = {r['item']: r for r in lines(data/'independent-source.jsonl')
              if r['dataset']=='Reddit' and r['mode']=='reserved' and r['source'][0] >= 5}
    audit = read(data/'audit-counts.json')
    held = read(dpo/'held.json')

    def official(file):
        rows = [(r['item'], r['group']) for r in lines(dpo/file)]
        if len(rows) != len(dict(rows)):
            raise ValueError('Duplicate roster item')
        return dict(rows)

    a, b = official('train_17.jsonl'), official('test.jsonl')
    if (len(a) != 1083 or len(b) != 835 or a.keys() & b.keys() or a.keys() | b.keys() != source.keys()
            or b.keys() != held.keys() or any(audit[key] != value for key, value in held.items())):
        raise ValueError('Official source and audit rosters disagree')
    n, y, t, u = counts(worker_mask)
    fit = (n >= 5) & (t >= 1)
    use = (n >= 5) & (t >= 2)
    if set(np.asarray(list(train))[fit[:len(train)]]) != set(a):
        raise ValueError('Training eligibility mismatch')
    expected = {key for key in b if held[key][0] >= 2}
    if (set(np.asarray(list(test))[fit[len(train):]]) != set(b)
            or set(np.asarray(list(test))[use[len(train):]]) != expected or len(expected) != 806):
        raise ValueError('Validation eligibility mismatch')
    for i, (key, (group, _)) in enumerate([*train.items(), *test.items()]):
        if not fit[i]:
            continue
        if (group != (a if i < len(train) else b)[key] or source[key]['group'] != group
                or source[key]['source'] != [n[i], y[i]] or audit[key] != [t[i], u[i]]):
            raise ValueError('Disagreement in group, direction or worker counts')
    return dict(train_pairs_verified=len(a), validation_pairs_verified_before_two_vote_filter=len(b),
                validation_pairs_verified=len(expected))


def fit_models(groups, n, y):
    rows = [(g, (int(t), int(u))) for g, t, u in zip(groups, n, y, strict=True)]
    alpha, _, _ = predict(rows)
    q = grouped(zip(groups, panels(n, y) @ FOLD, strict=True)).mean(0)
    mixture, meta = fit_mixture(q)
    return dict(beta=predictors(alpha)['fitted_beta'], mixture5=mixture), dict(
        train_histogram=q.tolist(), beta_alpha=alpha, mixture5=meta)


def score(p, votes, weights, models):
    """Average over pairs within each prompt, then apply the shared release rule."""
    aa, ab, bb, _ = votes
    q = (weights.T @ (p @ FOLD)) / weights.sum(0)[:, None]
    result = {}
    for name, s in POLICIES.items():
        lose, win = p[:, :3] @ s, p[:, 3:] @ s[::-1]
        coverage = np.ones(len(q)) if name == 'full' else q @ s
        target = np.column_stack([
            (weights*bb).T @ lose + (weights*aa).T @ win,
            (weights*ab).T @ (lose+win),
            (weights*aa).T @ lose + (weights*bb).T @ win,
        ]) / (weights.sum(0) * coverage)[:, None]
        retained = (q * s) / coverage[:, None]
        raw = (q @ MATRICES[name]) / coverage[:, None]
        forecasts = {'decoder': project(raw), **{k: retained @ m for k, m in models.items()}}
        values = dict(coverage=coverage, observed=target, outside_simplex=(raw < -1e-12).any(1))
        for key, prediction in forecasts.items():
            np.testing.assert_allclose(prediction.sum(1), 1., atol=1e-11, rtol=0)
            values[key+'_forecast'] = prediction
            values[key+'_tv_pp'] = 50*np.abs(prediction-target).sum(1)
        np.testing.assert_allclose(target.sum(1), 1., atol=1e-11, rtol=0)
        for key in models:
            values['decoder_minus_'+key+'_pp'] = values['decoder_tv_pp'] - values[key+'_tv_pp']
        result[name] = values
    return result


def check_weighting():
    """Enumerate all weighted panels for a toy archive with repeated posts and workers."""
    src = [[1, 0, 1, 1, 1], [0, 1, 0, 0, 1, 0], [1, 0, 1, 0, 1, 0, 1]]
    held = [{0: 0, 1: 1, 2: 1}, {0: 1, 3: 0}, {0: 1, 1: 1, 2: 0, 3: 1}]
    workers = np.array([.5, 2., 1., 4.])
    # The first post (weight 6) contributes two comparisons, the second one.
    weights = np.array([3., 3., 1.])
    block = panels(list(map(len, src)), list(map(sum, src)))
    vote_law = reference(*roster(dict(enumerate(held)), range(3)), workers[:, None])
    check = score(block, vote_law, weights[:, None], {})
    for name, s in POLICIES.items():
        truth = np.zeros(3)
        for i, row in enumerate(src):
            draws = list(combinations(row, 5))
            pairs = list(combinations(held[i], 2))
            mass = sum(workers[a]*workers[b] for a, b in pairs)
            for draw in draws:
                majority = int(sum(draw) >= 3)
                release = s[min(sum(draw), 5-sum(draw))]
                for a, b in pairs:
                    h = int(held[i][a] != majority) + int(held[i][b] != majority)
                    truth[h] += weights[i]*release*workers[a]*workers[b]/(len(draws)*mass)
        np.testing.assert_allclose(check[name]['coverage'][0], truth.sum()/weights.sum(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(check[name]['observed'][0], truth/truth.sum(), rtol=0, atol=1e-12)


def summarize(samples):
    result = {}
    for name in POLICIES:
        joint = {k: np.concatenate([row[name][k] for row in samples]) for k in samples[0][name]}
        summary = {}
        for key, vals in joint.items():
            if key.endswith('_pp') or key == 'coverage':
                low, median, q95, high = np.quantile(vals, [.025, .5, .95, .975])
                summary[key] = dict(central95=[low, high], median=median, q95=q95)
            if key.startswith('decoder_minus_'):
                summary[key]['negative_draws'] = int(np.sum(vals < 0))
        summary['outside_simplex_draws'] = int(joint['outside_simplex'].sum())
        result[name] = summary
    return result


def run(public, data, dpo, replay):
    check_weighting()
    train, test = [ballots(public, split) for split in ('train', 'validation')]
    if train.keys() & test.keys() or {g for g, _ in train.values()} & {g for g, _ in test.values()}:
        raise ValueError('Training and validation prompts overlap')
    groups, votes = zip(*[*train.values(), *test.values()])
    groups = np.asarray(groups)
    workers = sorted({w for row in votes for w in row})
    yes, no = roster(dict(enumerate(votes)), range(len(votes)))
    yes.eliminate_zeros()
    no.eliminate_zeros()
    total = yes + no
    sizes = np.asarray(total.sum(axis=1)).ravel()
    ones = np.asarray(yes.sum(axis=1)).ravel()
    is_train = np.arange(len(votes)) < len(train)

    def counts(mask):
        t, u = total @ mask, yes @ mask
        return sizes-t, ones-u, t, u

    original = np.array([int(digest('reserved-worker:'+w)[:16], 16) % 3 == 0 for w in workers])
    verified = verify(data, dpo, train, test, original, counts)

    def partition(mask):
        n, y, t, u = counts(mask)
        fit = is_train & (n >= 5) & (t >= 1)
        use = ~is_train & (n >= 5) & (t >= 2)
        models, params = fit_models(groups[fit], n[fit], y[fit])
        _, index, multiplicity = np.unique(groups[use], return_inverse=True, return_counts=True)
        weight = 1. / multiplicity[index, None]
        p = panels(n[use], y[use])
        a, b = u[use, None], (t-u)[use, None]
        den = (a+b)*(a+b-1)
        ref = a*(a-1)/den, 2*a*b/den, b*(b-1)/den, a/(a+b)
        active = np.asarray(total[use].sum(axis=0)).ravel() > 0
        meta = dict(train_pairs=int(fit.sum()), train_prompts=len(set(groups[fit])),
                    validation_pairs=int(use.sum()), validation_prompts=len(multiplicity),
                    validation_source_workers=int((active & ~mask).sum()),
                    validation_reserved_workers=int((active & mask).sum()),
                    validation_source_votes=int(n[use].sum()), validation_reserved_votes=int(t[use].sum()),
                    validation_pairs_with_only_two_reserved=int((t[use] == 2).sum()))
        return score(p, ref, weight, models), meta, (p, models, params, index, weight, use, active, ref)

    point, meta, auxiliary = partition(original)
    p, models, params, index, weight, use, active, ref = auxiliary
    baseline = read(replay)['cohorts'][COHORT]
    np.testing.assert_allclose(params['beta_alpha'], baseline['beta_alpha'], rtol=1e-7, atol=0)
    for name, values in point.items():
        target = baseline['rules'][name]
        for field, key in [('coverage', 'coverage'), ('observed', 'observed'),
                           ('decoder_forecast', 'predicted'), ('beta_forecast', 'beta_predicted')]:
            np.testing.assert_allclose(values[field][0], target[key], rtol=0, atol=1e-9)
    point = {k: {field: v[0].tolist() for field, v in row.items()} for k, row in point.items()}

    reserved = active & original
    pos, neg = yes[use][:, reserved], no[use][:, reserved]
    uniform = reference(pos, neg, np.ones((pos.shape[1], 1)))
    np.testing.assert_allclose(uniform, ref, atol=1e-12, rtol=0)
    rng = np.random.default_rng(SEED)
    samples = []
    for i in range(0, REPS, 25):
        size = min(25, REPS-i)
        x = reference(pos, neg, rng.exponential(size=(pos.shape[1], size)))
        w = rng.exponential(size=(meta['validation_prompts'], size))
        samples.append(score(p, x, weight*w[index], models))

    rng = np.random.default_rng(SEED + 61)
    partitions, sizes_by_draw = [], []
    for _ in range(REPARTS):
        scores, counts_by_draw, _ = partition(rng.random(len(workers)) < 1/3)
        partitions.append(scores)
        sizes_by_draw.append(counts_by_draw)
    ranges = {}
    for field in meta:
        v = [row[field] for row in sizes_by_draw]
        ranges[field] = dict(min=min(v), median=float(np.median(v)), max=max(v))

    return {
        'cohort': COHORT,
        'scope': 'Post hoc sensitivity on an existing archive. No new labels, independent trial, or confidence guarantee.',
        'units': 'TV and paired differences in percentage points. Coverage and outcome vectors in [0,1]. '
                 'Outcome vectors count 0, 1, 2 votes opposing the five-vote majority in that order.',
        'sampling': 'Equal posts then equal eligible answer pairs. Average over all five-person source panels, '
                    'release coins, and pairs of distinct reserved workers exactly. '
                    'Fit on pre-release train source margins only, with >=5 source and >=1 reserved ballot. '
                    'Evaluate on validation pairs with >=5 source and >=2 reserved ballots.',
        'policies': {k: s.tolist() for k, s in POLICIES.items()},
        'verified': verified, 'sample': meta, 'train_fit': params, 'point': point,
        'crossed': dict(seed=SEED, draws=REPS, batch_size=25,
                        design='Fixed source, eligibility, and train fits. Independent unit exponential weights '
                               'per post and per reserved worker, shared across items and methods. Weight unordered '
                               'distinct worker pairs by the product, normalized within item.',
                        rules=summarize(samples)),
        'repartitions': dict(seed=SEED + 61, draws=REPARTS,
                             design='Reassign each worker globally across train and validation with independent '
                                    'Bernoulli(1/3) reserve probability. Recompute eligibility on the entire archive '
                                    'and refit both baselines per partition. Eligible populations can change.',
                             sample=ranges, rules=summarize(partitions)),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT/'data/acl-selection-replay')
    parser.add_argument('--dpo', type=Path, default=ROOT/'data/dpo')
    parser.add_argument('--replay', type=Path, default=ROOT/'results/curve_replay.json')
    parser.add_argument('--out', type=Path, default=ROOT/'results/reddit_two_workers.json')
    args = parser.parse_args()
    result = run(args.public, args.data, args.dpo, args.replay)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
