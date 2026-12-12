"""Fixed-cost, design-unbiased two-ballot controls for a 3-2 majority flip.

For each draw, sample item i with replacement from p, draw a source panel
conditional on 3-2, and ask two distinct reserved people. Y=1 iff both object.
Only the indicator is used. For fixed predictions f, the single-draw estimate is
    w @ f + (w_i / p_i) * (Y - f_i).
Here w is the target item law conditional on a close panel. Neither the
proposal nor the prediction conditions on which side won the close panel.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import unicodedata

import numpy as np
from scipy.special import expit

from reddit_score_groups import ROOT, close, item_mass, records, roster
from wiki_calibration import joint


BUDGETS = (16, 32, 64, 128, 256)
MODELS = ('qwen', 'sky')
REDDIT, WIKI = 'Reddit/official/validation', 'Wikimedia/all'


def weights(groups, mass):
    """Equal prompts, equal eligible items, THEN condition on a close panel."""
    counts = Counter(groups)
    base = np.array([1 / (len(counts) * counts[g]) for g in groups])
    close(base.sum(), 1.)
    q = base @ mass
    if q <= 0:
        raise ValueError('No close panels')
    return q, base * mass / q


def check_text_split(dpo):
    """Check text overlap separately from the group-ID check in roster()."""
    def normalize(text):
        return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

    def text_sets(name):
        prompts, responses = set(), set()
        for row in records(dpo / name):
            prompts.add(normalize(row['prompt']))
            responses.update(normalize(row[key]) for key in ('a', 'b'))
        return prompts, responses

    train, test = text_sets('train_17.jsonl'), text_sets('test.jsonl')
    if train[0] & test[0] or train[1] & test[1]:
        raise ValueError('Official splits overlap on a normalized post prompt or summary')


def scores(directory, src):
    result = {}
    for model in MODELS:
        values = {}
        for fold, prefix in enumerate(('reddit-fold0-', 'reddit-')):
            with gzip.open(directory / (prefix + model + '.jsonl.gz'), 'rt') as stream:
                for row in map(json.loads, stream):
                    k = row['item']
                    if (set(row) != {'item', 'margin'} or k in values
                            or not np.isfinite(row['margin'])
                            or int(src[k]['group'][:16], 16) % 2 != fold):
                        raise ValueError('Malformed, duplicate or misplaced frozen score')
                    values[k] = abs(row['margin'])
        if values.keys() != src.keys():
            raise ValueError('Incomplete frozen judge coverage')
        result[model] = values
    return {k: [result[m][k] for m in MODELS] for k in src}


def features(x, degree):
    z = np.log1p(x)
    if degree == 1:
        return z
    return np.column_stack([z, *(z[:, i] * z[:, j] for i in range(z.shape[1])
                                 for j in range(i + 1))])


def logistic(x, y, w, test, ridge):
    """Weighted fractional logistic regression. Intercept is unpenalized."""
    w = w / w.sum()
    mu = w @ x
    sd = np.sqrt(w @ (x - mu)**2)
    x = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    penalty = np.diag([0.] + [ridge] * (x.shape[1] - 1))
    beta = np.zeros(x.shape[1])
    for _ in range(50):
        prob = expit(x @ beta)
        grad = x.T @ (w * (prob - y)) + penalty @ beta
        if np.max(np.abs(grad)) < 1e-11:
            break
        hess = (x.T * (w * prob * (1-prob))) @ x + penalty
        beta -= np.linalg.solve(hess, grad)
    else:
        raise ArithmeticError('Logistic fit did not converge')
    return expit(beta[0] + ((test - mu) / sd) @ beta[1:])


def calibrate(x, y, w, fold, test):
    """Choose complexity and shrinkage by held-out training-prompt Brier risk."""
    trials = []
    for degree in (1, 2):
        z = features(x, degree)
        for ridge in (.0001, .001, .01, .1, 1.):
            predictions = np.empty(len(x))
            for f in range(5):
                keep = fold != f
                predictions[~keep] = logistic(z[keep], y[keep], w[keep], z[~keep], ridge)
            brier = w @ ((y - predictions)**2 + y * (1-y))
            trials.append((brier, degree, ridge))
    brier, degree, ridge = min(trials)
    fitted = logistic(features(x, degree), y, w, features(test, degree), ridge)
    return np.clip(fitted, .001, .999), dict(degree=degree, ridge=ridge, cv_brier=brier)


def train_models(src, train, test, gap):
    keys = sorted(k for k in train if src[k]['source'][0] >= 7)
    groups = [train[k] for k in keys]
    # joint() integrates all disjoint assignments of 5+2 from the SAME
    # training source pool, retaining the majority of the first five.
    table = np.array([joint(*src[k]['source'])[2:4].sum(0) for k in keys])
    mass = table.sum(1)
    q, w = weights(groups, mass)
    use = mass > 0
    y, w = table[use, 2] / mass[use], w[use]
    x = np.array([gap[k] for k in keys])[use]
    fold = np.array([int(g[:16], 16) % 5 for g in groups])[use]
    z = np.array([gap[k] for k in test])
    pred, fits = {}, {}
    for name, columns in (('qwen', [0]), ('sky', [1]), ('both', [0, 1])):
        pred[name], fits[name] = calibrate(x[:, columns], y, w, fold, z[:, columns])
    votes = sum(src[k]['source'][0] for k in keys)
    return pred, dict(official_train_items=len(train), items=len(keys), prompts=len(set(groups)),
                      items_with_close_mass=int(use.sum()), q32=q, c2=w @ y,
                      source_votes=votes, source_votes_beyond_five=votes - 5 * len(keys),
                      reserved_votes_used_for_training=0, fits=fits)


def risk(w, g, f, intensity):
    """Integrate both outcomes exactly, independently checking the variance identity."""
    p = w * intensity
    p /= p.sum()
    use = p > 0
    noise = g * (1-g)
    if np.any(~use & ((noise > 0) | (g != f))):
        raise ValueError('Proposal omits a nonzero residual')
    mu, c = w @ f, w @ g
    ratio = w[use] / p[use]
    neg, pos = mu - ratio * f[use], mu + ratio * (1-f[use])
    prob, rate = p[use], g[use]
    mean = prob @ ((1-rate) * neg + rate * pos)
    var = prob @ ((1-rate) * (neg-c)**2 + rate * (pos-c)**2)
    close(mean, c)
    within = (w[use] * ratio) @ noise[use]
    between = (w[use] * ratio) @ (g[use]-f[use])**2 - (c-mu)**2
    close(var, within + between)
    return dict(expectation=mean, bias=0., variance_per_draw=var,
                conditional_noise=within, between_item_variance=max(0., between),
                variance_ratio_to_direct=var / (c * (1-c)),
                max_importance_weight=ratio.max(), excluded_target_mass=w[~use].sum(),
                rmse_pp={str(b): 100 * np.sqrt(var / (b//2)) for b in BUDGETS})


def audit(label, keys, groups, source, held, predictions):
    table = np.array([item_mass(source[k], held[k])[2] for k in keys])
    q, w = weights(groups, table[:, 0])
    use = w > 0
    w, g = w[use], table[use, 3] / table[use, 0]
    close(w.sum(), 1.)
    # Reconcile the target with the previously published integrated joint table.
    check = json.loads((ROOT/'results/panel_diagnostic.json').read_text())
    ref = check['cohorts'][label]['joint'][2]
    c = w @ g
    close([q, q*c], [sum(ref), ref[2]])
    zero, one = np.zeros_like(g), np.ones_like(g)
    methods = {'direct': risk(w, g, zero, one)}
    close(methods['direct']['variance_per_draw'], c * (1-c))
    forecasts = {}
    for name, all_f in predictions.items():
        f = all_f[use]
        if not np.all((f > 0) & (f < 1)):
            raise ValueError('Deployable predictors must permit positive sampling probabilities')
        forecasts[name] = dict(prediction=w @ f, bias=w @ f - c,
                               rmse_pp=100 * abs(w @ f - c), new_votes=0)
        sd = np.sqrt(f * (1-f))
        # No correction with second-moment allocation, then the same
        # random Neyman allocation with and without residual correction.
        for tag, control, allocation in (('control', f, one), ('is', zero, np.sqrt(f)),
                                         ('neyman_is', zero, sd), ('active', f, sd)):
            methods[name + '_' + tag] = risk(w, g, control, allocation)
    sd = np.sqrt(g * (1-g))
    methods['oracle_control'] = risk(w, g, g, one)
    methods['oracle_active'] = risk(w, g, g, sd)
    lower = (w @ sd)**2
    close(methods['oracle_active']['variance_per_draw'], lower)
    if min(v['variance_per_draw'] for v in methods.values()) < lower - 1e-12:
        raise ArithmeticError('Oracle noise bound violated')
    return dict(items=len(keys), prompts=len(set(groups)), items_with_close_mass=int(use.sum()),
                source_votes=sum(source[k][0] for k in keys), reserved_votes=sum(held[k][0] for k in keys),
                q32=q, c2=c, archive_flip=q*c, oracle_variance_lower_bound=lower,
                zero_new_vote_forecasts=forecasts, methods=methods)


def run(data, dpo, wiki, score_dir):
    src, train, test = roster(data, dpo)
    check_text_split(dpo)
    candidates = sorted(test)
    # Predict all 835 validation pairs before opening either reserved file.
    fitted, training = train_models(src, train, candidates, scores(score_dir, src))
    held = json.loads((dpo/'held.json').read_text())
    if held.keys() != test.keys():
        raise ValueError('Validation roster mismatch')
    keep = np.array([held[k][0] >= 2 for k in candidates])
    keys = [k for k in candidates if held[k][0] >= 2]
    reddit = audit(REDDIT, keys, [test[k] for k in keys], {k: src[k]['source'] for k in keys},
                   held, {name: f[keep] for name, f in fitted.items()})
    rows = {r['item']: r for r in records(wiki/'source.jsonl') if r['split'] == 'test'}
    ballots = json.loads((wiki/'reserved.json').read_text())
    if ballots.keys() != rows.keys() or any(len(v) != rows[k]['held_n'] for k,v in ballots.items()):
        raise ValueError('Wikimedia roster mismatch')
    keys = sorted(rows)
    wiki_all = audit(WIKI, keys, keys, {k: (r['n'], r['yes']) for k,r in rows.items()},
                     {k: (len(v), sum(v.values())) for k,v in ballots.items()}, {})
    return dict(
        scope='Retrospective fixed archives. Independent draws with replacement across items. '
              'The target w weights prompts equally, then eligible items equally, multiplies by '
              'source 3-2 probability and normalizes. g integrates the winning direction and all '
              'distinct reserved pairs conditional on that item and 3-2. c2 = w @ g.',
        cost=dict(new_votes_per_draw=2, budgets=list(BUDGETS), original_panel_votes=5,
                  cached_scores_per_judge=dict(train=len(train), validation=len(test)),
                  added_model_inferences=0,
                  note='Source and reserved totals describe the integrated archive. Each new draw '
                       'charges both votes. No early stopping. Training and scores are additional inputs.'),
        training=training,
        features='Reddit only. Cached absolute order-balanced Qwen2.5-7B-Instruct logit gaps and '
                 'Skywork-Reward-V2-Llama-3.2-1B reward gaps, from post and summary text only. '
                 'Two hash files per judge span the official train and validation splits. '
                 'No shared prompt ID, normalized prompt or normalized individual response '
                 'across train and validation. Validation outcomes are opened after fitting. '
                 'Pretraining overlap unknown. No analogous Wikipedia scores.',
        calibration='All disjoint 5+2 partitions of official training items with >=7 source votes. '
                    'Equal prompts then items before conditioning. Logistic regression on log1p gaps, '
                    'standardized within training, degree 2 includes squares and interactions. '
                    'Mean log loss plus ridge times squared slopes / 2. Choose degree and ridge by '
                    'five-fold training Brier score grouped by post. Clip probabilities to [.001,.999].',
        estimator='One draw gives w @ f + (w_i / p_i) * (Y - f_i), with Y=1 if both object. '
                  'Direct uses f=0 and p=w. Control uses prediction f and p=w. IS uses no correction '
                  'and p proportional to w sqrt(prediction). Neyman IS and active use p proportional '
                  'to w sqrt(prediction * (1-prediction)), without and with correction, respectively. '
                  'A constant control under p=w equals direct. RMSE in percentage points. Other '
                  'quantities in probability units, variances in squared probability units.',
        oracle='Infeasible. Set f=g. Oracle control uses p=w. Oracle active uses p proportional '
               'to w sqrt(g(1-g)). Deterministic items have zero residual and may be omitted. '
               'The squared weighted mean conditional SD bounds variance only for this indicator '
               'residual estimator with item-level allocation and a fixed two-vote cost. '
               'Knowledge of g would already give the target. No universal lower bound is claimed.',
        cohorts={REDDIT: reddit, WIKI: wiki_all})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/acl-selection-replay')
    parser.add_argument('--dpo', type=Path, default=ROOT/'data/dpo')
    parser.add_argument('--wiki', type=Path, default=ROOT/'data/wiki')
    parser.add_argument('--scores', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, default=ROOT/'results/flip_controls.json')
    args = parser.parse_args()
    result = run(args.data, args.dpo, args.wiki, args.scores)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for name, cohort in result['cohorts'].items():
        print(name, cohort['c2'], {k: round(v['rmse_pp']['64'], 4) for k,v in cohort['methods'].items()})
