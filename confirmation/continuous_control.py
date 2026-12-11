"""Post-hoc sensitivity to retaining the continuous model margin in calibration."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from disclosure import aggregate_items, scores


def evaluate(items, margins):
    keep = sorted(items.keys() & margins.keys())
    pairs_per_prompt = Counter(items[k][0] for k in keep)
    mass = defaultdict(lambda: np.zeros(2))
    for k in keep:
        prompt, states = items[k]
        for sign, strength, count, _, _, n, y in states:
            mass[k, prompt, sign, strength, count == 5] += np.array([n, y]) / pairs_per_prompt[prompt]
    keys = list(mass)
    n, y = np.asarray(list(mass.values())).T
    fit = np.array([int(prompt[:16], 16) % 2 == 0 for _, prompt, *_ in keys])
    oriented = np.array([sign * margins[k] for k, _, sign, *_ in keys])
    fit_margins = [margins[k] for k in keep if int(items[k][0][:16], 16) % 2 == 0]
    scale = np.std(fit_margins) or 1.
    x = oriented / scale
    knots = np.unique(np.quantile(np.r_[fit_margins, -np.array(fit_margins)] / scale, [.15, .35, .65, .85]))
    categories = [(sign, s) for _, _, sign, s, _ in keys]
    offsets = [np.array([c == key for c in categories]) for key in sorted(set(categories))[1:]]
    design = np.column_stack([np.ones(len(keys)), x, *(np.maximum(x-k, 0) for k in knots), *offsets])
    bit = np.array([key[-1] for key in keys], dtype=float)
    held_prompts = np.array([key[1] for key in keys])[~fit]
    prompts, idx = np.unique(held_prompts, return_inverse=True)

    def risks(features):
        xf = features[fit]
        def loss(coef):
            pred = xf @ coef
            penalty = coef.copy()
            penalty[0] = 0
            obj = np.sum(n[fit] * np.logaddexp(0, pred) - y[fit] * pred) + .5 * (penalty @ penalty)
            grad = xf.T @ (n[fit]*expit(pred)-y[fit]) + penalty
            return obj, grad
        opt = minimize(loss, np.zeros(xf.shape[1]), method='L-BFGS-B', jac=True,
                       options={'maxiter':500, 'ftol':1e-12})
        if not opt.success:
            raise RuntimeError(opt.message)
        prob = expit(features[~fit] @ opt.x)
        return np.bincount(idx, weights=n[~fit]*prob**2+y[~fit]*(1-2*prob))

    plain = risks(design)
    flagged = risks(np.column_stack([design, bit]))
    total = np.bincount(idx, weights=n[~fit])
    rng = np.random.default_rng(20261212)
    b = rng.integers(len(prompts), size=(3000, len(prompts)))
    delta = plain-flagged
    return {'test_prompts':len(prompts), 'continuous_text_and_votes_Brier':float(plain.sum()/total.sum()),
            'continuous_text_and_votes_plus_flag_Brier':float(flagged.sum()/total.sum()),
            'Brier_gain':float(delta.sum()/total.sum()),
            'test_prompt_CI_fixed_fits':np.quantile(delta[b].sum(1)/total[b].sum(1), [.025,.975]).tolist()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['coval','infinity','scores','output']:
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    data = aggregate_items(args.coval, args.infinity)
    results = {}
    for model in ['7B','sky']:
        results[model] = {}
        for dataset, items in data.items():
            key = 'coval' if dataset.startswith('CoVal') else 'infinity'
            margins = scores(args.scores / (key+'-'+model+'.jsonl.gz'))
            results[model][dataset] = evaluate(items, margins)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
