"""Check observable restrictions on binomial-mixture margins in native HelpSteer2."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panel_checks import load_rows
from score_judge import digest
from estimation import moment_interval

# Margin order is 5:0, 4:1, 3:2. For z=p(1-p), E[X|p]=z and E[V|p]=z^2.
X = np.array([0., .2, .3])
V = np.array([0., 0., .1])


def fit_bet(counts):
    hist = counts / counts.sum()
    a = np.clip(hist @ X, 0., .25)
    candidates = [V - 2*a*X + a*a, .25*X - V]
    best_score, best_factor = 0., np.ones(3)
    for witness in candidates:
        if hist @ witness >= 0:
            continue
        # Every factor is nonnegative; its null conditional expectation is <=1.
        upper = (1-1e-10)/max(witness)
        def neg_score(stake):
            return -(counts @ np.log1p(-stake*witness))
        optimum = minimize_scalar(neg_score, bounds=(0., upper), method='bounded')
        if -optimum.fun > best_score:
            best_score, best_factor = -optimum.fun, 1-optimum.x*witness
    return best_factor


def summarize(rows):
    if len({g for g,_ in rows}) != len(rows):
        raise ValueError("Independence diagnostic requires one pair per unique prompt")
    folds = np.zeros((2,3), dtype=int)
    for gid, minority in rows:
        folds[int(gid[:16], 16) % 2, minority] += 1
    counts = folds.sum(axis=0)
    hist = counts/counts.sum()
    m1, m2 = hist @ X, hist @ V
    logs = [float(folds[1-i] @ np.log(fit_bet(folds[i]))) for i in (0,1)]
    elog = float(logsumexp(logs)-np.log(2))
    return {
        'prompts': len(rows), 'margin_counts_50_41_32': counts.tolist(),
        'E_z': m1, 'E_z2': m2, 'implied_variance_z': m2-m1*m1,
        'upper_constraint_slack': .25*m1-m2,
        'plug_in_identification_interval': moment_interval(hist),
        'e_value': float(np.exp(elog)), 'split_log_e_values': logs,
        'assumption': 'Independent prompts, each with five conditionally iid binary ballots, conditional on inclusion.',
    }


def native_check(path, score_dir):
    from gzip import open as gzopen
    covered = []
    for name in ('7B','sky'):
        with gzopen(score_dir / f'helpsteer-{name}.jsonl.gz','rt') as stream:
            scores = [json.loads(line) for line in stream]
        covered.append({s['id'] for s in scores if s['margin'] is not None})
    slices = defaultdict(list)
    for row in load_rows('preference',path):
        raw = [v['strength'] for v in row['all_preferences_unprocessed']]
        if len(raw) != 5 or 0 in raw:
            continue
        gid = digest(row['prompt'])
        positives = sum(v > 0 for v in raw)
        record = gid, min(positives, 5-positives)
        slices['all_native_five'].append(record)
        kept = [v['strength'] for v in row['three_most_similar_preferences']]
        if len(kept) == 3 and (min(kept)>0 or max(kept)<0):
            slices['unanimous_published_triple'].append(record)
            if all(gid in ids for ids in covered):
                slices['prospective_eligible_frame'].append(record)
    return {s:summarize(rows) for s,rows in sorted(slices.items())}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, help='Pinned HelpSteer2 preference file; downloads if omitted')
    p.add_argument('--scores', type=Path, default=ROOT/'confirmation')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(native_check(args.data, args.scores), indent=2, allow_nan=False)+'\n')
