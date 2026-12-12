"""Check observable implications of exchangeability for five source and two reserved votes."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from curve_replay import DRAWS, FOCUS, ROOT, aggregate, close, prompt_joint
from full_panel import rows
from panel_transfer import SEED, read


POLICY = np.array([1., .4, .1])


def exchangeable_laws():
    """Each row gives the joint law of (J, H) given seven-person minority I."""
    counts = np.zeros((4, 3, 3), dtype=int)
    for votes in product((0, 1), repeat=7):
        total, k = sum(votes), sum(votes[:5])
        i, j = min(total, 7-total), min(k, 5-k)
        h = sum(v != (k >= 3) for v in votes[5:])
        if i != min(j+h, 7-j-h):
            raise ArithmeticError('Incorrect seven-person minority count')
        counts[i, j, h] += 1
    laws = counts / counts.sum(axis=(1, 2), keepdims=True)
    close(laws.reshape(4, 9)*21, [
        [21, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 6, 0, 15, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 10, 0, 10, 0, 0],
        [0, 0, 0, 0, 0, 3, 0, 12, 6],
    ])
    # On every fixed total the exact policy maps source margins to future dissent.
    close(POLICY @ laws, laws.sum(axis=2)*POLICY)
    return laws


def diagnose(prompts, laws, draws, reference):
    samples = aggregate(prompts, draws)
    q, joint = samples[:, :, 0], samples[:, :, 1:]
    close(joint.sum(axis=2), q)
    close(joint.sum(axis=(1, 2)), 1.)
    # Each cell belongs to one total. Preserve its group's mass and redistribute
    # within the group according to the exchangeable conditional probabilities.
    mass = joint.reshape(-1, 9) @ (laws.reshape(4, 9) > 0).T
    fitted = (mass @ laws.reshape(4, 9)).reshape(joint.shape)
    residual = joint - fitted
    close(residual.reshape(-1, 9) @ (laws.reshape(4, 9) > 0).T, 0.)

    coverage = q @ POLICY
    observed = (POLICY @ joint) / coverage[:, None]
    forecast = (q * POLICY) / coverage[:, None]
    exact = reference['rules']['exact']
    close(q[0], reference['histogram'])
    close(coverage[0], exact['coverage'])
    close(observed[0], exact['observed'])
    close(forecast[0], exact['predicted'])
    # This identity holds for arbitrary observed joint tables, including those
    # incompatible with exchangeability. Check all paired resamples as well.
    lhs = coverage[:, None] * (observed - forecast)
    rhs = POLICY @ residual - residual.sum(axis=2)*POLICY
    close(lhs, rhs)
    result = dict(
        prompts=len(prompts), replicates=draws, minority_mass=mass[0].tolist(),
        joint=joint[0].tolist(), exchangeable_same_totals=fitted[0].tolist(),
        residual=residual[0].tolist(),
        tv=float(np.abs(residual[0]).sum()/2),
        max_abs_cell=float(np.abs(residual[0]).max()),
        exact_policy=dict(
            coverage=float(coverage[0]),
            observed_minus_forecast=(observed[0]-forecast[0]).tolist(),
            scaled_difference=lhs[0].tolist(), from_residual=rhs[0].tolist(),
            identity_max_abs_error=float(np.max(np.abs(lhs-rhs))),
        ),
    )
    if draws:
        centered_max = np.abs(residual[1:]-residual[0]).max(axis=(1, 2))
        result['centered_max_abs_cell_q95'] = float(np.quantile(centered_max, .95))
    return result


def run(data, dpo, packets, wiki, results):
    reference = read(results/'curve_replay.json')
    close(reference['policies']['exact']['policy'], POLICY)
    laws = exchangeable_laws()
    out, excluded = {}, {}
    for key, test, train, held, _ in rows(data, dpo, packets, wiki):
        if {r['group'] for r in train} & {r['group'] for r in test}:
            raise ValueError('Training and test prompts overlap')
        eligible = [r for r in test if held[r['item']][0] >= 2]
        if not eligible:
            excluded[key] = dict(pairs=len(test), reason='No item has two reserved ballots.')
            continue
        prompts = prompt_joint(eligible, held)
        draws = DRAWS if key in FOCUS else 0
        ref = reference['cohorts'][key]
        if (len(eligible), len(prompts), draws) != (ref['pairs'], ref['prompts'], ref['replicates']):
            raise ValueError('Eligibility or bootstrap mismatch for '+key)
        out[key] = dict(pairs=len(eligible), **diagnose(prompts, laws, draws, ref))
    if len(out) != 17 or set(out) != set(reference['cohorts']) or excluded != reference['excluded']:
        raise ValueError('Unexpected cohort roster')
    return {
        'scope': 'Post hoc diagnostic of five observable constraints. Cohorts overlap. '
                 'Passing these checks cannot establish exchangeability or conditional independence. '
                 'SummEval compares crowd and expert populations.',
        'sampling': 'Equal prompts, then equal eligible items. Integrate over source panels of five '
                    'and reserved pairs before aggregation. The diagnostic uses reserved labels.',
        'order': 'Rows index source minority J and columns index reserved dissent H, both 0 to 2. '
                 'I = min(J+H,7-J-H) indexes the seven-person minority from 0 to 3.',
        'units': 'Probabilities. Multiply by 100 for percentage points.',
        'conditional_laws_given_I': laws.tolist(),
        'residual': 'E = joint minus the table implied by exchangeability at the observed I masses. '
                    'TV is half the sum of absolute residuals. This fixes the totals distribution '
                    'and need not minimize distance over all exchangeable tables.',
        'identity': 'D times (observed minus forecast) equals s^T E minus the elementwise product '
                    'of s and the row sums of E. Checked on the cohort and every resample.',
        'exact_policy': POLICY.tolist(),
        'bootstrap': 'For the four focus cohorts the 95th percentile of max over cells of '
                     'abs(E_resample - E_observed) uses prompt resampling with fixed workers. '
                     'This describes stability within cohort without adjustment across cohorts.',
        'seed': SEED, 'focus': FOCUS, 'cohorts': out, 'excluded': excluded,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/acl-selection-replay')
    parser.add_argument('--dpo', type=Path, default=ROOT/'data/dpo')
    parser.add_argument('--packets', type=Path, default=ROOT/'data/community-transfer/packets')
    parser.add_argument('--wiki', type=Path, default=ROOT/'data/wiki')
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, default=ROOT/'results/panel_diagnostic.json')
    args = parser.parse_args()
    report = run(args.data, args.dpo, args.packets, args.wiki, args.results)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
