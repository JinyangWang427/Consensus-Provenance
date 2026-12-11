"""Grade frozen chat forecasts against reserved people on identical four-answer menus."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from community_forecast import LANGUAGES, eligible, forecasts, read, sources
from community_packets import checksum, write_json
from estimation import margin_statistics, panel_draws
from retention_evaluate import crossed
from retention_forecast import rule


def support_bounds(source, yes, focal, total):
    """Sharp extension to all reserved respondents, keeping the source experiment fixed."""
    accept, _ = rule(5)
    minority = [0, 1, 2, 2, 1, 0]
    mass = panel_draws(*source, 5) * accept[minority]
    a_mass, b_mass = mass[:3].sum(), mass[3:].sum()
    p_bounds = np.array([yes, yes + total - focal]) / total
    return np.sort(a_mass + (b_mass - a_mass) * p_bounds)


def audit_cohort(items, roster, targets, seal):
    accept, _ = rule(5)
    rules = list(seal['weights'])
    columns = ['observed', *rules, 'all_reserved_lower', 'all_reserved_upper']
    grouped = defaultdict(list)
    rows = []
    for key, r in sorted(items.items()):
        source = r['n'], r['yes']
        votes = targets[key]
        if sorted(votes) != roster[key]['workers'] or any(v not in (0, 1) for v in votes.values()):
            raise ValueError('Invalid directions or changed reserved roster')
        total, focal, yes = roster[key]['total'], len(votes), sum(votes.values())
        if not 1 <= focal <= total:
            raise ValueError('Invalid target counts')
        h, observed = margin_statistics(source, 5, (focal, yes))
        coverage = h @ accept
        weighted_forecasts = [(h * accept) @ seal['weights'][name] for name in rules]
        bounds = support_bounds(source, yes, focal, total)
        grouped[r['group']].append([coverage, observed @ accept, *weighted_forecasts, *bounds])
        rows.append((r['group'], source, votes))
    x = np.stack([np.mean(grouped[g], axis=0) for g in sorted(grouped)])

    def rates(matrix):
        return matrix[..., 1:] / matrix[..., :1]

    means = x.mean(axis=0)
    points = dict(zip(columns, rates(means).tolist()))
    if not np.isclose(means[0], seal['coverage'], atol=1e-12) or any(
            not np.isclose(points[k], seal['forecast'][k], atol=1e-12) for k in rules):
        raise ValueError('Source-only seal mismatch')
    signed = {k: points[k] - points['observed'] for k in rules}
    if len(x) < 2:
        return {'rates': points, 'signed_error': signed, 'prompt_interval': None,
                'crossed_hidden': None, 'both_intervals_inside_band': False}

    rng = np.random.default_rng(493702)
    draws = []
    for _ in range(30):
        idx = rng.integers(len(x), size=(100, len(x)))
        draws.append(rates(x[idx].mean(axis=1)))
    boot = np.concatenate(draws)
    intervals = {k: np.quantile(boot[:, columns.index(k)] - boot[:, 0], [.025, .975]).tolist() for k in rules}
    worker_check = crossed(rows)
    if not np.isclose(worker_check['signed_error'], signed['hidden'], atol=1e-12):
        raise ValueError('Independent worker-level agreement mismatch')
    passed = all(lo > -.03 and hi < .03 for lo, hi in (
        intervals['hidden'], worker_check['crossed_prompt_target_worker_95pct']))
    return {'rates': points, 'signed_error': signed, 'prompt_interval': intervals,
            'crossed_hidden': worker_check, 'both_intervals_inside_band': passed}


def audit(packets, seal_path):
    seal = read(seal_path)
    if forecasts(packets) != seal:
        raise ValueError('Source-only forecast was not reproduced before audit')
    source, roster = sources(packets)
    target = read(packets / 'reserved.json')
    if {key for key, r in roster.items() if r['workers']} != target.keys():
        raise ValueError('Missing or extra target menus')
    return {
        'forecast_sha256': checksum(seal_path), 'reserved_sha256': checksum(packets / 'reserved.json'),
        'primary_language': 'en', 'equivalence_margin': .03,
        'cohorts': {lang: audit_cohort(eligible(source, roster, lang), roster, target, seal['cohorts'][lang])
                    for lang in LANGUAGES},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packets', type=Path, required=True)
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, audit(args.packets, args.seal))
