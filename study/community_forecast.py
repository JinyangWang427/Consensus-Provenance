"""Seal forecasts using source votes and direction-free target eligibility only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from community_packets import checksum, write_json
from estimation import analytic_rules, beta_binomial, source_hist
from retention_forecast import rule

LANGUAGES = ('en', 'fr', 'hi', 'it', 'pt')


def read(path):
    return json.loads(path.read_text())


def mean_prompt(groups):
    return np.mean([np.mean(rows, axis=0) for _, rows in sorted(groups.items())], axis=0)


def sources(packets):
    source = read(packets / 'source.json')
    roster = read(packets / 'roster.json')
    if source.keys() != roster.keys():
        raise ValueError('Menu roster mismatch')
    return source, roster


def eligible(source, roster, lang):
    return {k: r for k, r in source.items() if r['lang'] == lang and r['n'] >= 5
            and not r['fit'] and roster[k]['workers']}


def forecasts(packets):
    source, roster = sources(packets)
    if {r['lang'] for r in source.values()} != set(LANGUAGES):
        raise ValueError('Unexpected language in the four-response archive')
    accept, hidden = rule(5)
    estimates = {}
    for lang in LANGUAGES:
        fit, test = defaultdict(list), defaultdict(list)
        for r in source.values():
            if r['lang'] == lang and r['fit'] and r['n'] >= 5:
                fit[r['group']].append(source_hist((r['n'], r['yes']), 5))
        items = eligible(source, roster, lang)
        for r in items.values():
            test[r['group']].append(source_hist((r['n'], r['yes']), 5))
        if not fit or not test or fit.keys() & test.keys():
            raise ValueError(f'Missing or overlapping prompt cohorts: {lang}')
        controls = analytic_rules(5)
        weights = {'hidden': hidden, 'raw': controls['within_panel'], 'loo': controls['leave_one_out'],
                   'beta': beta_binomial(5, mean_prompt(fit))}
        h = mean_prompt(test)
        estimates[lang] = {
            'fit_prompts': len(fit), 'fit_menus': sum(map(len, fit.values())),
            'test_prompts': len(test), 'test_menus': len(items), 'coverage': float(h @ accept),
            'reserved_focal_ballots': sum(len(roster[k]['workers']) for k in items),
            'reserved_total_ballots': sum(roster[k]['total'] for k in items),
            'source_focal_ballots': sum(r['n'] for r in items.values()),
            'reserved_focal_workers': len({w for k in items for w in roster[k]['workers']}),
            'weights': {key: val.tolist() for key, val in weights.items()},
            'forecast': {key: float((h @ (accept * val)) / (h @ accept)) for key, val in weights.items()},
        }
    return {'sha256': {name: checksum(packets / (name + '.json')) for name in ('source', 'roster', 'frame')},
            'frame': read(packets / 'frame.json'), 'cohorts': estimates}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, forecasts(args.packets))
