"""Compare PRICE source strings and canonical answer keys on the same held-out slots.

python3 -B -m maj.parser_price --cache ../exp_idea4_gp_condorcet/data --offline
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import price_transfer as pt, screen
from .compare_audit import alternate

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('answer_canonical', 'answer_raw')
COLUMNS = ('query_id', 'rollout_id', 'correct', 'ell_tokens', *FIELDS)
K, N = pt.K, pt.SIZE


def moments(keys, grades, fees, counts):
    """Independently score the source keys, then verify both exact exit algorithms."""
    members = defaultdict(list)
    codes = {}
    votes, binary = [], []
    for x, y, t in zip(keys, grades, fees, strict=True):
        if x and x.strip() and x != '<none>':
            members[x].append(y)
            votes.append(codes.setdefault(x, len(codes)))
            binary.append(y)
        else:
            votes.append(-1)
            binary.append(False)
            counts['invalid_slots'] += 1
            counts['invalid_tokens'] += t
            counts['masked_positives'] += int(y)
    high = max(map(len, members.values()), default=0)
    top = [sum(values) for values in members.values() if len(values) == high]
    target = F(sum(top), high*len(top)) if high else F(0)
    counts['ties'] += int(len(top) > 1)
    counts['unanimous_grade_violations'] += int(any(min(x) != max(x) for x in members.values()))
    counts['all_invalid'] += int(not high)
    p = screen.design(votes, binary, fees, 16, 'combined')
    full, exit_mass, one, calls, paid, terminal = alternate(votes, binary, fees, False)
    assert target == p.target == full and exit_mass == p.early
    assert (paid, calls, sum(fees)) == (p.tokens, p.calls, p.full_tokens)
    q = 1-exit_mass
    assert one + q*(terminal or 0) == target
    mean = one + q*target
    bias = mean-target
    naive_var = one+q*target**2-mean**2
    corrected_var = one+q*(terminal or 0)**2-target**2
    assert bias == p.bias and naive_var == p.risk-p.bias**2
    assert corrected_var == p.risk+(bias**2/q if q else 0)
    return target, bias, naive_var, corrected_var, paid


def evaluate(data, ids, start, ref, expected):
    values = {field: [] for field in FIELDS}
    counts = {field: Counter() for field in FIELDS}
    full_bill = 0
    changed = 0
    for i in ids:
        loc = int(i)*64+start
        columns = [data[k][loc:loc+K] for k in COLUMNS]
        q, slots, y, t = columns[:4]
        assert q == [i]*K and slots == list(range(start, start+K))
        assert all(type(a) is bool for a in y) and all(type(f) is int and f > 0 for f in t)
        full_bill += sum(t)
        for field, keys in zip(FIELDS, columns[4:], strict=True):
            values[field].append(moments(keys, y, t, counts[field]))
        changed += int(values[FIELDS[0]][-1][0] != values[FIELDS[1]][-1][0])
    assert full_bill == ref['full_tokens'] and len(ids) == N
    out = dict(changed_question_targets=changed, full_tokens=full_bill)
    for field in FIELDS:
        target, b, v0, v1, bill = np.asarray(values[field], float).T
        out[field] = dict(target_pct=100*target.mean(), saving_pct=100*(1-bill.sum()/full_bill),
                          uncorrected_bias_pp=100*b.mean(), counts=dict(counts[field]),
                          uncorrected_rmse_pp=100*sqrt(v0.sum()+b.sum()**2)/N,
                          corrected_rmse_pp=100*sqrt(v1.sum())/N)
    a = out[FIELDS[0]]
    np.testing.assert_allclose([a['target_pct'], a['saving_pct'], a['corrected_rmse_pp'], a['uncorrected_rmse_pp']],
                               [ref['target_pct'], ref['methods']['combined']['saving_pct'],
                                ref['methods']['combined']['rmse_pp'], expected['raw']], atol=1e-10, rtol=0.)
    return out


def summarize(cells):
    n = len(cells)
    out = dict(cells=n, panels=n*N, slots=n*N*K,
               changed_question_targets=sum(r['changed_question_targets'] for r in cells),
               full_tokens=sum(r['full_tokens'] for r in cells))
    for field in FIELDS:
        rows = [r[field] for r in cells]
        counts = Counter()
        for r in rows:
            counts.update(r['counts'])
        stats = out[field] = dict(counts=dict(counts))
        for key in ('saving_pct', 'target_pct', 'uncorrected_bias_pp'):
            stats[key] = sum(r[key] for r in rows)/n
        for key in ('uncorrected_rmse_pp', 'corrected_rmse_pp'):
            stats[key] = sqrt(sum(r[key]**2 for r in rows)/n)
        stats['lower'] = sum(r['corrected_rmse_pp'] < r['uncorrected_rmse_pp'] for r in rows)
        stats['passed'] = sum(bool(r['corrected_rmse_pp'] <= .5 and r['saving_pct'] >= 25) for r in rows)
    out['raw_minus_canonical_target_pp'] = out[FIELDS[1]]['target_pct']-out[FIELDS[0]]['target_pct']
    return out


def run(args):
    refbytes = (ROOT/'results/maj/price_transfer.json').read_bytes()
    ref = json.loads(refbytes)
    sizebytes = (ROOT/'results/maj/size_effect.json').read_bytes()
    sizes = json.loads(sizebytes)
    loc, files = pt.paths(args)
    ids, split = pt.indices(loc)
    assert files == ref['files'] and split == ref['split'] == sizes['split']
    doc = dict(scope='Post hoc. Compare source answer fields at fixed published correctness labels, '
                     'using exact string equality. Treat absent, whitespace-only and <none> as invalid. '
                     'Suppress invalid positives and charge every observed slot. Both estimators target '
                     'the same full 32-vote score within each field. No calibration. Conditions share prompts.',
               reference_sha256=sha256(refbytes).hexdigest(), size_sha256=sha256(sizebytes).hexdigest(),
               split=split, models={})
    all_cells = []
    for name in pt.MODELS:
        table = pq.read_table(loc[name], columns=list(COLUMNS), use_threads=False).to_pydict()
        cells = []
        for start in (0, 32):
            source = ref['models'][name]['blocks'][f'original{start}']['cells']
            blocks = sizes['models'][name][f'{start}_32']['blocks']
            for j, (row, prior) in enumerate(zip(source, blocks, strict=True)):
                i = pt.CAL+j*N
                met = evaluate(table, ids[i:i+N], start, row, prior)
                cells.append(dict(start=start, index=j, **met))
            print(name, start, summarize(cells[-12:]), flush=True)
        assert len(cells) == 24
        doc['models'][name] = dict(cells=cells, summary=summarize(cells))
        all_cells.extend(cells)
    doc['summary'] = summarize(all_cells)
    print(doc['summary'])
    args.out.write_text(json.dumps(doc, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=ROOT/'data/maj')
    p.add_argument('--cache', type=Path)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--out', type=Path, default=ROOT/'results/maj/parser_price.json')
    if not __debug__:
        raise RuntimeError('Run the audit with assertions enabled.')
    run(p.parse_args())
