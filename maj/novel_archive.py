"""Fixed-policy transfer to five Scorio Lite math tasks and shared evaluation."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum, sqrt

import numpy as np
import pyarrow.parquet as pq

from . import data, holdout as h, score
from .novel_archive_prepare import fetch, settings


def fingerprint(text):
    return sha256(data.normalized(text).encode()).hexdigest()


def panel(rows, engine, rng, inspect):
    target, methods, stats = h.evaluate(rows, engine, rng, inspect)
    p = score.panel(*zip(*rows), 'veto4')
    assert float(p.target) == target
    methods['veto4'] = h.moments(p, True)
    methods['veto4_raw'] = h.moments(p, False)
    if inspect:
        order = [rows[i] for i in rng.permutation(32)]
        result = score.run(32, 'veto4', iter(order).__next__, rng, audit=0.)
        z, t = float(p.complete(0)), 32
        for j in range(1, 32):
            count = Counter(x[0] for x in order[:j] if x[0] >= 0)
            a, b = sorted([*count.values(), 0, 0], reverse=True)[:2]
            if b < 4 and a - b >= 4:
                z = next(g for v, g, _ in order[:j] if count[v] == a)
                t = j
                break
        assert result == (z, t, sum(c for _, _, c in order[:t]), t < 32)
    return target, methods, stats


def encode(answers, grades, costs):
    labels, status, rows = {}, {}, []
    for k, g, t in zip(answers, grades, costs, strict=True):
        if k is None:
            rows.append((-1, 0, int(t)))
        else:
            status.setdefault(k, set()).add(g)
            rows.append((labels.setdefault(k, len(labels)), int(g), int(t)))
    return rows, sum(len(v) > 1 for v in status.values())


def cell(items, **fields):
    bill = sum(x[2][-1] for x in items)
    n = len(items)
    methods = {}
    for k in items[0][1]:
        b, v, c = (fsum(col) for col in zip(*(x[1][k] for x in items)))
        methods[k] = dict(bias_pp=100*b/n, rmse_pp=100*sqrt(v+b*b)/n, saving_pct=100*(1-c/bill))
    return dict(**fields, size=n, full_tokens=bill, methods=methods,
                target_pct=100*fsum(x[0] for x in items)/n)


def summarize(cells):
    out = h.summary(cells)
    for k in ('veto4', 'veto4_raw'):
        ms = [x['methods'][k] for x in cells]
        n = len(cells)
        out['methods'][k] = dict(saving_pct=fsum(m['saving_pct'] for m in ms)/n,
            rmse_pp=sqrt(fsum(m['rmse_pp']**2 for m in ms)/n),
            mean_abs_bias_pp=fsum(abs(m['bias_pp']) for m in ms)/n,
            passed=sum(m['saving_pct'] >= 25 and m['rmse_pp'] <= .5 for m in ms))
    out['combined_vs_raw'] = {k:out.pop(k) for k in ('lower', 'tied', 'higher')}
    d = [c['methods']['veto4']['rmse_pp'] - c['methods']['veto4_raw']['rmse_pp'] for c in cells]
    out['veto4_vs_raw'] = dict(lower=sum(x < -1e-10 for x in d), higher=sum(x > 1e-10 for x in d),
                               tied=sum(abs(x) <= 1e-10 for x in d))
    return out


def initialize(args):
    return dict(protocol_sha256=data.digest(args.protocol), sources_sha256=data.digest(args.sources),
                audit_seed=h.SEED, audit={}, conditions={}, summary={})


def save(args, out):
    for key, cells in out['conditions'].items():
        out['summary'][key] = summarize(cells)
        print(key, out['summary'][key])
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(out, sort_keys=True, indent=2, allow_nan=False) + '\n')


def read(src):
    columns = ['task','data_id','seed','model_key','prompt','ground_truth','num_completion_tokens',
               'finish_reason','tokens','sampling','has_valid_box','extracted_answer',
               'extracted_answer_is_list','boxed_is_correct','evalscope_extracted_answer','evalscope_is_correct']
    tab = pq.read_table(src, columns=columns)
    assert tab['model_key'].unique().to_pylist() == [src.parent.name]
    assert tab['task'].unique().to_pylist() == [src.stem]
    n = len(tab)//80
    np.testing.assert_array_equal(tab['data_id'].to_numpy(), np.repeat(np.arange(n), 80))
    seeds = tab['seed'].to_numpy()
    np.testing.assert_array_equal(seeds, np.tile(np.arange(80), n))
    sampling = tab['sampling'].combine_chunks()
    np.testing.assert_array_equal(sampling.field('seed').to_numpy(), seeds)
    assert (sampling.field('n').to_numpy() == 1).all()
    t = tab['num_completion_tokens'].to_numpy()
    assert np.all((t >= 0) & (t <= sampling.field('max_tokens').to_numpy()))
    stats = tab['tokens'].combine_chunks()
    avg = stats.field('completion_avg_logprob').to_numpy()
    total = stats.field('completion_sum_logprob').to_numpy()
    valid = np.isfinite(avg) & np.isfinite(total)
    np.testing.assert_allclose((avg*t)[valid], total[valid], rtol=2.e-8, atol=1.e-9)
    assert not any(tab['extracted_answer_is_list'].to_pylist())
    assert set(tab['boxed_is_correct'].unique().to_pylist()) <= {0,1}
    assert set(tab['evalscope_is_correct'].unique().to_pylist()) <= {0,1}
    ident = []
    for i in range(0, len(tab), 80):
        q, = tab['prompt'].slice(i,80).unique().to_pylist()
        gold, = tab['ground_truth'].slice(i,80).unique().to_pylist()
        ident.append((fingerprint(q),gold))
    used = (seeds < 64)
    selected = tab.drop_columns(['tokens','sampling','prompt','ground_truth']).filter(used).to_pydict()
    return ident, selected, int((~valid).sum())


def main(args):
    paths = fetch(args)
    engine = h.Engine(args.data, args.cache, args.offline)
    rng = np.random.default_rng(h.SEED)
    out = initialize(args)
    questions, union = {}, defaultdict(list)
    for src in paths:
        task, model = src.stem, src.parent.name
        ident, rows, missing = read(src)
        assert questions.setdefault(task, ident) == ident
        audit = Counter(missing_logprob_check_all80=missing)
        for offset in (0, 32):
            values = defaultdict(list)
            for j in range(len(ident)):
                i = j*64 + offset
                s = slice(i, i+32)
                cost = rows['num_completion_tokens'][s]
                reasons = rows['finish_reason'][s]
                audit.update(reasons)
                audit['slots'] += 32
                audit['tokens'] += sum(cost)
                audit['nonstop_tokens'] += sum(t for t,r in zip(cost,reasons) if r != 'stop')
                boxed = list(map(h.atom, rows['extracted_answer'][s]))
                ev = list(map(h.atom, rows['evalscope_extracted_answer'][s]))
                finished = [a if r == 'stop' else None for a,r in zip(boxed, reasons)]
                y = rows['boxed_is_correct'][s]
                ye = rows['evalscope_is_correct'][s]
                audit['grade_disagreements'] += sum(g!=z for g,z in zip(y,ye))
                audit['valid_flag_mismatch'] += sum((k is not None) != f for k,f in zip(boxed,rows['has_valid_box'][s]))
                cached = {}
                for key, votes, grades in [('boxed',boxed,y), ('finished',finished,y), ('evalscope',ev,ye)]:
                    audit[key+'_missing'] += votes.count(None)
                    audit[key+'_missing_positive'] += sum(g for a,g in zip(votes,grades) if a is None)
                    seq, conflict = encode(votes, grades, cost)
                    audit[key+'_conflicting_classes'] += conflict
                    if tuple(seq) not in cached:
                        inspect = j % 10 == 0
                        audit['verified_paths'] += int(inspect)
                        cached[tuple(seq)] = panel(seq, engine, rng, inspect)
                    values[key].append(cached[tuple(seq)])
            for key, items in values.items():
                union[model,offset,key].extend(items)
                out['conditions'].setdefault(key,[]).append(cell(items,task=task,model=model,start=offset))
        out['audit'][model+'/'+task] = audit
        print(model,task,flush=True)
    ids = [q for task in questions.values() for q,_ in task]
    out.update(questions=len(ids), repeated_prompts=len(ids)-len(set(ids)))
    for (model,offset,key), items in union.items():
        assert len(items) == len(ids) == 186
        out['conditions'].setdefault('union_'+key,[]).append(cell(items,model=model,start=offset))
    save(args, out)


if __name__ == '__main__':
    main(settings())
