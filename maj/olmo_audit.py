"""Reproduce upstream OLMo metrics and stress test grading and cluster dependence.

See olmo_audit.md. Run via python3 -B -m maj.olmo_audit after maj.mt_data.
All downloaded data and upstream code are revision and hash pinned.
"""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import runpy

import numpy as np

from . import mt_data, screen
from .data import DEFAULT, digest, fetch, require
from .evaluate import ROOT
from .score import panel


CUES = 'https://raw.githubusercontent.com/sophicle/cues/cd9caabe748307df0565502f630e3a834a9f998d/'
OPENAI = 'https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/'
FILES = {
    'metrics.py': (CUES+'cues/metrics.py', 4760, '581b19f8441e6e9db6657507c3d191ca00b1ce17ba935eb335455e33abe9bbd3'),
    'gsm8k.jsonl': (CUES+'data/problems/gsm8k.jsonl', 391283, 'bf0f9c0508bce528223810e7564a9fa1cf42fd9183c21eacaf36afd4a1a4beda'),
    'test.jsonl': (OPENAI+'grade_school_math/data/test.jsonl', 749738, '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'),
}
# First p00000 raw shard in each batch, MATH-500 only. Same revisions as mt_sources.json.
SHARDS = {
    ('mt-chicken-all', 'boxed', 0): (1181810, '07c572b5d484d8449fea3e374fd2d1066fa73dc1cb36e4893fd66deb2627e519'),
    ('mt-chicken-all', 'boxed', 1): (1272694, '286fe74226c90a4c5fd178fb56c3d7bf5e61e2b5686df68fa71ca32c493b9f55'),
    ('mt-chicken-all', 'rlzero', 0): (2600221, '0cec2689d3cb490c0dc6de38798714ea69d0098d0e3fdb269726a0fba4b224ea'),
    ('mt-chicken-all', 'rlzero', 1): (2597267, 'fd2f1cf36499d95b24234ba698de8fe52615b76243937dc8d25d1d0c545363a6'),
    ('mt-control', 'boxed', 0): (1608735, '3f915c23cd962a396052846bfccfc0b0a18a953e62518b837e4405719d37e512'),
    ('mt-control', 'boxed', 1): (1590977, '9ec86112a31bf94569eceeba32fa136e665bef4ab6db05b10ac5d4e1624b8b93'),
    ('mt-control', 'rlzero', 0): (2620315, '280552c78a615a4e3d197934615dd6f9d8799aa88f726947bf0d6e36d782bcfa'),
    ('mt-control', 'rlzero', 1): (2777601, 'cb58ae5d4465eabf4d54de08400a5d5a7dcd3d8a08b71b9ccbc89c435faa6c33'),
    ('mt-question-okay', 'boxed', 0): (1530598, 'c1f36fce6bc95172d157b2ca452b2708d15ab9d74fcfe1563c272619b9e77d60'),
    ('mt-question-okay', 'boxed', 1): (1591426, 'aafb0ba9c9f72d224aaf79b7abeb1c948fb203ef8705d08646f846f135ea0ab1'),
    ('mt-question-okay', 'rlzero', 0): (2937646, '54d1928476738bb433d6774b584a094154ffdfdc31aaad1ef95966bda9ebbd2f'),
    ('mt-question-okay', 'rlzero', 1): (2765476, 'fe80a3b820bf84acb18e42d3cbffaca5ca4f4e6aa910c26f1b6621468be66ac0'),
}
SIGNATURE = ('answer', 'tokens', 'correct', 'hit_cap', 'answer_marker', 'answer_end_tokens', 'answer_end_frac')


def upstream(args):
    folder = args.data/'raw'/'olmo-check'
    for file, info in FILES.items():
        fetch(folder/file, *info, args.offline)
    # The standalone metrics module is MIT licensed and imports only math and random.
    scores = runpy.run_path(str(folder/'metrics.py'))['cell_scores']
    gold = {}
    with (folder/'gsm8k.jsonl').open() as f, (folder/'test.jsonl').open() as g:
        for i, (a,b) in enumerate(zip(f, g, strict=True)):
            cue, original = json.loads(a), json.loads(b)
            key = f'gsm8k_{i}'
            require(cue['problem_key']==key and cue['problem']==original['question'], key)
            gold[key] = Decimal(original['answer'].split('#### ')[-1].replace(',', ''))
            require(gold[key] == Decimal(cue['gt'].replace(',', '')), 'gold '+key)
    require(len(gold)==1319, 'gold coverage')
    return scores, gold


def alignment(sequences, caps, prefix, text=False):
    """Compare A[1:16] to B[:15] and A[:16] to B[:16] within a question."""
    c = Counter()
    for seq, hit in zip(sequences, caps, strict=True):
        for gap in (15,16):
            for j in range(16-gap,16):
                a, b = seq[j], seq[j+gap]
                tag = prefix+str(gap)
                c[tag+'_pairs'] += 1
                c[tag+'_matched'] += int(a==b)
                if not (hit[j] or hit[j+gap]) and (not text or (a and b)):
                    c[tag+'_filtered_pairs'] += 1
                    c[tag+'_filtered_matched'] += int(a==b)
    return c


def raw_check(args, spec, model, prompt, rows):
    text = {}
    for batch in (0,1):
        file = 'rollouts_base_none_p00000'+('_b2' if batch else '')+'.jsonl'
        key = f'{prompt}/math500/run/{file}'
        url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{key}"
        mirror = args.cache/'phase4'/'scan'/model/key if args.cache else None
        src, _ = fetch(args.data/'raw'/'mt'/model/key, url, *SHARDS[model,prompt,batch], args.offline, mirror)
        for line in src.read_text().splitlines():
            row = json.loads(line)
            q, i = row['problem_key'], row['rollout_index']
            require(i//16==batch and row['arm']=='none', 'batch')
            for a,b in [('correct','correct'), ('output_tokens','tokens'), ('hit_token_cap','hit_cap')]:
                require(row[a]==rows[q][b][i], 'raw '+a)
            record = text.setdefault(q, {})
            require(i not in record, 'duplicate raw slot')
            record[i] = row['completion']
    require(len(text)==25 and all(len(r)==32 for r in text.values()), 'raw coverage')
    return alignment([[r[i] for i in range(32)] for r in text.values()],
                     [rows[q]['hit_cap'] for q in text], 'text_gap', text=True)


def check_rows(rows, path):
    c, scores, encoded = Counter(), [], []
    for r in rows.values():
        answers, y = r['answer'], r['correct']
        require(r['rollout_index']==list(range(32)), 'slot order')
        unique = list(dict.fromkeys(a for a in answers if a is not None))
        encoded.append([-1 if a is None else unique.index(a) for a in answers])
        require(all(a.strip() for a in unique), 'blank string')
        c['rows'] += 1
        c['slots'] += len(answers)
        c['missing'] += answers.count(None)
        c['missing_source_correct'] += sum(g for a,g in zip(answers,y) if a is None)
        counts = Counter(a for a in answers if a is not None)
        grades = {a: [g for v,g in zip(answers,y) if v==a] for a in counts}
        c['conflicting_rows'] += int(any(min(v)!=max(v) for v in grades.values()))
        winners = [a for a in counts if counts[a]==max(counts.values())]
        c['ties'] += int(len(winners)>1)
        c['no_vote'] += int(not winners)
        scores.append(sum(sum(grades[w])/len(grades[w]) for w in winners)/len(winners) if winners else 0.)
    with np.load(path, allow_pickle=False) as z:
        g, y, t = (z[name] for name in ('group','grade','tokens'))
        np.testing.assert_array_equal(z['ids'], list(rows))
        np.testing.assert_array_equal(g, encoded)
        np.testing.assert_array_equal(t, [r['tokens'] for r in rows.values()])
        np.testing.assert_array_equal(y, (g>=0) & np.array([r['correct'] for r in rows.values()],bool))
    c.update(alignment([list(zip(*(r[k] for k in SIGNATURE), strict=True)) for r in rows.values()],
                       [r['hit_cap'] for r in rows.values()], 'summary_gap'))
    return c, (g,y,t), 100*sum(scores)/len(scores)


def regrade(rows, gold):
    require(set(rows)==set(gold), 'wrong GSM8K questions')
    numeric, hybrid, c = [], [], Counter()
    for key, r in rows.items():
        new, keep = [], []
        for answer, old, marker in zip(r['answer'],r['correct'],r['answer_marker'],strict=True):
            try:
                value = Decimal(answer.strip()) if answer is not None else None
            except InvalidOperation:
                value = None
            valid = value is not None and value.is_finite()
            match = valid and value==gold[key]
            new.append(match)
            keep.append(match if valid else bool(old and answer is not None))
            if valid:
                c['numeric'] += 1
                if match and not old:
                    c['numeric_new_positive'] += 1
                    c['new_positive_marker_'+marker] += 1
                if old and not match:
                    c['numeric_new_negative'] += 1
            elif answer is not None:
                c['other_valid'] += 1
                c['other_valid_source_correct'] += old
        numeric.append(new)
        hybrid.append(keep)
    return np.array(numeric,bool), np.array(hybrid,bool), c


def splits():
    yield '32', slice(None)
    yield 'first16', slice(0,16)
    yield 'last16', slice(16,32)
    # Each aligned/crossed pair of panels uses all 32 slots once across
    # its two members. Both have exactly 8 slots from each generation batch.
    for name,i,j,pairs in [('aligned_a',0,16,7), ('aligned_b',8,24,7),
                           ('crossed_a',0,24,0), ('crossed_b',8,16,1)]:
        slots = [*range(i,i+8),*range(j,j+8)]
        require(sum(k+15 in slots[8:] for k in slots[:8])==pairs, 'cross-batch exposure')
        yield name, slots


def evaluate(g,y,t):
    n,k = g.shape
    result = {}
    for name in ('combined','zeros','asc95','f2r'):
        corrected = name in ('combined','zeros')
        rows = [screen.design(*r,k//2,name) if corrected else panel(*r,name) for r in zip(g,y,t,strict=True)]
        target = sum(float(p.target) for p in rows)/n
        if corrected:
            variance = sum(float(p.risk+(1-p.early)*(p.complete(0)-p.target)**2) for p in rows)
            bias = 0.
        else:
            variance = sum(float(p.risk-p.bias**2) for p in rows)
            bias = sum(float(p.bias) for p in rows)/n
        rmse = 100*math.sqrt(variance/n**2+bias*bias)
        saved = 100*(1-sum(float(p.tokens) for p in rows)/float(t.sum()))
        result[name] = dict(savings_pct=saved, rmse_pp=rmse, bias_pp=bias, passes=saved>=25 and rmse<=.5)
    return dict(n=n,k=k,target_pct=100*target,methods=result)


def main(args):
    require(digest(mt_data.MANIFEST)==mt_data.MANIFEST_SHA, 'source manifest')
    specs = json.loads(mt_data.MANIFEST.read_text())
    scores, gold = upstream(args)
    reference = json.loads(args.reference.read_text())['cells']
    totals, cells, gsm = Counter(), {}, {}
    for model,spec in specs.items():
        for part in spec['files']:
            if part=='README.md':
                continue
            prompt,task = part.split('/')[:2]
            key = '__'.join((model,prompt,task))
            src,_ = mt_data.source(model,spec,part,argparse.Namespace(cache=args.cache,out=args.data,offline=args.offline))
            summary = json.loads(src.read_text())
            rows = summary['per_problem']
            upstream_values = scores({k:r['correct'] for k,r in rows.items()})
            require(all(v==summary[k] for k,v in upstream_values.items()), 'published metrics '+key)
            c,(g,y,t),target = check_rows(rows,args.data/'mt'/(key+'.npz'))
            require(abs(target-reference[key]['target_pct'])<1e-9, 'target '+key)
            if task=='math500':
                c.update(raw_check(args,spec,model,prompt,rows))
            if task=='gsm8k':
                numeric, hybrid, counts = regrade(rows,gold)
                c.update(counts)
                comparisons = gsm[key] = {}
                for grade, labels in [('source',y), ('decimal',numeric), ('hybrid',hybrid)]:
                    for label, slots in splits():
                        if grade=='hybrid' and label!='32':
                            continue
                        comparisons[grade+'_'+label] = evaluate(g[:,slots], labels[:,slots], t[:,slots])
                for method in ('combined','zeros'):
                    expected = reference[key]['methods'][method]['corrected']
                    got = comparisons['source_32']['methods'][method]
                    require(abs(got['rmse_pp']-expected['rmse_pp'])<1e-9 and
                            abs(got['savings_pct']+expected['cost_pct']-100)<1e-9, 'source replay '+key)
                print(key, 'verified', flush=True)
            cells[key] = dict(counts=dict(c),target_pct=target,source_majority_at_32_pct=100*summary['aggregate_by_k']['32']['majority_at_k'])
            totals.update(c)
    require(len(cells)==42 and len(gsm)==6, 'coverage')
    return dict(scope='Post hoc integrity and grading sensitivity, fixed archived slots. Same question IDs across six GSM8K cells. '
                      'Gold exact decimal match on supplied literal answer, no re-extraction. Hybrid keeps source grades on '
                      'non-numeric valid answers. Never count missing answers as correct. All slots pay the published token cost. '
                      'For each 16-slot diagnostic, the checkpoint is 8. Cells and batches are dependent.',
                upstream_files=FILES, source_manifest_sha256=mt_data.MANIFEST_SHA,
                matched_gold_questions=len(gold), upstream_metrics_verified_cells=len(cells),
                signature=SIGNATURE, totals=totals, cells=cells, gsm=gsm)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DEFAULT)
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--reference',type=Path,default=ROOT/'results/maj/mt.json')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/olmo_audit.json')
    args = p.parse_args()
    report = main(args)
    args.out.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(report['totals'], sort_keys=True))
