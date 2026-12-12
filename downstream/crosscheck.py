"""Independent standard-library check of DPO training artifacts and point estimates.

python3 downstream/crosscheck.py --pred-dir data/dpo/final/main \
    --held data/dpo/held.json --evaluation results/dpo_main.json \
    --out results/dpo_main_check.json

For transfer, substitute final/extra, extra/held.json and dpo_extra.json.
The parent directory of the predictions holds training logs and safetensors.
This reconstructs the schedule, reads the adapter values, and recalculates
test decisions from the four individual log probabilities. It does not rerun
the model, verify optimizer internals or reconstruct bootstrap intervals.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import fmean
import struct


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    return sha256(json.dumps(value).encode()).hexdigest()


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def adapter(path, expected):
    """Read F32 LoRA matrices without torch or safetensors."""
    raw = path.read_bytes()
    end = 8 + int.from_bytes(raw[:8], 'little')
    header = json.loads(raw[8:end])
    header.pop('__metadata__', None)
    offsets = 0
    b_norms = []
    for name, tensor in sorted(header.items(), key=lambda pair: pair[1]['data_offsets'][0]):
        start, stop = tensor['data_offsets']
        count = math.prod(tensor['shape'])
        check(tensor['dtype']=='F32' and offsets==start and stop-start==count*4,
              f'Invalid F32 tensor at {path} / {name}')
        values = struct.unpack_from(f'<{count}f', raw, end+start)
        norm2 = math.fsum(x*x for x in values)
        check(math.isfinite(norm2) and norm2 > 0, f'Zero or invalid matrix {path} / {name}')
        if name=='b.weight' or name.endswith('.b'):
            a = 'a.weight' if name=='b.weight' else name[:-1]+'a'
            check(a in header, f'Missing factor for {name}')
            b_norms.append(norm2)
        offsets = stop
    check(end+offsets==len(raw) and offsets==4*expected and len(header)==2*len(b_norms)>0,
          f'Adapter count or size mismatch at {path}')
    return {'adapter_sha256': sha256(raw).hexdigest(), 'nonzero_B_matrices': len(b_norms),
            'B_frobenius': math.sqrt(math.fsum(b_norms))}


def candidates(train, seed, arm):
    ids = set(range(len(train)))
    narrow = {i for i,r in enumerate(train) if min(r['k'], 5-r['k'])==2}
    wide = ids - narrow
    if arm in ('full','soft'):
        return ids
    if arm=='wide':
        return wide
    if arm=='symmetric':
        return wide | {i for i in narrow if train[i]['coin']<.4}
    if arm=='random':
        size = len(candidates(train, seed, 'symmetric'))
        return set(random.Random(81377+seed).sample(range(len(train)), size))
    if arm in ('qwen','sky'):
        return wide | {i for i in narrow
                       if train[i]['coin'] < .8*(1-abs(train[i][arm]-int(train[i]['k']>2)))}
    if arm in ('match_qwen','match_sky'):
        count = len(candidates(train,seed,arm[6:]))-len(wide)
        order = sorted(narrow,key=lambda i:digest(['matched-control-v2',seed,train[i]['item']]))
        return wide | set(order[:count])
    raise ValueError(f'Unknown training arm {arm}')


def training(root, train, seed, arm, steps, batch):
    stem = root/f'{arm}_{seed}'
    run = json.loads(stem.with_suffix('.json').read_text())
    check((run['seed'],run['arm'],run['steps'],run['batch'])==(seed,arm,steps,batch),
          f'Wrong run or training budget for {stem}')
    check(len(run['losses'])==len(run['grad_norms'])==steps and
          all(math.isfinite(v) and v>=0 for v in run['losses']+run['grad_norms']) and
          max(run['grad_norms'])>0 and run['beta']==.1, f'Invalid learning trace for {stem}')
    # Each of the two log probabilities starts at most gap from reference.
    # The DPO softplus is 1-Lipschitz, even for a soft target.
    gap = run['init_abs_gap']
    check(0<=gap<=(.01 if run['rank']==8 else .001) and
          abs(run['losses'][0]-math.log(2))<=2*run['beta']*gap+1e-6,
          f'Initial policy differs from reference for {stem}')
    if 'direct_check_max_logp_gap' in run:
        check(run['direct_check_max_logp_gap']<=.01, f'Full forward mismatch for {stem}')
    selected = candidates(train, seed, arm)
    check(selected, f'Empty selection for {stem}')
    rng = random.Random(382094+seed)
    indices = []
    while len(indices)<steps*batch:
        order = list(range(len(train)))
        rng.shuffle(order)
        indices += [i for i in order if i in selected]
    seq = [train[i] for i in indices[:steps*batch]]
    expected = {'candidates': len(selected), 'draws': steps*batch,
                'ordered_draws_sha256':digest([r['item'] for r in seq]),
                'unique':len({r['item'] for r in seq}),
                'training_prompts':len({r['group'] for r in seq}),
                'narrow_draws':sum(r['k'] in (2,3) for r in seq)}
    for field, value in expected.items():
        check(run[field]==value, f'{field} mismatch for {stem}')
    return dict(expected, steps=steps, initial_loss=run['losses'][0],
                **adapter(stem.with_suffix('.safetensors'), run['parameters']))


def decisions(path, ids, seed, arm, reference):
    signs = {}
    for r in rows(path):
        i = r['item']
        check(r['group']==ids[i] and i not in signs and (r['seed'],r['arm'])==(seed,arm),
              f'Prediction alignment error in {path}')
        a,b,ra,rb = (r[k] for k in ('a_logp','b_logp','a_ref','b_ref'))
        check(all(math.isfinite(v) and v <= 0 for v in (a,b,ra,rb)) and
              b-a==r['policy'] and rb-ra==r['reference'], f'Invalid log probabilities in {path}')
        check(reference.setdefault(i,(ra,rb))==(ra,rb), f'Frozen reference changed for {i}')
        # Reconstruct the implicit reward via the individual action log ratios.
        signs[i] = (b-a, math.fsum([b,-rb,-a,ra]), rb-ra)
    check(signs.keys()==ids.keys(), f'Missing test items for {path}')
    check(any(s[1] for s in signs.values()), f'No preference changes for {path}')
    return signs


def metrics(items, ids, held, margins, idx):
    scores = defaultdict(list)
    strict = defaultdict(list)
    for i in items:
        count, positive = held[i]
        v = margins[i][idx]
        # Count actual endorsing votes, then normalize separately within each pair.
        votes = positive if v>0 else count-positive if v<0 else count/2
        scores[ids[i]].append(votes/count)
        if count != 2*positive:
            strict[ids[i]].append(0.5 if v==0 else int(2*votes>count))
    return {'support':fmean(map(fmean,scores.values())),
            'accuracy':fmean(map(fmean,strict.values())) if strict else None}


def verify_points(report, items, ids, held, predictions):
    errors = []
    primary = {}
    def verify(saved, value):
        if value is None:
            check(saved is None, 'Unexpected score for empty test subset')
        else:
            errors.append(abs(value-saved['estimate']))

    for mode, idx in [('policy',0),('implicit',1)]:
        summaries = []
        for seed, data in predictions.items():
            row = {a:metrics(items,ids,held,p,idx) for a,p in data.items()}
            if mode=='policy':
                row['base'] = metrics(items,ids,held,next(iter(data.values())),2)
            summaries.append((report['by_seed'][str(seed)][mode], row))
        pooled = {a:{k:fmean(val[a][k] for _,val in summaries) if v is not None else None
                     for k,v in scores.items()} for a,scores in row.items()}
        summaries.append((report['mean'][mode], pooled))
        for part, estimates in summaries:
            check(part['arms'].keys()==estimates.keys(), 'Incomplete evaluation arms')
            for arm, scores in estimates.items():
                for k, v in scores.items():
                    verify(part['arms'][arm][k],v)
            if {'random','symmetric'}<=estimates.keys():
                check('symmetric_minus_random' in part['contrasts'],'Missing primary contrast')
            for name, contrast in part['contrasts'].items():
                a,b = name.split('_minus_')
                for k, v in estimates[a].items():
                    verify(contrast[k],v-estimates[b][k] if v is not None else None)
        if {'random','symmetric'}<=pooled.keys():
            primary[mode] = pooled['symmetric']['support']-pooled['random']['support']
    check(errors and all(v<=1e-12 for v in errors), f'Point estimate mismatch, max error {max(errors)}')
    return {'pairs':len(items), 'prompts':len({ids[i] for i in items}), 'checked_points':len(errors),
            'max_abs_error':max(errors),'symmetric_minus_random_support':primary}


def audit(args):
    evaluation = json.loads(args.evaluation.read_bytes())
    hashes = evaluation['inputs']
    held = json.loads(args.held.read_bytes())
    check(sha256(args.held.read_bytes()).hexdigest()==hashes['held_sha256'], 'Changed held votes')
    test = list(rows(args.held.with_name('test.jsonl')))
    ids = {r['item']:r['group'] for r in test}
    check(len(test)==len(ids) and ids.keys()==held.keys(), 'Invalid test or held roster')
    root = args.pred_dir.parent
    seeds = sorted(map(int,evaluation['by_seed']))
    arms = sorted(evaluation['mean']['implicit']['arms'])
    data = args.data or (args.held.parent.parent if args.pred_dir.name=='extra' else args.held.parent)
    runs, predictions, reference = {}, {}, {}
    for seed in seeds:
        train = list(rows(data/f'train_{seed}.jsonl'))
        check({r['group'] for r in train}.isdisjoint(ids.values()) and
              {r['item'] for r in train}.isdisjoint(ids), 'Train/test overlap')
        predictions[seed] = {}
        for arm in arms:
            key = f'{arm}_{seed}'
            path = args.pred_dir/(key+'.pred.jsonl')
            check(sha256(path.read_bytes()).hexdigest()==hashes['predictions_sha256'][path.name],
                  f'Changed predictions in {path}')
            predictions[seed][arm] = decisions(path,ids,seed,arm,reference)
            runs[key] = training(root,train,seed,arm,args.steps,args.batch)
    checks = {'all':verify_points(evaluation, list(ids), ids, held, predictions)}
    if 'by_split' in evaluation:
        raw = args.held.with_name('test_splits.json').read_bytes()
        check(sha256(raw).hexdigest()==hashes['splits_sha256'], 'Changed split labels')
        splits = json.loads(raw)
        check(set(splits.values())==evaluation['by_split'].keys(), 'Missing test split')
        for name, part in evaluation['by_split'].items():
            items = [i for i in ids if splits[i]==name]
            checks[name] = verify_points(part, items, ids, held, predictions)
    return {'scope':'Independent standard-library replay of schedules and held-vote point estimates. '
                    'Checks training logs and adapter values. No model inference or bootstrap replay.',
            'seeds':seeds, 'arms':arms, 'checks':checks, 'training':runs}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pred-dir','held','evaluation','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--data',type=Path,help='Directory containing train_<seed>.jsonl')
    parser.add_argument('--steps',type=int,default=68)
    parser.add_argument('--batch',type=int,default=16)
    args = parser.parse_args()
    result = audit(args)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Verified',len(result['training']),'training runs and',
          sum(x['checked_points'] for x in result['checks'].values()),'point estimates.')
