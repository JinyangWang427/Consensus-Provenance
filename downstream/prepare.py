"""Reconstruct the official Reddit train/validation split for the DPO pilot.

Training reads only source counts, judge margins and text. The archive-wide audit
file is never read. Evaluation ballots are reconstructed from validation only.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def source_index(path):
    result = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            if set(row) != {'dataset', 'mode', 'group', 'item', 'source'} or row['mode'] == 'all':
                raise ValueError('Expected unpooled source records only')
            if row['dataset'] != 'Reddit' or row['mode'] != 'reserved' or row['source'][0] < 5:
                continue
            if row['item'] in result:
                raise ValueError('Duplicate source key')
            result[row['item']] = row
    return result


def judges(source, name):
    choices = {}
    for fold, prefix in enumerate(('reddit-fold0-', 'reddit-')):
        with gzip.open(ROOT/'results'/f'{prefix}{name}.jsonl.gz', 'rt') as stream:
            for row in map(json.loads, stream):
                key, value = row['item'], row['margin']
                if (key in choices or not math.isfinite(value) or
                        int(source[key]['group'][:16], 16) % 2 != fold):
                    raise ValueError('Incorrect judge score or duplicate key')
                choices[key] = 1 if value > 0 else 0 if value < 0 else .5
    if choices.keys() != source.keys():
        raise ValueError('Incomplete judge coverage')
    return choices


def records(path, source, validation):
    # Match study/prepare.py and study/reddit_judges.py including answer order.
    columns = ['info', 'summaries', 'split'] + (['worker', 'choice'] if validation else [])
    out, ballot = {}, defaultdict(dict)
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=3000):
        for r in batch.to_pylist():
            i = r['info']
            if not i['post'] or len(r['summaries']) != 2:
                continue
            text = [v['text'] for v in r['summaries']]
            a, b = sorted(text)
            g = digest('Reddit\0'+json.dumps([i.get('subreddit'), i.get('title'), i['post']], ensure_ascii=False))
            key = digest('Reddit\0reserved\0'+digest('\0'.join([g, a, b])))
            if key not in source:
                continue
            if g != source[key]['group'] or a == b:
                raise ValueError('Inconsistent source key')
            if r['split'] not in (('valid1','valid2') if validation else ('train',)):
                raise ValueError('Unknown official partition')
            if key in out and out[key]['official'] != r['split']:
                raise ValueError('One answer pair belongs to different official partitions')
            if key not in out:
                post = (i['title']+'\n\n' if i.get('title') else '')+i['post']
                out[key] = dict(item=key, group=g, prompt='Summarize the following Reddit post.\n\n'+post,
                                a=a, b=b, post=i['post'], post_id=i['id'], official=r['split'])
            if validation and r['choice'] in (0, 1) and r['worker'] is not None:
                w = str(r['worker'])
                if not w.strip():
                    continue
                value = int(text[r['choice']] == b)
                if ballot[key].setdefault(w, value) != value:
                    ballot[key][w] = None
    return out, ballot


def split_audit(train, test):
    def fields(r):
        return {'prompt_hash': r['group'], 'post_id': r['post_id'], 'post': r['post'],
                'normalized_post': norm(r['post']), 'normalized_prompt': norm(r['prompt']),
                'normalized_pair': tuple(sorted((norm(r['a']), norm(r['b']))))}
    seen = defaultdict(set)
    for row in test.values():
        for name, value in fields(row).items():
            if value is not None:
                seen[name].add(value)
    overlap = {key: set() for key in seen}
    excluded = set()
    for row in train.values():
        for name, value in fields(row).items():
            if value in seen[name]:
                overlap[name].add(value)
                excluded.add(row['group'])
    def responses(rows):
        return {norm(row[a]) for row in rows.values() for a in ('a','b')}
    return excluded, {**{k:len(v) for k,v in overlap.items()},
                      'normalized_individual_response':len(responses(train) & responses(test))}


def near_duplicates(train, test):
    """Exact cross-split Jaccard over consecutive five-word sets of normalized posts."""
    def shingles(rows):
        posts = {r['group']:r['post'] for r in rows.values()}
        for post in posts.values():
            words = norm(post).split()
            yield {tuple(words[i:i+5]) for i in range(len(words)-4)}

    left, right = list(shingles(train)), list(shingles(test))
    index = defaultdict(list)
    for i, group in enumerate(right):
        for shingle in group:
            index[shingle].append(i)
    similarities = []
    for group in left:
        counts = Counter(i for shingle in group for i in index[shingle])
        similarities.extend(v/(len(group)+len(right[i])-v) for i,v in counts.items())
    return {'train_test_prompt_pairs':len(left)*len(right),
            'prompts_shorter_than_five_words':sum(not s for s in left+right),
            'max_normalized_post_fivegram_jaccard':max(similarities,default=0.),
            'above_or_equal_to_0.8':sum(x>=.8 for x in similarities)}


def validation_votes(test, records, source):
    held = {}
    workers = [set(),set()]
    for key in sorted(test):
        groups = [[],[]]
        for worker, value in records[key].items():
            if value is None:
                continue
            reserved = int(digest('reserved-worker:'+worker)[:16],16) % 3 == 0
            groups[reserved].append(value)
            workers[reserved].add(worker)
        src, target = groups
        if [len(src),sum(src)] != source[key]['source'] or not target:
            raise ValueError('Validation workers do not reproduce the source split')
        held[key] = [len(target),sum(target)]
    if workers[0] & workers[1]:
        raise ValueError('Source and held worker overlap')
    return held, {'source_workers':len(workers[0]), 'held_workers':len(workers[1]),
                  'worker_overlap':0, 'held_ballots':sum(n for n,_ in held.values())}


def sample(seed, key, counts):
    # A uniform sample of five distinct ballots given the source counts.
    # Separate keyed random streams make all methods share one panel and one coin.
    def rng(task):
        return np.random.Generator(np.random.PCG64(int(digest(f'dpo-v1/{task}/{seed}/{key}'),16)))
    n, yes = counts
    return int(rng('panel').hypergeometric(yes,n-yes,5)), float(rng('coin').random())


def metadata(rows):
    return {'pairs':len(rows), 'prompts':len({r['group'] for r in rows.values()}),
            'official':{name:{'pairs':sum(r['official']==name for r in rows.values()),
                              'prompts':len({r['group'] for r in rows.values() if r['official']==name})}
                        for name in sorted({r['official'] for r in rows.values()})},
            'original_hash_folds':dict(Counter(str(int(r['group'][:16],16)%2) for r in rows.values()))}


def text_only(row):
    return {field:row[field] for field in ('item','group','prompt','a','b')}


def write_lines(path, rows):
    with path.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')


def run(public, data, out, seeds):
    out.mkdir(parents=True, exist_ok=True)
    src_path = data/'independent-source.jsonl'
    source = source_index(src_path)
    pins = json.loads((ROOT/'study/inputs.json').read_text())
    files = [public/f'reddit-{part}.parquet' for part in ('train','validation')]
    for path in files:
        if checksum(path) != pins[path.name]['sha256']:
            raise ValueError(f'Unexpected public file {path.name}')
    train, _ = records(files[0], source, False)
    test, votes = records(files[1], source, True)
    if (train.keys() | test.keys()) != source.keys() or train.keys() & test.keys():
        raise ValueError('Official splits must partition the archive')
    before = metadata(train)
    exclude, collisions = split_audit(train,test)
    train = {k:r for k,r in train.items() if r['group'] not in exclude}
    if split_audit(train,test)[0]:
        raise ValueError('Unresolved train/test collision')
    near = near_duplicates(train,test)
    if near['above_or_equal_to_0.8']:
        raise ValueError('Investigate possible near duplicates before training')
    models = {name:judges(source,name) for name in ('qwen','sky')}
    stats = {'dataset':'openai/summarize_from_feedback, comparisons, Reddit only',
             'original_hash_folds':'Recombined before using official train and validation.',
             'split_overlap_before_filter':collisions, 'normalization':'NFKC, casefold, collapse whitespace',
             'near_duplicate_check':near,
             'excluded_training_prompts':len(exclude), 'train_before_filter':before, 'train':metadata(train),
             'test':metadata(test), 'seeds':{}, 'input_sha256':{p.name:checksum(p) for p in [*files,src_path]},
             'panels':'Uniform five-vote sample without replacement. One shared independent release coin per item and seed.',
             'labels':'Responses sorted lexicographically. Positive votes and positive judge scores favor b.'}
    outputs = []
    for seed in seeds:
        rows = []
        for key in sorted(train):
            k, coin = sample(seed,key,source[key]['source'])
            rows.append(dict(**text_only(train[key]), k=k, coin=coin, qwen=models['qwen'][key],sky=models['sky'][key]))
        path = out/f'train_{seed}.jsonl'
        write_lines(path, rows)
        outputs.append(path)
        def accept(r, judge):
            if r['k'] not in (2,3):
                return True
            p = r[judge] if judge else .5
            return r['coin'] < .8*(p if r['k']>=3 else 1-p)
        stats['seeds'][str(seed)] = {
            'minority_counts':[sum(min(r['k'],5-r['k'])==j for r in rows) for j in range(3)],
            'retained':{judge or 'symmetric':sum(accept(r,judge) for r in rows) for judge in (None,'qwen','sky')}}
    held, checks = validation_votes(test,votes,source)
    stats['test'].update(checks)
    write_lines(out/'test.jsonl', (text_only(test[k]) for k in sorted(test)))
    partitions = {k:v['official'] for k,v in test.items()}
    (out/'test_splits.json').write_text(json.dumps(partitions,sort_keys=True)+'\n')
    (out/'held.json').write_text(json.dumps(held, sort_keys=True)+'\n')
    stats['output_sha256'] = {p.name:checksum(p) for p in [*outputs,out/'test.jsonl',out/'held.json',out/'test_splits.json']}
    (out/'manifest.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n')
    print(json.dumps(stats, indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data','public','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[17,43,89])
    args = parser.parse_args()
    run(args.public,args.data,args.out,args.seeds)
