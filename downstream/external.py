"""Additional official valid2 prompts with a reserved human comparison per prompt.

This is an out-of-sample check for training, not a new human annotation study.
It reuses the archive and the same global worker partition. No vote direction
enters the ranking among eligible pairs or the prompt ordering.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from downstream.prepare import ROOT, checksum, digest, norm, text_only, write_lines


def prompt(info):
    if info['post']:
        canonical = json.dumps([info.get('subreddit'),info.get('title'),info['post']],ensure_ascii=False)
        group = digest('Reddit\0'+canonical)
        content = (info['title']+'\n\n' if info.get('title') else '') + info['post']
        return ('reddit_extra', group, 'Summarize the following Reddit post.\n\n'+content, info['post'])
    if info['article']:
        return ('cnn_dm', digest('CNN-DM\0'+info['article']),
                'Summarize the following news article.\n\n'+info['article'], info['article'])
    return None


def document_id(info):
    return (info['site'] if info['article'] else 'Reddit', info['id'])


def existing(data, paths, history):
    """Block historical groups by ID only, without using their vote counts."""
    train = sorted(data.glob('train_*.jsonl'))[0]
    known = {}
    responses = set()
    for file in (train,data/'test.jsonl'):
        with file.open() as stream:
            for row in map(json.loads,stream):
                known[row['group']] = row['prompt']
                responses.update((norm(row['a']),norm(row['b'])))
    pilot = len(known)
    previous = defaultdict(set)
    if history:
        with history.open() as stream:
            for row in map(json.loads,stream):
                if row['dataset'] in ('Reddit','CNN-DM'):
                    previous[row['dataset']].add(row['group'])
                    known.setdefault(row['group'],None)
    ids, bodies = set(), {}
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=['info'],batch_size=3000):
            for info in batch.column(0).to_pylist():
                p = prompt(info)
                if p and p[1] in known:
                    if known[p[1]] is not None and known[p[1]] != p[2]:
                        raise ValueError('Prompt join mismatch')
                    known[p[1]] = p[2]
                    ids.add(document_id(info))
                    bodies[p[1]] = p[3]
    if set(bodies) != set(known):
        raise ValueError('Expected all original pilot prompts')
    return known, ids, responses, bodies, pilot, {k:len(v) for k,v in previous.items()}


def candidates(path, known, existing_ids, existing_answers):
    """Canonicalize choices and resolve contradictory repeats within each worker."""
    text, votes = {}, defaultdict(dict)
    counts = defaultdict(Counter)
    columns = ['split','info','worker','choice','summaries']
    for batch in pq.ParquetFile(path).iter_batches(columns=columns,batch_size=3000):
        for row in batch.to_pylist():
            if row['split'] != 'valid2':
                continue
            info = row['info']
            p = prompt(info)
            if not p:
                continue
            split, g, question, body = p
            stats = counts[split]
            stats['original_rows'] += 1
            if g in known or document_id(info) in existing_ids:
                stats['existing_prompt_rows'] += 1
                continue
            if row['worker'] is None or not str(row['worker']).strip():
                continue
            worker = str(row['worker'])
            if int(digest('reserved-worker:'+worker)[:16],16) % 3:
                continue
            if row['choice'] not in (0,1) or len(row['summaries'])!=2:
                continue
            answers = [s['text'] for s in row['summaries']]
            a,b = sorted(answers)
            if not a.strip() or not b.strip() or norm(a)==norm(b):
                stats['empty_or_equal_answer_rows'] += 1
                continue
            if norm(a) in existing_answers or norm(b) in existing_answers:
                stats['existing_answer_rows'] += 1
                continue
            key = digest('external-valid2\0'+'\0'.join([g,a,b]))
            if key not in text:
                text[key] = dict(item=key, group=g, prompt=question, a=a, b=b,
                                 split=split, body=body, doc=document_id(info))
            choice = int(answers[row['choice']] == b)
            if votes[key].setdefault(worker,choice) != choice:
                votes[key][worker] = None
    pairs = defaultdict(list)
    ballots = {}
    for key, offered in votes.items():
        valid = {w:v for w,v in offered.items() if v is not None}
        if valid:
            pairs[text[key]['group']].append(text[key])
            ballots[key] = valid
            counts[text[key]['split']]['eligible_pairs'] += 1
    return pairs, ballots, counts


class Dedup:
    """Check normalized documents and Jaccard >= 0.8 on consecutive five-word sets."""
    def __init__(self):
        self.exact = set()
        self.length = {}
        self.inverted = defaultdict(list)

    def duplicate(self, text, register_all=False):
        normalized = norm(text)
        signature = digest(normalized)
        if signature in self.exact:
            return 'normalized'
        words = normalized.split()
        shingles = {tuple(words[i:i+5]) for i in range(len(words)-4)}
        shared = Counter(doc for key in shingles for doc in self.inverted.get(key,()))
        if not register_all and any(5*v >= 4*(len(shingles)+self.length[k]-v) for k,v in shared.items()):
            return 'near'
        self.exact.add(signature)
        self.length[signature] = len(shingles)
        for key in shingles:
            self.inverted[key].append(signature)
        return None


def run(public, data, out, history=None):
    paths = [public/f'reddit-{part}.parquet' for part in ('train','validation')]
    pins = json.loads((ROOT/'study/inputs.json').read_text())
    for path in paths:
        if checksum(path)!=pins[path.name]['sha256']:
            raise ValueError('Unexpected public data file')
    known, ids, answers, bodies, pilot, previous = existing(data,paths,history)
    pairs, ballots, counts = candidates(paths[1],known,ids,answers)
    dedup = Dedup()
    for value in bodies.values():
        dedup.duplicate(value,register_all=True)
    seen_prompts = {norm(t) for t in known.values()}
    records, held, splits, workers = [], {}, {}, defaultdict(set)
    # Hash ranking makes any prefix independent of target labels.
    for g in sorted(pairs,key=lambda group:digest('valid2-prompt-v1/'+group)):
        r = min(pairs[g],key=lambda row:digest('valid2-pair-v1/'+row['item']))
        split, key = r['split'],r['item']
        stats = counts[split]
        stats['eligible_prompts'] += 1
        if r['doc'] in ids or norm(r['prompt']) in seen_prompts:
            stats['repeat_prompt'] += 1
            continue
        match = dedup.duplicate(r['body'])
        if match:
            stats[match+'_duplicate_prompt'] += 1
            continue
        ids.add(r['doc'])
        seen_prompts.add(norm(r['prompt']))
        records.append(text_only(r))
        values = ballots[key]
        held[key] = [len(values),sum(values.values())]
        splits[key] = split
        workers[split].update(values)
        stats['prompts'] += 1
        stats['held_votes'] += len(values)
    for name, pool in workers.items():
        counts[name]['held_workers'] = len(pool)
    if set(workers) != {'reddit_extra','cnn_dm'} or len(held)!=len(records):
        raise ValueError('Missing external cohort or repeated item')
    out.mkdir(parents=True,exist_ok=True)
    write_lines(out/'test.jsonl',records)
    for file, rows in (('held.json',held),('test_splits.json',splits)):
        (out/file).write_text(json.dumps(rows,sort_keys=True)+'\n')
    summary = {'scope':'Additional valid2 prompts, same archive and reserved workers. One hash-ranked comparison per prompt.',
               'selection':'Eligible pairs require a reserved ballot. Panel size and target direction do not rank them.',
               'dedup':'Exclude historical and pilot prompt IDs, normalized prompts and bodies, plus normalized pilot answers. Exclude five-word body Jaccard >= 0.8.',
               'excluded_pilot_prompts':pilot, 'historical_prompts_by_dataset':previous,
               'excluded_unique_prompts':len(known), 'history_sha256':checksum(history) if history else None,
               'cohorts':counts, 'items':len(records),
               'worker_overlap_between_extra_cohorts':len(workers['reddit_extra'] & workers['cnn_dm']),
               'output_sha256':{file:checksum(out/file) for file in ('test.jsonl','held.json','test_splits.json')}}
    (out/'manifest.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history',type=Path,help='Prior source.jsonl. Exclude all prior Reddit and CNN-DM prompt groups.')
    for arg in ('public','data','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args = parser.parse_args()
    run(args.public,args.data,args.out,args.history)
