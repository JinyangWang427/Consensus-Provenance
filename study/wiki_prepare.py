"""Two-stage preparation of Wikipedia Talk Labels, Personal Attacks v6.

Source processing only decodes attack values on the source side of the global
worker partition. Test ballot maps are private local inputs to the later audit.
Use a local output directory excluded from version control.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


VOTES = 'attack_annotations.tsv'
COMMENTS = 'attack_annotated_comments.tsv'
FILES = {
    VOTES: ('https://ndownloader.figshare.com/files/7554637',
            'eb97decf252083d359273fe358d7b212614ead2119310c10601fd575fb91b5cf'),
    COMMENTS: ('https://ndownloader.figshare.com/files/7554634',
               '35348ef473842424f78bee54e83125064eddfbc250ebe49b4258a462a2509126'),
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inputs(public):
    public.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in FILES.items():
        path = public / name
        if not path.exists():
            with NamedTemporaryFile(dir=public, delete=False) as tmp:
                with urlopen(url, timeout=180) as src:
                    shutil.copyfileobj(src, tmp)
            downloaded = Path(tmp.name)
            if sha(downloaded) != expected:
                raise ValueError(f'Invalid download digest for {name}')
            downloaded.replace(path)
        if sha(path) != expected:
            raise ValueError(f'Input digest mismatch for {name}')


@lru_cache(maxsize=None)
def held(worker):
    key = ('reserved-worker:' + str(worker)).encode('ascii')
    return int(hashlib.sha256(key).hexdigest()[:16], 16) % 3 == 0


def metadata(path):
    rows = {}
    with path.open('rb') as stream:
        if next(stream).rstrip() != b'rev_id\tcomment\tyear\tlogged_in\tns\tsample\tsplit':
            raise ValueError('Unexpected comment table')
        for line in stream:
            item = int(line[:line.index(b'\t')])
            _, sample, split = line.rstrip(b'\r\n').rsplit(b'\t', 2)
            if split not in (b'train', b'dev', b'test') or sample not in (b'blocked', b'random'):
                raise ValueError('Unexpected sampling stratum')
            if item in rows:
                raise ValueError('Repeated comment ID')
            rows[item] = (split.decode('ascii'), sample.decode('ascii'))
    return rows


def worker_rows(path):
    """Parse only the leading identifiers. Treat the rest of the line as opaque."""
    with path.open('rb') as stream:
        header = next(stream).rstrip().split(b'\t')
        if header[:2] != [b'rev_id', b'worker_id'] or header[-1] != b'attack':
            raise ValueError('Unexpected annotation table')
        for line in stream:
            i = line.index(b'\t')
            j = line.index(b'\t', i+1)
            yield int(line[:i]), int(line[i+1:j]), line


def attack_value(line):
    vote = float(line.rsplit(b'\t', 1)[1])
    if vote not in (0, 1):
        raise ValueError('Expected a binary attack ballot')
    return int(vote)


def save(path, payload):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        f.write(payload)
    Path(f.name).replace(path)


def source(public, out):
    frame = metadata(public / COMMENTS)
    by_item = {i: set() for i in frame}
    pool = set()
    yes = Counter()
    for item, worker, line in worker_rows(public / VOTES):
        if worker in by_item[item]:
            raise ValueError('Duplicate person on one comment')
        by_item[item].add(worker)
        pool.add(worker)
        if held(worker) or frame[item][0] == 'dev':
            continue
        yes[item] += attack_value(line)

    sources = []
    counts = {}
    for split in ('train', 'test'):
        info = Counter()
        original, reserved = set(), set()
        for item in sorted(frame):
            cohort, sample = frame[item]
            if cohort != split:
                continue
            info['comments'] += 1
            target = {w for w in by_item[item] if held(w)}
            source_workers = by_item[item] - target
            if len(source_workers) < 5 or len(target) < 2:
                continue
            original.update(source_workers)
            reserved.update(target)
            info[sample] += 1
            info['eligible'] += 1
            info['source_votes'] += len(source_workers)
            info['held_votes'] += len(target)
            sources.append(dict(item=str(item), split=split, sample=sample,
                                n=len(source_workers), yes=yes[item], held_n=len(target)))
        counts[split] = dict(info, source_workers=len(original), held_workers=len(reserved),
                             overlap=len(original & reserved))
    if counts['train']['eligible'] != 55001 or counts['test']['eligible'] != 19995:
        raise ValueError('Worker partition does not reproduce the ID-only census')
    save(out / 'source.jsonl', ''.join(json.dumps(r, separators=(',', ':'))+'\n' for r in sources))
    summary = dict(total_comments=len(frame), total_workers=len(pool),
                   total_votes=sum(map(len, by_item.values())),
                   total_reserved_workers=sum(map(held, pool)), splits=counts,
                   input_sha256={f: v[1] for f, v in FILES.items()},
                   source_sha256=sha(out / 'source.jsonl'))
    save(out / 'counts.json', json.dumps(summary, indent=2, sort_keys=True)+'\n')
    print(json.dumps(summary, sort_keys=True))


def reserved(public, out):
    summary = json.loads((out / 'counts.json').read_text())
    if summary['source_sha256'] != sha(out / 'source.jsonl'):
        raise ValueError('Source file changed')
    frame = metadata(public / COMMENTS)
    workers = {str(k): {} for k, (split, _) in frame.items() if split == 'test'}
    for item, worker, line in worker_rows(public / VOTES):
        if frame[item][0] != 'test':
            continue
        row = workers[str(item)]
        if str(worker) in row:
            raise ValueError('Duplicate person on one test comment')
        row[str(worker)] = attack_value(line)
    target = {}
    with (out / 'source.jsonl').open() as stream:
        for src in map(json.loads, stream):
            if src['split'] != 'test':
                continue
            item = src['item']
            row = workers[item]
            target[item] = {w: v for w, v in row.items() if held(int(w))}
            votes = [v for w, v in row.items() if not held(int(w))]
            if (len(votes), sum(votes), len(target[item])) != (src['n'], src['yes'], src['held_n']):
                raise ValueError('Source and target files do not agree')
    test = summary['splits']['test']
    if len(workers) != test['comments'] or len(target) != test['eligible']:
        raise ValueError('Incorrect audit cohort size')
    for name, obj in [('reserved.json', target), ('workers.json', workers)]:
        save(out / name, json.dumps(obj, sort_keys=True, separators=(',', ':'))+'\n')
        print(name, len(obj), sha(out / name))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('source', 'reserved'))
    parser.add_argument('--public', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    inputs(args.public)
    args.out.mkdir(parents=True, exist_ok=True)
    (source if args.stage == 'source' else reserved)(args.public, args.out)
