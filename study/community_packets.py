"""Verify public Community Alignment shards and partition first-turn votes for a blind audit."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request

import pyarrow.parquet as pq

REVISION = '4d21f8db61c857e7d3aab33cbc3c6caf14a12df6'
BASE = f'https://huggingface.co/datasets/facebook/community-alignment-dataset/resolve/{REVISION}/default/train/'
SHARDS = {
    '0000.parquet': '82fbaba1939bb37dfbbfdc5089ce951c7d699e9de4256880a5982c4adbf8b7d6',
    '0001.parquet': 'c313814a4d19c5be26bfb9465cbc6c2ab63f0cfca1734c0413beb2f3f9b231cf',
    '0002.parquet': 'c9e823ed83e02830b98651fee8126571e1e3fb961277d6081f22c3c3b7670101',
}
SLOTS = ['response_' + letter for letter in 'abcd']


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def checksum(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def verified_shards(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in SHARDS.items():
        path = directory / name
        if not path.exists():
            with NamedTemporaryFile(dir=directory, delete=False) as temp:
                pending = Path(temp.name)
                try:
                    with urllib.request.urlopen(BASE + name, timeout=150) as response:
                        while chunk := response.read(1024 * 1024):
                            temp.write(chunk)
                    temp.flush()
                    if checksum(pending) != expected:
                        raise ValueError(f'Incomplete or changed download: {name}')
                    pending.replace(path)
                finally:
                    pending.unlink(missing_ok=True)
        if checksum(path) != expected:
            raise ValueError(f'Unexpected shard digest: {name}')
        yield path


def packets(data, out):
    out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    menus = {}
    ballots = defaultdict(dict)
    columns = ['assigned_lang', 'annotator_id', 'first_turn_prompt',
               *['first_turn_' + slot for slot in SLOTS], 'first_turn_preferred_response']
    for path in verified_shards(data):
        for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=1024):
            for row in batch.to_pylist():
                counts['raw_rows'] += 1
                lang, worker, prompt = (row[c] for c in columns[:3])
                answers = [row['first_turn_' + slot] for slot in SLOTS]
                if (worker is None or not str(worker).strip() or not lang or not prompt or not prompt.strip()
                        or any(not x or not x.strip() for x in answers) or len(set(answers)) != 4):
                    counts['incomplete_or_nonunique_menu_rows'] += 1
                    continue
                item = digest(lang, prompt, sorted(answers))
                if item not in menus:
                    focal = sorted(answers, key=lambda x: digest('community-focal-v1', item, x))[:2]
                    fit = int(digest('community-fit-v1', lang, prompt)[:16], 16) % 5 == 0
                    menus[item] = (lang, digest(lang, prompt), fit, focal)
                worker = str(worker)
                if worker in ballots[item]:
                    if ballots[item][worker] != 'repeat':
                        counts['removed_repeat_worker_menu_groups'] += 1
                    ballots[item][worker] = 'repeat'
                    counts['additional_repeat_exposures'] += 1
                    continue
                choice = row['first_turn_preferred_response']
                value = 'invalid'
                if choice in SLOTS:
                    selected = answers[SLOTS.index(choice)]
                    focal = menus[item][3]
                    value = focal.index(selected) if selected in focal else 'other'
                ballots[item][worker] = value

    source, roster, target = {}, {}, {}
    people = {role: set() for role in ('source', 'reserved')}
    for item in sorted(menus):
        lang, group, fit, _ = menus[item]
        src, held = {}, {}
        target_total = 0
        for worker, value in ballots[item].items():
            if value == 'repeat':
                continue
            is_reserved = int(digest('external-chat-workers-v1', worker)[:16], 16) % 3 == 0
            role = 'reserved' if is_reserved else 'source'
            worker_key = digest('community-participant', worker)
            people[role].add(worker_key)
            counts[f'{role}_' + ('focal' if isinstance(value, int) else value)] += 1
            if is_reserved:
                target_total += 1
            if isinstance(value, int):
                (held if is_reserved else src)[worker_key] = value
        source[item] = {'lang': lang, 'group': group, 'fit': fit, 'n': len(src), 'yes': sum(src.values())}
        roster[item] = {'workers': sorted(held), 'total': target_total}
        if held:
            target[item] = held
    if people['source'] & people['reserved']:
        raise ValueError('Overlapping worker roles')
    counts.update({'unique_four_response_menus': len(menus), 'source_people': len(people['source']),
                   'reserved_people': len(people['reserved']), 'overlapping_people': 0})
    counted = sum(counts[f'{role}_{kind}'] for role in people for kind in ('focal', 'other', 'invalid'))
    if counted + counts['additional_repeat_exposures'] + counts['removed_repeat_worker_menu_groups'] + counts['incomplete_or_nonunique_menu_rows'] != counts['raw_rows']:
        raise ValueError('Row ledger does not balance')
    for role in people:
        counts.setdefault(role + '_invalid', 0)
    for filename, obj in [('source', source), ('roster', roster), ('reserved', target), ('frame', counts)]:
        write_json(out / (filename + '.json'), obj)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    packets(args.data, args.out)
