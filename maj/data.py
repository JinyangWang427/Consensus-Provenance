"""Build reproducible majority-vote panels from public raw Parquet files.

Run from repository root, either with --cache ../exp_idea4_gp_condorcet/data
for the existing pinned source cache or without --cache to fetch the files.
The NPZ keys are ids, group (first-appearance codes per question, -1 absent),
grade (published Boolean masked by successful parsing), and tokens (source
completion lengths). The order is the published slot index, including failures.

The hard MATH split and parser reproduce the local exp_idea4_gp_condorcet
eval/prepare_hard.py and eval/acquire_rollouts.py::math_sample. PRICE follows
eval/price3.py::encode with fallback disabled. Reference snapshot 74f5f2f5.
Do not import those projects at runtime or adjudicate grades across slots.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
import time
import unicodedata

import numpy as np
import pyarrow.parquet as pq


DEFAULT = Path(__file__).resolve().parents[1] / 'data' / 'maj'
PRICE = 'zach-wang/PRICE-rollouts'
MATH = 'ChrisMcCormick/math-rollouts'
REV = {PRICE: '361fd8185d9f4391cc0f775477bee13ae635e5e4',
       MATH: '52a6d84f695f0f6820ee4c6d26d0f0b1d00b79a6'}
FILES = {
    'qwen': (PRICE, 'cells/qwen25-1.5b_math500/pools/pool.parquet', 32590958,
             '9858914a2680aaf101c6e3bcb422e7e7515545bf2dfc6475649d0e822e02fa25'),
    'llama': (PRICE, 'cells/llama32-3b_math500/pools/pool.parquet', 40004624,
              '0dc51839295b41668d1ccf2dd2a62cb01aa57c436fed390fc30ae6dfd5fad31e'),
    'questions': (PRICE, 'cells/llama32-3b_math500/pools/queries.parquet', 66917,
                  '9b1ccae448c8ee07cecb97e9aa78cd3c50ea1884dcaa0a5101769f1e31e1772d'),
    'problems': (MATH, 'problems/math_problems.parquet', 3441470,
                 'ad88738cda8ceb1973102a9cdc1e377b4c00ecaa2716aad6082216348fd70736'),
    'hard': (MATH, 'generations/qwen2.5-math-1.5b/math12k_L4_5_K64.parquet', 405640414,
             'a7f8cc2523185e38ea335067866e04c7b4f44138a9029944a0442fbf534ca093')
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def get(name, cache, out, offline):
    repo, rel, size, expected = FILES[name]
    head = Path('phase3/price') if repo == PRICE else Path('sources') / repo
    key = head / REV[repo] / rel
    dest = out / 'raw' / key
    url = f'https://huggingface.co/datasets/{repo}/resolve/{REV[repo]}/{rel}'
    return fetch(dest, url, size, expected, offline, cache / key if cache else None)


def fetch(dest, url, size, expected, offline, mirror=None):
    """Read a digest-verified file or fetch it from a revision-pinned URL."""
    meta = dict(url=url, bytes=size, sha256=expected)
    for path in ([mirror] if mirror else []) + [dest]:
        if path.exists():
            require(path.stat().st_size == size and digest(path) == expected, f'Corrupt {path}')
            return path, meta
    if offline:
        raise FileNotFoundError(dest)
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        part = Path(temp) / 'download'
        for attempt in range(4):
            try:
                offset = part.stat().st_size if part.exists() else 0
                hdr = {'Range': f'bytes={offset}-'} if offset else {}
                with requests.get(url, stream=True, timeout=(20, 150), headers=hdr) as r:
                    r.raise_for_status()
                    with part.open('ab' if offset and r.status_code == 206 else 'wb') as stream:
                        for chunk in r.iter_content(1 << 20):
                            stream.write(chunk)
                require(part.stat().st_size == size and digest(part) == expected, f'Bad {url}')
                part.replace(dest)
                return dest, meta
            except (ValueError, requests.RequestException):
                if attempt == 3:
                    raise
                if part.exists() and part.stat().st_size >= size:
                    part.unlink()
                time.sleep(2 ** attempt)


def math_key(text):
    """Normalize the last complete box after the final thinking tag."""
    text = text.rsplit('</think>', 1)[-1]
    for box in reversed(list(re.finditer(r'\\(?:boxed|fbox)\s*\{', text))):
        depth = 1
        for i in range(box.end(), len(text)):
            if text[i - 1] == '\\':
                continue
            depth += int(text[i] == '{') - int(text[i] == '}')
            if depth == 0:
                ans = re.sub(r'\\(?:left|right)\b|\\[,!;]|[\s$]', '', text[box.end():i])
                return re.sub(r'\\[dt]frac', r'\\frac', ans) or None
    return None


def normalized(text):
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def split(paths):
    meta = pq.read_table(paths['problems'], columns=[
        'source_idx', 'problem', 'level', 'unique_id', 'split']).to_pylist()
    meta.sort(key=lambda r: r['source_idx'])
    seen = {normalized(r['problem']) for r in meta if r['split'] == 'math500'}
    price = pq.read_table(paths['questions'], columns=['query_id', 'question']).to_pylist()
    require([r['query_id'] for r in price] == list(range(500)), 'PRICE question IDs')
    require(seen == {normalized(r['question']) for r in price}, 'MATH500 inventory mismatch')
    kept, dropped = {}, []
    for part in ['train', 'test']:
        ids = set()
        for r in meta:
            if r['split'] == part and r['level'] in (4, 5):
                stem = normalized(r['problem'])
                if stem in seen:
                    dropped.append(r['unique_id'])
                    continue
                seen.add(stem)
                ids.add(r['unique_id'])
        kept[part] = ids
    require(len(kept['train']) == 3991 and len(kept['test']) == 2275, 'MATH split')
    return kept['test'], dropped


def panels(path, hard_ids=None):
    hard = hard_ids is not None
    n = 64 if hard else 128
    columns = (['unique_id', 'sample_idx', 'completion_text', 'answer_matches',
                'completion_num_tokens', 'model_id', 'run_id'] if hard else
               ['query_id', 'rollout_id', 'answer_canonical', 'correct', 'ell_tokens'])
    file = pq.ParquetFile(path)
    require(file.metadata.num_rows == n * (6511 if hard else 500), 'slot count')
    for batch in file.iter_batches(batch_size=n * 16, columns=columns, use_threads=False):
        require(len(batch) % n == 0, 'incomplete block')
        for i in range(0, len(batch), n):
            uid = batch.column(0)[i].as_py()
            if hard and uid not in hard_ids:
                continue
            block = batch.slice(i, n).to_pydict()
            ids, slots, texts, grades, costs = (block[k] for k in columns[:5])
            require(ids == [uid] * n and slots == list(range(n)), f'ordering {uid}')
            require(all(type(v) is bool for v in grades), f'grade type {uid}')
            require(all(type(v) is int and 0 < v <= (3000 if hard else 2048) for v in costs),
                    f'completion length {uid}')
            if hard:
                require(block['model_id'] == ['Qwen/Qwen2.5-Math-1.5B'] * n and
                        block['run_id'] == [0] * n, 'unexpected generator')
                keys = [math_key(v) for v in texts]
            else:
                keys = [v if v and v.strip() and v != '<none>' else None for v in texts]
            # Unique IDs depend only on strings, never on grades, costs or future samples.
            codes = {}
            labels = [-1 if k is None else codes.setdefault(k, len(codes)) for k in keys]
            yield str(uid), labels, grades, costs


def pack(out, name, records, hard_ids=None):
    ids, groups, grades, tokens = zip(*records)
    if hard_ids is None:
        require(ids == tuple(map(str, range(500))), 'PRICE order')
    else:
        require(set(ids) == hard_ids and len(ids) == len(hard_ids), 'MATH ID integrity')
    group = np.asarray(groups, dtype=np.int16)
    raw = np.asarray(grades, dtype=bool)
    mask = group >= 0
    arrays = dict(ids=np.asarray(ids), group=group, grade=raw & mask,
                  tokens=np.asarray(tokens, dtype=np.int32))
    # Diagnostics only. A group with mixed grades retains its original per-slot labels.
    mixed = Counter()
    for g, y in zip(group, raw):
        clashes = set(g[y]) & set(g[~y]) - {-1}
        mixed[len(clashes)] += 1
    dest = out / f'{name}.npz'
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / dest.name
        np.savez_compressed(path, **arrays)
        path.replace(dest)
    return dict(shape=list(group.shape), sha256=digest(dest),
                missing_slots=int((~mask).sum()),
                conflicts=sum(k * v for k, v in mixed.items()),
                questions_with_conflicts=len(ids) - mixed[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, help='Read-only input cache, optional')
    p.add_argument('--out', type=Path, default=DEFAULT)
    p.add_argument('--offline', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = {k: get(k, args.cache, args.out, args.offline) for k in FILES}
    paths = {k: x[0] for k, x in source.items()}
    hard, dropped = split(paths)
    stats = {}
    for name in ['qwen', 'llama', 'hard']:
        ids = hard if name == 'hard' else None
        stats[name] = pack(args.out, name, panels(paths[name], ids), ids)
        print(name, stats[name], flush=True)
    meta = dict(files={k: x[1] for k, x in source.items()}, panels=stats,
                models=dict(qwen='Qwen/Qwen2.5-1.5B-Instruct',
                            llama='unsloth/Llama-3.2-3B-Instruct',
                            hard='Qwen/Qwen2.5-Math-1.5B'),
                price='Both generators share MATH500 IDs. Literal canonical strings. '
                      'Missing, blank and <none> abstain. Cost is ell_tokens.',
                hard='MATH test levels 4 and 5, excluding MATH500 and repeated stems '
                     'after NFKC, casefolding and whitespace removal. Protect train first. '
                     'Last complete box. Cost is completion_num_tokens.',
                excluded_duplicates=dropped,
                grade='Original slot grade with abstentions assigned False. No adjudication.',
                independence='PRICE shard seeds only. Hard seeds missing. '
                             'No claim of verified independent draws.')
    (args.out / 'provenance.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
