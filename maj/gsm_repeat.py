"""Rebuild a disjoint slot block on the same 1,209 GSM8K-Platinum prompts.

Run python3 -B maj/gsm_repeat.py after gsm_data.py and gsm_new.py. This is
an offline adapter. It reads only the pinned local cache and checks prompt
IDs against the earlier panels. All five raw shards are read in filename
order. Source positions 64 through 127 are zero-based. The generation
process and order may induce dependencies across blocks and questions.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq

if __package__:
    from . import gsm_data as g, gsm_new
else:
    import gsm_data as g
    import gsm_new


START, STOP = 64, 128


def inventory(out):
    previous = {}
    ids = []
    for name, n in [('gsm', 726), ('gsm_new', 483)]:
        meta = json.loads((out / f'{name}-provenance.json').read_text())
        source = out / f'{name}.npz'
        g.require(g.digest(source) == meta['sha256'], 'earlier archive checksum')
        g.require(meta['width'] == START and meta['rows'] == n, 'earlier shape')
        g.require(meta['tokenizers_version'] == g.tokenizers.__version__, 'tokenizer version')
        with np.load(source, allow_pickle=False) as earlier:
            g.require(earlier['ids'].shape == (n,), 'earlier IDs')
            ids.extend(earlier['ids'].tolist())
        previous[name] = meta
    g.require(len(set(ids)) == len(ids) == 1209, 'previous inventory')
    g.require(gsm_new.id_digest(ids[:726]) == gsm_new.OLD_IDS, 'first split IDs')
    g.require(gsm_new.id_digest(ids[726:]) == previous['gsm_new']['ids_sha256'], 'last split IDs')
    g.require(previous['gsm_new']['earlier_sha256'] == previous['gsm']['sha256'], 'split link')
    return ids, previous


def prepare(out):
    ids, previous = inventory(out)
    raw = out / 'raw' / 'gsm'
    tok, paths, files = g.inputs(out, offline=True)
    for i, (size, checksum) in enumerate(gsm_new.SHARDS, 3):
        name = f'test-{i:05}-of-00005.parquet'
        url = f'https://huggingface.co/datasets/{g.REPO}/resolve/{g.REV}/data/{name}'
        path, files[name] = g.fetch(raw / name, url, size, checksum, offline=True)
        paths.append(path)
    for meta in previous.values():
        g.require(all(files[k] == v for k, v in meta['files'].items()), 'raw file changed')
    encoder = g.tokenizers.Tokenizer.from_file(str(tok))
    encoder.no_padding()
    encoder.no_truncation()
    g.check_parser()
    shape = len(ids), STOP - START
    arrays = dict(ids=np.asarray(ids), group=np.empty(shape, np.int16),
                  grade=np.empty(shape, bool), tokens=np.empty(shape, np.int32),
                  explicit=np.empty(shape, bool))
    index = 0
    sizes = []
    for path in paths:
        before = index
        batches = pq.ParquetFile(path).iter_batches(
            batch_size=2, columns=['prompt', 'ground_truth', 'completions'], use_threads=False)
        for batch in batches:
            for i in range(len(batch)):
                prompt = batch.column(0)[i].as_py()
                uid = sha256(g.normalized(prompt).encode()).hexdigest()
                g.require(index < len(ids) and uid == ids[index], 'prompt order mismatch')
                gold = batch.column(1)[i].as_py()
                slots = batch.column(2)[i].values
                g.require(len(slots) == 1024 and type(gold) is int, 'source schema')
                texts = slots.slice(START, STOP - START).to_pylist()
                g.require(all(isinstance(t, str) for t in texts), 'missing response')
                # Apply gsm_data.convert conventions to a separate block. Equality
                # classes restart for each row and never depend on reference labels.
                values, channel = zip(*(g.parse(t) for t in texts))
                codes = {}
                arrays['group'][index] = [-1 if v is None else codes.setdefault(v, len(codes))
                                          for v in values]
                arrays['grade'][index] = [v is not None and v == gold for v in values]
                arrays['explicit'][index] = [c in ('box', 'marker') for c in channel]
                enc = encoder.encode_batch_fast(texts, add_special_tokens=False)
                arrays['tokens'][index] = [len(e.ids) for e in enc]
                index += 1
        sizes.append(index - before)
        print(path.name, sizes[-1], 'question panels', flush=True)
    g.require(index == len(ids) and sizes == [242, 242, 242, 242, 241], 'incomplete panel')
    dest = out / 'gsm_repeat.npz'
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp) / dest.name
        np.savez_compressed(tmp, **arrays)
        tmp.replace(dest)
    shared = {k: previous['gsm'][k] for k in ('model', 'tokenizers_version', 'sampling',
                                                'grade', 'cost')}
    meta = dict(files=files, **shared, rows=index, width=shape[1], rows_in_shard=sizes,
                sha256=g.digest(dest), official=previous['gsm_new']['official'],
                earlier={k: v['sha256'] for k, v in previous.items()},
                ids_in_order_sha256=sha256('\n'.join(ids).encode()).hexdigest(),
                unique_prompts=len(set(ids)), zero_based_start=START, exclusive_stop=STOP,
                selection='All five shards. Same normalized IDs in gsm then gsm_new order. '
                          'Disjoint source slots 64:128 from each row. No independence claim.')
    (out / 'gsm_repeat-provenance.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=g.DEFAULT)
    parser.add_argument('--offline', action='store_true', help='Always offline, included for CLI parity.')
    args = parser.parse_args()
    os.environ.setdefault('RAYON_NUM_THREADS', '3')
    prepare(args.out)
