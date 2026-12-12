"""Convert the final two GSM8K-Platinum shards with the original adapter.

Run after python3 -B maj/gsm_data.py. Requires tokenizers==0.22.2. Use
--offline for a cache-only rebuild. Reads the first split's ID column to
check for prompt overlap. The data source, generator, slot indices, parser
and tokenizer are unchanged. The test contains additional questions from
the same release. Independence of sampling streams is unverified.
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
    from . import gsm_data as g
else:
    import gsm_data as g


SHARDS = (
    (451160635, '5f0ccc86c0a772222eb6a587cbfd9cd37c6ea09fde5e387ac4b519ea8520fe72'),
    (450581513, '2826b8843e3b3ce6f3565729daf076165369f59241c4cd3aedc546ac5a28f21a'),
)
OLD_IDS = '5475523f285d1ce2b3f552e760ad9c008ef4a495da3a7b231a862bd63a88a4e6'


def id_digest(ids):
    return sha256('\n'.join(sorted(ids)).encode()).hexdigest()


def references(raw):
    """Check the collective prompt/reference inventory against the original dataset.

    The independent fingerprint uses the official file below and the same ID
    function. Official integer references are int(answer.split("####")[-1]
    .replace(",", "").strip()). No response text or outcome is inspected.
    """
    fingerprint = 'd38dd7f070efc4c5c2f887428cd355ad516198b2aecfafeb1d4db2d1bdcf9fe9'
    pairs = []
    for i in range(5):
        path = raw / f'test-{i:05}-of-00005.parquet'
        rows = pq.read_table(path, columns=['prompt', 'ground_truth'], use_threads=False)
        for r in rows.to_pylist():
            key = sha256(g.normalized(r['prompt']).encode()).hexdigest()
            pairs.append(f"{key} {r['ground_truth']}")
    g.require(len(pairs) == 1209 and id_digest(pairs) == fingerprint, 'official label inventory')
    return dict(question_and_reference_sha256=fingerprint,
                url='https://huggingface.co/datasets/madrylab/gsm8k-platinum/resolve/'
                    'e762492455a1cf7967de89f05b6bef72fc713b66/main/test-00000-of-00001.parquet',
                sha256='0c466762794c61ef364b7f72c3cb7e8bf9e5d8feca2c62e1bfce81eae7c7a1ea')


def previous(out):
    old = out / 'gsm.npz'
    meta = json.loads((out / 'gsm-provenance.json').read_text())
    g.require(g.digest(old) == meta['sha256'], 'earlier panel digest')
    with np.load(old, allow_pickle=False) as data:
        ids = data['ids'].tolist()
    g.require(len(ids) == len(set(ids)) == 726 and id_digest(ids) == OLD_IDS, 'earlier ID inventory')
    g.require(meta['width'] == g.WIDTH == 64 and meta['model'] == g.MODEL, 'earlier settings')
    g.require(meta['tokenizers_version'] == g.tokenizers.__version__, 'tokenizer version changed')
    return set(ids), meta


def prepare(out, offline):
    old_ids, old = previous(out)
    raw = out / 'raw' / 'gsm'
    tok, details = g.fetch(raw / 'tokenizer.json',
                           f'https://huggingface.co/{g.MODEL}/resolve/{g.TOKENIZER_REV}/tokenizer.json',
                           *g.TOKENIZER, offline)
    g.require(old['files']['tokenizer.json'] == details, 'tokenizer changed')
    files = {'tokenizer.json': details}
    paths = []
    for i, (size, expected) in enumerate(SHARDS, 3):
        name = f'test-{i:05}-of-00005.parquet'
        url = f'https://huggingface.co/datasets/{g.REPO}/resolve/{g.REV}/data/{name}'
        path, files[name] = g.fetch(raw / name, url, size, expected, offline)
        paths.append(path)
    official = references(raw)
    g.check_parser()
    encoder = g.tokenizers.Tokenizer.from_file(str(tok))
    encoder.no_padding()
    encoder.no_truncation()
    arrays, stats = g.convert(encoder, paths)
    ids = arrays['ids'].tolist()
    g.require(stats['rows_in_shard'] == [242, 241], 'incomplete tail shards')
    g.require(len(set(ids)) == len(ids), 'duplicate normalized prompt within tail')
    g.require(old_ids.isdisjoint(ids), 'prompt overlap between first and final shards')
    dest = out / 'gsm_new.npz'
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp) / dest.name
        np.savez_compressed(tmp, **arrays)
        tmp.replace(dest)
    shared = {k: old[k] for k in ('model', 'tokenizers_version', 'sampling', 'diagnostic',
                                  'grade', 'cost')}
    info = dict(files=files, official=official, sha256=g.digest(dest), **shared, **stats,
                selection='Final two shards by filename, first 64 of 1024 completions in '
                          'source order. Preserve every row. Compare normalized prompt IDs '
                          'with the first three shards before accepting the panel.',
                earlier_sha256=old['sha256'], earlier_ids_sha256=OLD_IDS,
                ids_sha256=id_digest(ids), earlier_normalized_prompt_overlap=0)
    (out / 'gsm_new-provenance.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=g.DEFAULT)
    p.add_argument('--offline', action='store_true')
    args = p.parse_args()
    os.environ.setdefault('RAYON_NUM_THREADS', '3')
    prepare(args.out, args.offline)
