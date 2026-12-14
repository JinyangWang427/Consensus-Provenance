"""Pin public inputs and re-encode DeepScaleR completions. CPU only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import data


def settings(deep=False):
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=data.DEFAULT)
    p.add_argument('--cache', type=Path)
    p.add_argument('--offline', action='store_true')
    args = p.parse_args()
    args.root = args.data / 'novel_archive'
    stem = 'novel_archive_deep' if deep else 'novel_archive'
    args.sources = Path(__file__).with_name(stem + '_sources.json')
    args.protocol = Path(__file__).with_name(stem + '_protocol.md')
    args.result = Path(__file__).resolve().parents[1] / 'results/maj' / (stem + '.json')
    args.lengths = args.root / 'lengths.npy'
    return args


def fetch(args):
    assert __debug__, 'Run without -O'
    info = json.loads(args.sources.read_text())
    for name, entry in info.get('upstream', {}).items():
        data.fetch(args.root / name, *entry, args.offline)

    def download(key):
        url = f"https://huggingface.co/datasets/{info['dataset']}/resolve/{info['revision']}/{key}"
        return data.fetch(args.root / key, url, *info['files'][key], args.offline)[0]

    with ThreadPoolExecutor(max_workers=6) as workers:
        return list(workers.map(download, sorted(info['files'])))


def prepare(args, paths):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.root / 'tokenizer.json'))
    lengths = []
    for src in paths:
        for batch in pq.ParquetFile(src).iter_batches(batch_size=32, columns=['completions']):
            rows = batch.column(0).to_pylist()
            assert all(len(row) == 32 for row in rows)
            items = tokenizer.encode_batch_fast([x for row in rows for x in row], add_special_tokens=False)
            lengths.extend(len(x) for x in items)
            if len(lengths) % 32768 < 1024:
                print(len(lengths), flush=True)
    matrix = np.array(lengths, dtype=np.int32).reshape(-1, 32)
    assert matrix.shape == (10000, 32)
    np.save(args.lengths, matrix)
    print(data.digest(args.lengths))


if __name__ == '__main__':
    options = settings(deep=True)
    prepare(options, fetch(options))
