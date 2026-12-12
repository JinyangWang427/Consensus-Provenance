"""Download the public, pinned 0.5B model without executing repository code."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.request import Request, urlopen

REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
BASE = f'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/{REVISION}/'
WEIGHT = 'model.safetensors'
DIGEST = 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
SIZE = 988097824


def fetch(name, left=0, right=None):
    for i in range(5):
        try:
            req = Request(BASE+name if right is None else BASE+name+f'?chunk={left}&trial={i}')
            if right is not None:
                req.add_header('Range',f'bytes={left}-{right}')
            with urlopen(req, timeout=60) as res:
                if right is not None and res.headers.get('Content-Range')!=f'bytes {left}-{right}/{SIZE}':
                    raise ValueError(f'Expected HTTP range, got {res.status}')
                b = res.read()
                if right is not None and len(b)!=right-left+1:
                    raise IOError('Incomplete range')
                return b
        except Exception:
            if i==4:
                raise
            time.sleep(2**i)


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    def config(name):
        (dest/name).write_bytes(fetch(name))
    def chunk(lo):
        hi=min(lo+2**25, SIZE)-1
        p=dest/(WEIGHT+f'.part{lo}')
        if not p.exists() or p.stat().st_size!=hi+1-lo:
            p.write_bytes(fetch(WEIGHT,lo,hi))
        return p
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(config, ['config.json','generation_config.json','merges.txt',
                               'tokenizer.json','tokenizer_config.json','vocab.json','LICENSE']))
        print('Tokenizer ready',flush=True)
        paths = list(pool.map(chunk,range(0,SIZE,2**25)))
    h=hashlib.sha256()
    with (dest/(WEIGHT+'.tmp')).open('wb') as f:
        for path in paths:
            data=path.read_bytes()
            f.write(data)
            h.update(data)
    if h.hexdigest()!=DIGEST:
        raise ValueError('Unexpected model hash')
    (dest/(WEIGHT+'.tmp')).replace(dest/WEIGHT)
    for path in paths:
        path.unlink()
    print(REVISION, DIGEST)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    main(parser.parse_args().dest)
