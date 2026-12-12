"""Fetch public vote-count files for the added-ballot study, with pinned hashes."""
import argparse
import hashlib
from pathlib import Path

import requests

from flip_audit import ROOT, ALPHA_URL, ALPHA_HASH
from flip_release import AD_URL, AD_HASH


def fetch(data, filename, url, digest):
    path=data/filename
    if path.exists():
        value=path.read_bytes()
    else:
        response=requests.get(url,timeout=90)
        response.raise_for_status()
        value=response.content
    if hashlib.sha256(value).hexdigest()!=digest:
        raise ValueError(f'Incorrect hash for {filename}')
    if not path.exists():
        with path.open('xb') as f:
            f.write(value)
    print(filename,digest)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data')
    data=ap.parse_args().data
    data.mkdir(parents=True,exist_ok=True)
    fetch(data,'chaosNLI_alphanli.jsonl',ALPHA_URL,ALPHA_HASH)
    fetch(data,'adparaphrase_v2_pt.csv',AD_URL,AD_HASH)
