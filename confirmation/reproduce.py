"""Recompute the report on CPU from public pinned data and bundled model scores.

From the unpacked archive, run `python confirmation/reproduce.py --out rerun`.
Use `--data-dir` to reuse prior downloads (coval.jsonl, infinity.parquet,
and helpsteer.jsonl.gz). The data require about 55 MB of disk space.
Tested with Python 3.12, numpy 1.26.4, scipy 1.11.3, pyarrow 24.0.0,
and requests. Separate inference scripts also require torch and transformers.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from infinity import SHA256 as INF_HASH, URL as INF_URL
from panel_checks import BASE as HS_BASE, FILES as HS_FILES
from panel_size import COVAL_SHA

COVAL_URL = ('https://huggingface.co/datasets/openai/coval/resolve/'
             'eec757bc2949be0be096283dba32e0f3330cecef/comparisons.jsonl')


def fetch(path, url, expected):
    if path.exists():
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected contents of {path}')
        return path
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            with requests.get(url, stream=True, timeout=(20, 130)) as response:
                response.raise_for_status()
                digest = hashlib.sha256()
                for block in response.iter_content(1 << 20):
                    f.write(block)
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f'Unexpected download from {url}')
            f.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out == HERE:
        parser.error('Choose a separate directory for regenerated results')
    out.mkdir(parents=True, exist_ok=True)
    data = args.data_dir or out/'public-inputs'
    data.mkdir(parents=True, exist_ok=True)
    cv = fetch(data/'coval.jsonl', COVAL_URL, COVAL_SHA)
    inf = fetch(data/'infinity.parquet', INF_URL, INF_HASH)
    hs_name, hs_hash = HS_FILES['preference']
    hs = fetch(data/'helpsteer.jsonl.gz', HS_BASE+'/'+hs_name, hs_hash)
    common = ['--coval', cv, '--infinity', inf]
    frozen = [HERE/(source+'-'+model+'.jsonl.gz')
              for source in ('alpaca','multipref','helpsteer') for model in ('7B','sky')]
    commands = [('decision.py', frozen, 'model_gate_results.json'),
                ('panel_size.py', common, 'panel_size_results.json'),
                ('majority_control.py', common, 'majority_control_results.json'),
                ('blind_audit.py', ['--helpsteer', hs, '--infinity', inf], 'blind_audit_results.json'),
                ('continuous_control.py', [*common,'--scores',HERE], 'continuous_results.json')]
    for kind in ['7B','sky']:
        commands.append(('disclosure.py', [*common,'--scores',HERE,'--model',kind], 'disclosure-'+kind+'.json'))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    subprocess.run([sys.executable, HERE/'verify_panel_math.py'], check=True, env=env)
    for script, options, filename in commands:
        subprocess.run([sys.executable, HERE/script, *options, '--output', out/filename], check=True, env=env)
        if json.loads((out/filename).read_text()) != json.loads((HERE/filename).read_text()):
            print(f'{filename}: differs from included reference; check platform precision and dependencies.', flush=True)
        else:
            print(f'{filename}: matches included reference.', flush=True)
