"""Regenerate the static HTML calculator's data without third-party packages."""
from pathlib import Path
import json
from statistics import fmean

root=Path(__file__).resolve().parents[1]
def read(key):
    return json.loads((root/'results/maj'/(key+'.json')).read_text())
def pool(banks):
    n={d['n'] for d in banks}
    assert len(n)==1
    return dict(R=fmean(d['mean_R'] for d in banks),C=fmean(d['mean_penalty'] for d in banks),
                P=fmean(d['pair'] for d in banks),N=n.pop())
def build():
    banks=[v for model in read('size_effect')['models'].values() for k,v in model.items() if k.endswith('_32')]
    lite=list(read('holdout_lite')['size_diagnostic'].values())
    assert len(banks)==4 and len(lite)==8
    return 'const moments = '+json.dumps(dict(price=pool(banks),lite=pool(lite)),indent=2)+';\n'
if __name__=='__main__':
    (root/'docs/moments.js').write_text(build())
