"""Post hoc comparisons giving grade access to every calibration scheme."""
import argparse
import json
from pathlib import Path
if __package__:
    from . import screen, mt
    from .evaluate import ROOT
else:
    import screen, mt
    from evaluate import ROOT


def main(data):
    result = {}
    for name,arrays in screen.collections(data):
        if '@' in name and 'gsm' not in name:
            continue
        rows = screen.evaluate(arrays)
        m = mt.menu(arrays,rows)
        result[name] = m
        print(name,[(key,round(100-a['calibration']['cost_pct'],3))
                    for key,a in m['audit_only'].items()],flush=True)
    return dict(scope='Exploratory. Active audit control has hindsight choice among '
                '14 actions, including exactly the same graded exits as the proposed method.',
                sources=result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/screen_control.json')
    args = p.parse_args()
    args.out.write_text(json.dumps(main(args.data),indent=2,allow_nan=False)+'\n')
