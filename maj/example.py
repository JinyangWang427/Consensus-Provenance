"""One random-order evaluation with a finite-panel interval. Run as python -m maj.example."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from .mean_interval import observe, interval


def audit(streams):
    """Each callback returns the next (class, grade, fee) from its own uniform order."""
    scores,penalties=[],[]
    draws=cost=0
    audit_rng=np.random.default_rng(0)  # unused for assignment at audit rate zero
    for read in streams:
        x,p,n,t=observe(read,audit_rng)
        scores.append(x)
        penalties.append(p)
        draws+=n
        cost+=t
    return dict(questions=len(scores),score_pct=100*np.mean(scores),
                ci95_pct=[100*v for v in interval(scores,penalties)],
                draws=draws,completion_cost=cost)


def streams(rows,seed):
    order=np.random.default_rng(seed)
    for group,grade,tokens in rows:
        ix=iter(order.permutation(32))
        def read(group=group,grade=grade,tokens=tokens,ix=ix):
            j=next(ix)
            return int(group[j]),bool(grade[j]),int(tokens[j])
        yield read


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--pool',type=Path,default=Path('data/maj/qwen.npz'))
    parser.add_argument('--seed',type=int,default=20261)
    args=parser.parse_args()
    with np.load(args.pool,allow_pickle=False) as f:
        data=zip(f['group'],f['grade'],f['tokens'])
        print(audit(streams(data,args.seed)))
