"""Exercise the sealed allocation and scorer with generated fixtures held only in memory."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from analyze import analyze, first_assignment_sensitivity
from fieldwork import digest, dispatch_audit, locked_inputs, make_packets
from precision import release_forecast


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected data validation failure")


def check(admin, tasks):
    packets=make_packets(admin)
    owner={t:w for w,ids in packets.items() for t in ids}
    ids=set(tasks)
    assert set(owner)==ids and sum(map(len,packets.values()))==len(ids)==720
    exposure=defaultdict(Counter)
    dyads=[]
    rows=[]
    for item,r in admin.items():
        rank=digest("blind-population-v1"+item)
        pair=[digest("task-v1"+rank+str(k))[:22] for k in (0,1)]
        first,second=[tasks[t] for t in pair]
        assert first['prompt']==second['prompt']
        assert first['answer_A']==second['answer_B'] and first['answer_B']==second['answer_A']
        assert first['answer_A'].strip()!=first['answer_B'].strip()
        dyads.append(tuple(sorted(owner[t] for t in pair)))
        for layout,t in enumerate(pair):
            exposure[owner[t]][r['count'],layout]+=1
            rows.append({'task_id':t,'worker':'fixture-'+owner[t],'choice':r['assignments'][t]})
    assert len(set(dyads))==360 and all(a!=b for a,b in dyads)
    assert all(len(c)==6 and set(c.values())=={2} for c in exposure.values())
    roster=[{'packet':w,'worker':'fixture-'+w} for w in packets]
    def audit(rows,backfills=(),roster=roster):
        return dispatch_audit(admin,packets,roster,backfills,rows)
    first,_=audit(rows)
    report=analyze(admin,rows,draws=30)
    assert np.isclose(report['estimates']['agreement'],1)
    assert np.isclose(report['estimates']['published_winner_A_minus_B_support'],0)
    assert np.isclose(report['estimates']['designed_release_observed'],1)
    assert np.isclose(report['estimates']['designed_release_signed_error'],release_forecast(admin)['forecast']-1)
    lo,hi=first_assignment_sensitivity(admin,first)['gain_bounds']
    assert np.allclose([lo,hi],report['estimates']['Brier_gain_count_vs_constant'])
    rejected(lambda:audit(rows,roster=roster[:-1]))
    rejected(lambda:audit(rows+[rows[0]]))
    rejected(lambda:analyze(admin,rows[1:],draws=5))
    rejects=rows[0]; task=rejects['task_id']
    skipped=[{**rejects,'choice':'Skip'},*rows[1:]]
    replacement={**rejects,'worker':'fixture-reserve'}
    fix={'task_id':task,'worker':replacement['worker'],'prior_worker':rejects['worker'],'reason':'skip'}
    first,_=audit(skipped+[replacement],[fix])
    lo,hi=first_assignment_sensitivity(admin,first)['gain_bounds']
    assert hi>lo
    rejected(lambda:audit(skipped+[replacement]))
    rejected(lambda:audit(rows+[replacement],[fix]))
    rejected(lambda:audit(skipped+[replacement],[{**fix,'reason':'no_return'}]))
    first,_=audit(rows[1:]+[replacement],[{**fix,'reason':'no_return'}])
    assert first[task] is None
    opposite=rows[1]
    mirror_fix={'task_id':opposite['task_id'],'worker':replacement['worker'],
                'prior_worker':opposite['worker'],'reason':'no_return'}
    rejected(lambda:audit(rows[2:]+[replacement],[{**fix,'reason':'no_return'},mirror_fix]))
    assert np.isclose(analyze(admin,skipped+[replacement],draws=30)['estimates']['agreement'],1)
    # If every choice favors the displayed A, the published winner's position contrast is one.
    left=[{**r,'choice':'A'} for r in rows]
    result=analyze(admin,left,draws=30)['estimates']
    assert np.isclose(result['agreement'],.5)
    assert np.isclose(result['published_winner_A_minus_B_support'],1)
    assert np.isclose(result['designed_release_observed'],.5)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--admin',type=Path,required=True);p.add_argument('--tasks',type=Path,required=True)
    args=p.parse_args()
    check(*locked_inputs(args.admin,args.tasks))
    with TemporaryDirectory() as d:
        modified=Path(d)/'altered.json'
        modified.write_bytes(args.admin.read_bytes()+b'\n')
        rejected(lambda:locked_inputs(modified,args.tasks))
    print("60 slots, 360 distinct worker dyads, balanced layouts; allocation and scorer regression checks passed.")
