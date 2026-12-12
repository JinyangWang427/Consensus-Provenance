"""Independent consistency checks for added-ballot results and live queries."""
import argparse
from fractions import Fraction
from math import isclose
from pathlib import Path

import numpy as np
from flip_audit import read, ROOT, close
from theory.flip_certificate import deploy, policies, PRECISION

FILES=('audit','controls','release','certified_release','budget_extension','design',
       'batches','batches_design','batches_54','batches_55','batches_release','batches_54_release',
       'curve_design','certificate','curve','minimax','shift')


def compare(x,y,path):
    if type(x) is dict:
        assert x.keys()==y.keys(),path
        for k in x:
            compare(x[k],y[k],path+'/'+k)
    elif type(x) is list:
        assert len(x)==len(y),path
        for k,(a,b) in enumerate(zip(x,y)):
            compare(a,b,path+'/'+str(k))
    elif type(x) is float:
        if not isclose(x,y,rel_tol=1.e-7,abs_tol=1.e-10):
            raise ValueError((path,x,y))
    elif x!=y:
        raise ValueError((path,x,y))


def live_check(priors):
    rng=np.random.default_rng(1541)
    for key,b,kind in [('fixed65',65,'fixed'),('adaptive54',54,'follow'),
                       ('adaptive58',58,'follow'),('single78',78,'single')]:
        lookup={(a,d,f):Fraction(x,3*PRECISION) for a,d,f,_,x in policies(b,kind,priors[key])}
        for i in range(100):
            tape=rng.integers(2,size=(b,2))
            if i<4:
                tape[:]=[i//2,i%2]
            actions=[]
            def first():
                n=len(actions)
                y,z=tape[n].tolist()
                actions.append([y])
                def second():
                    assert len(actions[n])==1
                    actions[n].append(z)
                    return z
                return y,second
            pred=deploy(b,priors[key],first,kind)
            assert sum(map(len,actions))==b
            if kind=='fixed':
                assert list(map(len,actions))==[2]*32+[1]
            if kind=='single':
                assert all(len(a)==1 for a in actions)
            if kind=='follow':
                assert all(len(a)==2-a[0] for a in actions[:-1])
            state=(sum(max(a) for a in actions),actions.count([0,0]),actions.count([0]))
            assert lookup[state]==pred
    try:
        deploy(1,priors['fixed65'],None,kind='unrecognized')
    except ValueError:
        return
    raise ValueError('Policy error was not detected')


def verify(r):
    priors={**r['design']['priors'],**r['curve_design']['priors']}
    live_check(priors)
    b=r['certificate']['bounds']
    for tag in ('adaptive53','fixed64','single77'):
        assert Fraction(b[tag]['lower'])>Fraction(1,1600)
    for tag in ('adaptive54','fixed65','single78'):
        assert Fraction(b[tag]['upper'])<=Fraction(1,1600)
    for row in r['curve']['tolerances']:
        loss=Fraction(str(row['tolerance_pp']))**2/10000
        for method in ('adaptive','fixed'):
            lo=Fraction(row[method+'_lower_mse_at_rejected_budget'])
            hi=Fraction(row[method+'_upper_mse_at_feasible_budget'])
            assert hi<=loss<lo
    for key,ctrl in r['controls']['cohorts'].items():
        point=r['audit']['cohorts'][key]
        close(ctrl['c2'],point['flip'])
        for amt in r['audit']['budgets']:
            close(ctrl['methods']['direct']['rmse_pp'][str(amt)],
                  100*point['budget'][str(amt)]['paired']['rmse'])
    assert len(r['audit']['cohorts'])==18
    for key,cohort in r['shift']['cohorts'].items():
        close(cohort['flip'],r['audit']['cohorts'][key]['flip'])
        close(cohort['defect'],r['audit']['cohorts'][key]['local_defect'])
    ext=r['budget_extension']
    assert set(ext['cohorts'])==set(r['certified_release']['cohorts'])==set(r['release']['cohorts'])
    passes=0
    for key,row in ext['cohorts'].items():
        assert row['items']==r['release']['cohorts'][key]['items']
        assert row['draws_used']==10000 and row['insufficient_close']==0
        assert row['min_close']>=78
        for m,votes in [('adaptive58',58),('fixed65',65),('EM5',0),('constant',0)]:
            s=row['scores'][m]
            close(s['total_cost'],row['items']*5+votes)
            close(s['extra_cost'],votes)
        a=row['adaptive58_minus']['fixed65']
        close(a['rmse_diff_pp'],row['scores']['adaptive58']['rmse_pp']-row['scores']['fixed65']['rmse_pp'])
        close(a['simultaneous_upper_pp'],a['rmse_diff_pp']+ext['bonferroni_z']*a['paired_mcse_pp'])
        passes+=int(a['simultaneous_upper_pp']<0)
        close(row['total_saving_percent'],700/(5*row['items']+65))
    assert passes==ext['groups_with_lower_error']
    for budget,tag in [(54,'batches_54_release'),(58,'batches_release')]:
        batch=r[tag]
        assert batch['budget']==budget and batch['seed_per_group']==ext['seed_per_group']
        assert set(batch['cohorts'])==set(ext['cohorts'])
        for key,original in ext['cohorts'].items():
            new=batch['cohorts'][key]
            for name in ('constant','EM5','iid_uniform','adaptive58','fixed65'):
                compare(original['scores'][name],new['scores'][name],key+'/'+name)
            ours=new['scores']['two_rounds']
            assert ours['extra_cost']==budget and new['draws_used']==10000
            close(ours['total_cost'],5*new['items']+budget)
            for name in ('adaptive58','fixed65'):
                test=new['two_rounds_minus'][name]
                close(test['rmse_diff_pp'],ours['rmse_pp']-original['scores'][name]['rmse_pp'])
                close(test['simultaneous_upper_pp'],test['rmse_diff_pp']+batch['bonferroni_z']*test['paired_mcse_pp'])
    for amt in (54,55,58):
        cert=r['batches'][str(amt)]
        assert Fraction(cert['upper_mse'])<=Fraction(1,1600)
        assert cert['opening']+cert['second']==amt
    print('Checked 400 deployment tapes, all risk thresholds, paired controls, '
          '18 reference laws, 4 release groups and actual vote accounting.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path)
    args=parser.parse_args()
    ref={k:read(ROOT/'results'/('flip_'+k+'.json')) for k in FILES}
    verify(ref)
    if args.replay:
        for name,x in ref.items():
            compare(x,read(args.replay/('flip_'+name+'.json')),name)
        print('All regenerated metrics agree with the archived results.')
