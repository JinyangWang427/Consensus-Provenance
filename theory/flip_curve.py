"""More tolerances for the added-vote minimax problem. Standard library only."""
import argparse
from fractions import Fraction
from math import sqrt
import json
from pathlib import Path
from flip_certificate import ROOT, adaptive_lower, fixed_lower, upper, require, verify_family

# Values at the boundary must be verified, no claim about the last open unit.
SCHEDULE = ((50,9,10,11,12),(40,16,17,20,21),(30,34,35,41,42),
            (25,53,54,64,65),(20,89,91,107,108))


def check(main,other):
    verify_family()
    P=json.loads(main.read_text())['priors']
    Q=json.loads(other.read_text())['priors']
    require(not set(P)&set(Q),'duplicate priors')
    P.update(Q)
    result=[]
    for tau,lo,hi,base_lo,base_hi in SCHEDULE:
        target=Fraction(tau,1000)**2
        adaptive_lb,_=adaptive_lower(lo,P['adaptive'+str(lo)])
        adaptive_ub=upper(hi,'follow',P['adaptive'+str(hi)])
        fixed_lb,_=fixed_lower(base_lo,P['fixed'+str(base_lo)])
        fixed_ub=upper(base_hi,'fixed',P['fixed'+str(base_hi)])
        require(adaptive_ub<=target<adaptive_lb,'adaptive threshold')
        require(fixed_ub<=target<fixed_lb,'fixed threshold')
        require(base_lo+1==base_hi and lo<hi<=base_hi,'bracket')
        row=dict(tolerance_pp=tau/10,adaptive_minimum_inclusive=[lo+1,hi],
                 fixed_minimum=base_hi,minimum_savings=1-hi/base_hi,
                 adaptive_lower_mse_at_rejected_budget=str(adaptive_lb),
                 adaptive_upper_mse_at_feasible_budget=str(adaptive_ub),
                 fixed_lower_mse_at_rejected_budget=str(fixed_lb),
                 fixed_upper_mse_at_feasible_budget=str(fixed_ub))
        result.append(row)
        print(tau/10, [lo+1,hi], base_hi, 'min. saving %.2f%%'%(100*(1-hi/base_hi)),flush=True)
    upper58=upper(58,'follow',P['adaptive58'])
    require(upper58<Fraction(1,1600),'budget 58')
    return dict(tolerances=result,adaptive58_upper_mse=str(upper58),
                adaptive58_upper_rmse_pp=100*sqrt(upper58),
                scope='Exploratory sensitivity, same observation model as flip_certificate. '
                      'No claim that individual finite releases meet any threshold.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--main',type=Path,default=ROOT/'results/flip_design.json')
    ap.add_argument('--other',type=Path,default=ROOT/'results/flip_curve_design.json')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    result=check(args.main,args.other)
    if args.out:
        args.out.write_text(json.dumps(result,indent=2)+'\n')
