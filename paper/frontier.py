"""Coverage under the sharp uniform TV budget. No outcomes are used."""
import argparse
import json
import math
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from theory.forecast import for_budget,policy,radius

FILES = {"Wikimedia": "Wikimedia/all", "Reddit": "Reddit/official/validation"}


def summary(t, q):
    s=policy(t)
    return dict(t=t, policy=s, worst_tv=radius(s), coverage={k:float(np.dot(p,s)) for k,p in q.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--figure",type=Path,default=ROOT/"paper/figures/frontier.pdf")
    args=parser.parse_args()
    rows=json.loads((args.results/"full_panel.json").read_text())["cohorts"]
    q={k:rows[v]["histogram"] for k,v in FILES.items()}
    assert math.isclose(radius(policy(12)),3/512)
    assert radius((1,1,.4))>3/512
    budgets=[0,.001,.0025,.004,.005,3/512]
    ts=[for_budget(budget) for budget in budgets]
    info=dict(histograms=q, frontier=[summary(t,q) for t in ts],
              knee=summary(8,q), one_voter_rule_tv=radius((1,1,.4)))
    (args.results/"coverage_curve.json").write_text(json.dumps(info,indent=2)+"\n")
    vals=[summary(t,q) for t in np.linspace(0,12,241)]
    r=[100*v['worst_tv'] for v in vals]
    assert np.all(np.diff(r)>0)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(3.34,2.02),layout='constrained')
    ax.set(xlim=(-.01,.605),ylim=(55,103),yticks=[60,70,80,90,100],
           xlabel="Worst-case population TV (points)",ylabel="Coverage (%)")
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#e3e6ea',linewidth=.5)
    ax.axvline(100*radius(policy(8)),ls=':',color='#6e7580',lw=1)
    for k,color,style in [('Wikimedia','#006b63','-'),('Reddit','#9a4019','--')]:
        y=[v['coverage'][k]*100 for v in vals]
        ax.plot(r,y,color=color,ls=style,lw=1.65)
        ax.scatter([r[i] for i in (0,160,240)],[y[i] for i in (0,160,240)],s=12,color=color,zorder=3)
        ax.text(.027,y[0]+(7 if k=='Wikimedia' else -2),'Wikipedia' if k=='Wikimedia' else k,color=color,weight='bold')
    fig.savefig(args.figure,metadata={'CreationDate':None})
    plt.close(fig)

if __name__=='__main__':
    main()
