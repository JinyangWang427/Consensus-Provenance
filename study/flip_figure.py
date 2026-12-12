"""Two distinct quantities: guaranteed budgets and conditional replay errors."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT=Path(__file__).resolve().parents[1]
ink,gray,teal,blue,gold='#152b43','#607082','#00786d','#637db0','#aa520e'


def draw(results,dest):
    model=json.loads((results/'flip_curve.json').read_text())['tolerances']
    data=json.loads((results/'flip_batches_release.json').read_text())['cohorts']
    keys=['ChaosNLI/alpha','AdParaphrase/PT/complete','AdParaphrase/PT/complete/LLM-LLM',
          'AdParaphrase/PT/directional7']
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.35))
    fig.subplots_adjust(left=.087,right=.975,wspace=.49,top=.67,bottom=.24)
    fig.text(.035,.909,'How many 3–2 decisions would flip after two more votes?',
             size=18,weight='bold',color=ink)
    fig.text(.036,.842,'Audit budget excludes the original five votes. Error is RMSE in percentage points. Lower is better.',
             size=11,color=gray)
    for ax,title in zip([a,b],['A    Minimum added votes under exchangeability',
                               'B    Error on finite releases of archived votes']):
        ax.set_title(title,loc='left',fontsize=11.5,fontweight='bold',color=ink,pad=35)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=gray,length=0,labelsize=9,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dfe7eb',lw=.7)
    def legend(ax,marks):
        symbols=[Line2D([0],[0],ls='none',marker=marker,color=color,ms=7,label=label)
                 for label,marker,color in marks]
        ax.legend(handles=symbols,loc='lower left',bbox_to_anchor=(-.032,1.01),frameon=False,
                  ncols=len(marks),fontsize=9,handletextpad=.2,columnspacing=1.1,labelcolor=ink)
    legend(a,[('Adaptive','o',teal),('Fixed mix','s',blue)])
    legend(b,[('2 rounds, 58','o',teal),('Fixed 65','s',blue),('No extra votes','D',gold)])
    for i,row in enumerate(model):
        lo,hi=row['adaptive_minimum_inclusive']
        f=row['fixed_minimum']
        a.plot([hi,f],[i,i],color='#c2d0d9',lw=2,zorder=2)
        for x,align,off,color,marker,s in [(hi,'right',-2.8,teal,'o',str(lo) if lo==hi else f'{lo}–{hi}'),
                                            (f,'left',2.8,blue,'s',str(f))]:
            a.scatter(x,i+(.075 if marker=='s' else -.075) if f-hi<4 else i,color=color,marker=marker,s=32,zorder=3)
            a.text(x+off,i,s,va='center',ha=align,color=color,fontsize=9,weight='bold')
    a.set(xlim=(0,122),ylim=(4.45,-.45),xticks=np.arange(0,121,20))
    a.set_yticks(range(5),[f"{v['tolerance_pp']:g} pp" for v in model])
    a.set_xlabel('Hard cap on additional votes',color=ink,labelpad=9)
    for i,key in enumerate(keys):
        row=data[key]['scores']
        for name,offset,color,marker in [('two_rounds',-.13,teal,'o'),('fixed65',.13,blue,'s'),
                                         ('iid_uniform',0,gold,'D')]:
            x=row[name]['rmse_pp']
            b.scatter(x,i+offset,color=color,marker=marker,s=33,zorder=3)
            b.text(x+(.05 if name!='two_rounds' else -.05),i+offset,f'{x:.2f}',
                   ha='right' if name=='two_rounds' else 'left',va='center',size=8.8,color=color)
    b.set_yticks(range(4),['ChaosNLI α','Ad, 10 votes','Ad, LLM pairs','Ad, ≥7 decisive'])
    b.set(xlim=(0,3),ylim=(3.45,-.45),xticks=np.arange(0,3.01,.5))
    b.set_xlabel('Replay RMSE (pp)',color=ink,labelpad=9)
    fig.text(.035,.075,'A   Independent fresh records, margin information only. At 2 pp the adaptive minimum is bounded between 90 and 91.',size=9,color=gray)
    fig.text(.035,.027,'B   10,000 replays per group. The three ad groups overlap. The no-extra-vote estimate assumes conditionally iid votes.',size=9,color=gray)
    fig.savefig(dest,metadata={'CreationDate':None,'Creator':'Matplotlib'})
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'results/flip_tradeoff.pdf')
    args=p.parse_args()
    draw(args.results,args.out)
