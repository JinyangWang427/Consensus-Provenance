"""Draw two diagnostics that keep either risk or acquisition schedule fixed."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def make(root):
    read=lambda name:json.loads((root/(name+'.json')).read_text())
    base=read('transfer')['sources']
    strong=read('combined')['frontier']
    replay=read('stability')['variants']
    navy,muted,green,blue,red='#17344d','#52687b','#007769','#4868aa','#b45309'
    fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.55))
    fig.subplots_adjust(left=.142,right=.971,top=.766,bottom=.276,wspace=.52)
    def setup(ax,name,marks):
        ax.set_title(name,loc='left',fontsize=13,pad=47,weight='bold',color=navy)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,labelsize=9.5,colors=muted)
        ax.grid(axis='x',color='#dce4eb',lw=.7)
        ax.set_axisbelow(True)
        h=[Line2D([],[],ls='none',color=c,marker=m,label=label,markersize=7)
           for c,m,label in marks]
        ax.legend(handles=h,ncols=len(h),loc='lower left',bbox_to_anchor=(-.04,1.035),
                  fontsize=9,handletextpad=.22,columnspacing=1.02,labelcolor=navy,frameon=False)
    setup(a,'A   Cost at matched error',[(green,'o','Margin 3'),(blue,'s','Audit only'),(muted,'^','IPW')])
    keys=['qwen','llama','hard','gsm','gsm_new']
    for i,k in enumerate(keys):
        p=base[k]['veto3']
        x=p['cost_pct']
        y=strong[k]['at_veto3_all']['audit_only']['calibration']['cost_pct']
        z=base[k]['frontier']['at_veto3_all']['ipw']['calibration']['cost_pct']
        a.plot([x,z],[i,i],lw=2,color='#bbccd4')
        for v,c,m in ((x,green,'o'),(y,blue,'s'),(z,muted,'^')):
            a.scatter(v,i,marker=m,color=c,s=40,zorder=3)
        a.text(x-.85,i,f'{x:.1f}',color=green,ha='right',va='center',size=9)
        a.text(z+.85,i,f'{z:.1f}',color=muted,ha='left',va='center',size=9)
    a.set(xlim=(48,94),ylim=(4.55,-.55),xticks=[50,60,70,80,90])
    a.set_yticks(range(5),['MATH · Qwen','MATH · Llama','Hard MATH','GSM · calibration','GSM · held out'])
    setup(b,'B   Error at identical sampling cost',[(green,'o','Pooled'),(blue,'s','Audit only'),(red,'x','Uncorrected')])
    for i,k in enumerate(('original','second','strict','second_strict')):
        item=replay[k]
        x,y,z=[item[t]['rmse_pp'] for t in ('pooled','audit_only','audited_naive')]
        b.plot([x,y],[i,i],lw=2,color='#bbccd4')
        for v,c,m,off in ((x,green,'o',0),(y,blue,'s',0),(z,red,'x',.18)):
            b.scatter(v,i+off,marker=m,color=c,s=45,zorder=3)
        b.text(x-.006,i,f'{x:.3f}',color=green,ha='right',va='center',size=9)
        b.text(y+.006,i,f'{y:.3f}',color=blue,ha='left',va='center',size=9)
    b.set(xlim=(.11,.45),ylim=(3.55,-.5),xticks=[.15,.2,.25,.3,.35,.4])
    b.set_yticks(range(4),['Slots 1–32','Slots 33–64','1–32, strict','33–64, strict'])
    for ax,s in ((a,'Completion tokens (% of full evaluation)'),(b,'Score RMSE (percentage points)')):
        ax.set_xlabel(s,fontsize=10.5,color=navy,labelpad=10)
    fig.text(.03,.135,'A   Each row targets the conditional RMSE achieved by the deterministic rule. Both comparators choose mixtures in hindsight.',color=muted,size=9)
    fig.text(.03,.084,'B   Same 483 held-out GSM questions, using the independent control’s frozen schedule. Strict scoring ignores unmarked final answers.',color=muted,size=9)
    fig.text(.03,.033,'All errors condition on logged vote pools. GSM costs use re-encoded text. Neither panel measures elapsed time or model accuracy gains.',color=muted,size=9)
    fig.savefig(root/'cost_error.pdf',metadata={'CreationDate':None,'Creator':'Matplotlib'})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    make(parser.parse_args().results)
