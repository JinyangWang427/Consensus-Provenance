"""Show the prespecified transfer tests and a simpler control, including failures."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def draw(root):
    read = lambda k:json.loads((root/(k+'.json')).read_text())
    cells=read('mt')['cells']
    s=read('screen')['sources']
    z=read('zero_frontier')['sources']
    m=read('screen_control')['sources']
    ink,grey,blue,green,rust='#17344d','#52687b','#4868aa','#007769','#b45309'
    fig,(a,b)=plt.subplots(1,2,figsize=(12.7,5.9),gridspec_kw={'width_ratios':[1.14,1]})
    fig.subplots_adjust(left=.133,bottom=.293,top=.758,right=.957,wspace=.35)
    def setup(ax,title,marks):
        ax.set_title(title,loc='left',fontsize=13,pad=48,weight='bold',color=ink)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,labelsize=9.5,colors=grey)
        ax.grid(axis='x',color='#dce4eb',lw=.7)
        ax.set_axisbelow(True)
        h=[Line2D([],[],ls='none',color=c,marker=t,label=label,markersize=7) for t,c,label in marks]
        ax.legend(handles=h,ncols=len(h),loc='lower left',bbox_to_anchor=(-.04,1.035),
                  fontsize=9,handletextpad=.24,columnspacing=.92,labelcolor=ink,frameon=False)
    setup(a,'A   Savings at matched score error',[('o',green,'Combined'),('s',blue,'Audit only'),('^',rust,'Zero screen')])
    keys=['qwen','llama','hard','gsm','gsm_new','gsm_new@64','gsm_new@96']
    for i,k in enumerate(keys):
        v=s[k]['methods']['combined']['corrected']
        p=100-v['cost_pct']
        q=100-m[k]['audit_only']['matched']['calibration']['cost_pct']
        u=z[k]['matched']['mixture_saving_pct']
        a.plot([min(p,q,u),max(p,q,u)],[i,i],color='#c1cdd5',lw=1.6)
        for x,color,mark in [(p,green,'o'),(q,blue,'s'),(u,rust,'^')]:
            a.scatter(x,i,c=color,marker=mark,s=38,zorder=2)
        a.text(p+1.2,i,f'{p:.1f}%',color=green,size=9,va='center')
    a.set(ylim=(6.55,-.55),xlim=(10,62),xticks=range(10,61,10))
    a.set_yticks(range(7),['MATH · Qwen','MATH · Llama','Hard MATH','GSM · 726','GSM · 483','483 · slots 65–96','483 · slots 97–128'])
    setup(b,'B   Transfer to OLMo 3 7B',[('o',green,'Combined'),('^',rust,'Zero screen at 16')])
    b.axvspan(25,60,ymin=.07/2.57,ymax=.57/2.57,color='#e1f4ed',zorder=-2)
    b.axvline(25,color=grey,ls='--',lw=.9)
    b.axhline(.5,color=grey,ls='--',lw=.9)
    for name,c,t in [('zeros',rust,'^'),('combined',green,'o')]:
        points=[v['methods'][name]['corrected'] for v in cells.values()]
        b.scatter([100-v['cost_pct'] for v in points],[v['rmse_pp'] for v in points],
                  c=c,marker=t,s=38,edgecolors='white',linewidths=.45,alpha=.83)
    b.set(xlim=(0,60),ylim=(-.07,2.5),xticks=range(0,61,10))
    b.set_ylabel('Score RMSE (percentage points)',fontsize=10,color=ink,labelpad=7)
    for ax in (a,b):
        ax.set_xlabel('Completion tokens saved (%)',color=ink,fontsize=10,labelpad=8)
    fig.text(.025,.146,'A   Controls choose settings on full panels. The last two rows are new draws from the same archive on the same 483 questions.',color=grey,size=9)
    fig.text(.025,.096,'B   Each marker represents one of 42 task, prompt and checkpoint combinations. The shaded region contains 14 combined and 19 zero-screen results.',color=grey,size=9)
    fig.text(.025,.046,'All scores target fixed panels of 32 responses under uniform random orders. Cost excludes grading and serving overhead. GSM text is re-tokenized.',color=grey,size=9)
    fig.savefig(root/'grade_screen.pdf',metadata={'CreationDate':None,'Creator':'Matplotlib'})
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    draw(p.parse_args().results)
