"""Plot archived fixed-bill comparisons. No access to generated text."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'results/maj'
COLORS={'qwen':'#007D72','llama':'#B75418'}
LABELS={'qwen':'Qwen2.5 1.5B','llama':'Llama 3.2 3B'}


def draw(root=ROOT):
    read=lambda k:json.loads((root/f'{k}.json').read_text())
    front=read('price_frontier')
    batch=read('price_batch')
    fig,ax=plt.subplots(1,3,figsize=(12,4.45))
    fig.subplots_adjust(left=.065,right=.983,wspace=.35,bottom=.22,top=.72)
    ink='#16263b'
    fig.text(.018,.91,'Estimating the 32-vote score on PRICE',size=18,weight='bold',color=ink)
    fig.text(.018,.84,'6,000 shared MATH-train prompts    /    12 groups of 500    /    2 rollout blocks per model',
             color='#466079',size=10)
    for a in ax:
        a.spines[['top','right','left']].set_visible(False)
        a.spines['bottom'].set_color('#c3cdd6')
        a.tick_params(axis='both',labelsize=9,colors='#435367',length=0,pad=6)
        a.grid(axis='y',color='#e1e7ec',linewidth=.8)
        a.set_axisbelow(True)
    for a,title in zip(ax,['A    Identical stopping decisions','B    Matched RMSE limit','C    Within-prompt batches']):
        a.set_title(title,fontsize=11,color=ink,loc='left',weight='bold',pad=12)
    a,b,c=ax
    a.axhline(.5,ls='--',lw=1.2,color='#6e8194')
    for j,(name,color) in enumerate(COLORS.items()):
        cells=front['models'][name]['cells']
        offset=(j-.5)*.15
        for r in cells:
            a.plot([offset,1+offset],[r['uncorrected_rmse_pp'],r['combined']['rmse_pp']],
                   color=color,alpha=.34,lw=.9,marker='o',ms=3)
        gain=[r['combined']['saving_pct']-r['matched']['saving_pct'] for r in cells]
        b.scatter(np.arange(1,len(gain)+1),sorted(gain),s=15,color=color)
        values=batch['models'][name]['aggregated']
        for key,style in [('combined','-'),('asc90','--')]:
            c.plot(range(5),[values[str(k)]['methods'][key]['generated_saving_pct'] for k in batch['batches']],
                   ls=style,lw=1.8,ms=4,marker='o' if key=='combined' else None,color=color)
    a.set(xticks=[0,1],xticklabels=['Raw','Corrected'],xlim=(-.36,1.34))
    a.set_ylabel('Score RMSE (pp)',fontsize=9,color=ink)
    b.set(ylim=(0,11),xticks=[1,6,12,18,24])
    b.set_xlabel('Conditions sorted by gain',fontsize=9,color=ink)
    b.set_ylabel('Extra token savings (pp)',fontsize=9,color=ink)
    c.set(ylim=(-2,66),xticks=range(5),xticklabels=batch['batches'])
    c.set_xlabel('Responses per batch',fontsize=9,color=ink)
    c.set_ylabel('Generated tokens saved (%)',fontsize=9,color=ink)
    legend=[Line2D([0],[0],marker='o',ms=6,ls='',color=v,label=LABELS[k]) for k,v in COLORS.items()]
    legend += [Line2D([0],[0],ls=style,color='#465265',label=label)
               for style,label in [('-', 'Fixed combined rule (C)'),('--', 'ASC 0.90 (C)')]]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.002),ncol=4,frameon=False,fontsize=9)
    fig.savefig(root/'price_comparison.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    draw()
