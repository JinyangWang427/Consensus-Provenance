"""Show a common subset contrast for two different quantities. Run from repo root."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(key):
    return json.loads(Path('results/dpo_'+key+'.json').read_text())


def outcome(obj):
    return obj['mean']['implicit']['contrasts']['symmetric_minus_random']['support']


def main():
    key='symmetric_minus_random'
    extra=read('extra')['by_split']
    rows=[read('training_labels')['actual_draws']['differences'][key],
          outcome(read('main')),outcome(read('deep')),outcome(extra['reddit_extra']),outcome(extra['cnn_dm'])]
    labels=['Training labels','Main · final MLP','Main · all Q/V','Other Reddit','News']
    values=np.array([[r['estimate'],*r['prompt_95']] for r in rows])*100
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.4,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(3.38,1.87))
    fig.subplots_adjust(left=.35,right=.88,bottom=.24,top=.94)
    ax.set_xlim(-3.2,4.2)
    ax.set_ylim(-.5,4.7)
    ys=[4.2,3,2,1,0]
    ax.axvline(0,c='#666e77',lw=.85)
    ax.axhline(3.6,c='#bbc4c9',lw=.5)
    for i,(y,(v,lo,hi)) in enumerate(zip(ys,values)):
        col='#086955' if i==0 else '#27487c'
        ax.plot([lo,hi],[y,y],lw=1.3,c=col,solid_capstyle='round')
        ax.plot(v,y,marker='D' if i==0 else 'o',color=col,ms=4.3,mec='white',mew=.45)
        ax.text(1.03,y,f'{v:+.2f}',ha='left',va='center',color=col,transform=ax.get_yaxis_transform())
    ax.set_yticks(ys,labels)
    ax.set_xticks([-3,-2,-1,0,1,2,3,4])
    ax.set_xlabel('40% rule minus random (points)',labelpad=4)
    ax.tick_params(length=0,pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis='x',color='#e6e9ed',lw=.5)
    ax.set_axisbelow(True)
    fig.savefig('paper/figures/dpo.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    main()
