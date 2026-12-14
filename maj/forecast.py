"""Extrapolate from the pilot. Does not access held-out answers."""
import json
from . import fresh_qa as qa, price_transfer as pt, data
import numpy as np

TASKS=('nq','squad')
N=1500
MODELS=('','_smol')
PLAN=qa.g.ROOT/'maj/followup_protocol.md'
OUT=qa.OUT/'forecast.json'

def arrays(rows):
    c,y,t,e=np.array([a for _,a in rows]).transpose(2,0,1)
    return np.where(e==1,c,-1),(e==1)&(y==1),t

def predictions():
    forecast=dict(plan=data.digest(PLAN),n=N,models={})
    for suffix in MODELS:
        p=qa.OUT/('fresh_qa'+suffix+'_votes.json')
        obj=json.loads(p.read_text())
        cell=forecast['models'][obj['model']]=dict(votes_sha256=data.digest(p),tasks={})
        for task in TASKS:
            rows=obj['tasks'][task]
            d=pt.extract(*arrays(rows))
            c=cell['tasks'][task]={}
            for method in ('combined','veto4'):
                j=d.names.index(method)
                b=d.b[:,j]
                q=1-d.e[:,j]
                assert np.all((q>0)|(b==0))
                R=d.R[:,j].mean()
                C=np.divide(b*b,q,out=np.zeros_like(b),where=q>0).mean()
                P=(b.sum()**2-b@b)/(len(b)*(len(b)-1))
                tmp=c[method]=dict(R=R,C=C,P=P,mean_bias=b.mean(),predicted_adjusted_pp2=(R+C)*1e4/N)
                for name,pair in [('pairs',P),('plugin',b.mean()**2)]:
                    gain=((N-1)*pair-C)*1e4/N
                    tmp[name]=dict(gain_pp2=gain,adjust=bool(gain>0))
                print(obj['model'],task,method,*[round(tmp[k]['gain_pp2'],6) for k in ('pairs','plugin')])
    return forecast

if __name__=='__main__':
    f=predictions()
    if OUT.exists():
        qa.check(f,json.loads(OUT.read_text()))
    else:
        OUT.write_text(json.dumps(f,indent=2,allow_nan=False)+'\n')
