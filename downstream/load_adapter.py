"""Load one saved adapter into the pinned Qwen model and check its held-out scores."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from all_layers import attach,params,pair_lp
from features import Adapter,backbone,read,sequences
from download import REVISION


def load(model_dir,checkpoint):
    tok,model=backbone(model_dir)
    record=json.loads(checkpoint.with_suffix('.json').read_text())
    if record['model_revision']!=REVISION:
        raise ValueError('Adapter does not have the expected base revision')
    values=load_file(str(checkpoint))
    if record['rank']==8:
        weights=params(attach(model))
        if weights.keys()!=values.keys():
            raise ValueError('Unexpected Q/V adapter keys')
        with torch.no_grad():
            for key,p in weights.items():
                p.copy_(values[key])
    elif record['rank']==16:
        adapter=Adapter(model).cuda()
        adapter.load_state_dict(values,strict=True)
        block=model.model.layers[-1]
        state={}
        def capture(module,inputs):
            state['x']=inputs[0]
        def apply_update(module,inputs,out):
            return adapter(state.pop('x'),out)
        block.mlp.down_proj.register_forward_pre_hook(capture)
        block.register_forward_hook(apply_update)
    else:
        raise ValueError('Unknown adapter')
    return tok,model.eval().requires_grad_(False)


@torch.no_grad()
def check(model_dir,checkpoint,data,report):
    tok,model=load(model_dir,checkpoint)
    import numpy as np
    rows=read(data/'test.jsonl')
    ids=[0,1,2,3]
    pairs,_=sequences(tok,rows[:len(ids)])
    scores=pair_lp(model,tok,pairs,ids)[0].cpu().numpy()
    with np.load(report,allow_pickle=False) as f:
        assert [rows[i]['item'] for i in ids]==f['items'][ids].tolist()
        expected=f[checkpoint.stem][ids]
    gap=np.abs(scores-expected)
    print(checkpoint.name,'comparisons',len(ids),'max answer logp gap',float(gap.max()))
    np.testing.assert_allclose(scores,expected,atol=.01,rtol=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('scores',type=Path)
    p.add_argument('--data',type=Path,default=Path('data/dpo'))
    p.add_argument('--model',type=Path,default=Path('data/dpo/model'))
    a=p.parse_args()
    check(a.model,a.checkpoint,a.data,a.scores)
