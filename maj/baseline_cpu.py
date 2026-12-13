"""Generate two fresh, fully paid GSM panels on CPU to test the parser at two caps.

The model and prompts are shared with live_pilot. Batch sampling changes RNG
consumption, so the old accelerator outputs cannot be reconstructed this way.
Raw token IDs are kept under ignored data/. No speed comparison uses this run.
"""
import argparse
from pathlib import Path
from .gpu_watch import BASE,write
from .live_pilot import SEED,setup


def generate(out):
    import torch
    if out.exists():
        raise FileExistsError(out)
    tok,items,rev,cls=setup()
    model=cls.from_pretrained('data/dpo/model',local_files_only=True,dtype=torch.bfloat16,
                             attn_implementation='sdpa').eval()
    eos=model.generation_config.eos_token_id
    eos=eos if isinstance(eos,list) else [eos]
    results=dict(model_revision=rev,device='cpu',batch=32,torch=str(torch.__version__),
                 cap=512,eos=eos,questions=[])
    with torch.inference_mode():
        for i,item in enumerate(items):
            seed=SEED+i
            torch.manual_seed(seed)
            x=item['input'].repeat(32,1)
            ids=model.generate(x,attention_mask=torch.ones_like(x),
                    max_new_tokens=512,do_sample=True,temperature=.8,top_p=.95,top_k=0,
                    repetition_penalty=1.,pad_token_id=tok.pad_token_id,use_cache=True)
            slots=[]
            for row in ids[:,x.shape[1]:].tolist():
                end=next((j+1 for j,v in enumerate(row) if v in eos),len(row))
                slots.append(row[:end])
            results['questions'].append(dict(index=i,seed=seed,slots=slots))
            print('Generated question',i,'lengths',list(map(len,slots)),flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=BASE/'baseline_cpu.json')
    generate(p.parse_args().out)
