"""CPU-only reproducibility checks on a synthetic first batch with real tokenizer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import batch_live as live, batch_report as report
from .gpu_watch import write


def check():
    import torch
    tok,_,rev,_=live.setup()
    items=live.prompts()[:live.B]
    eos=[tok.eos_token_id]
    turns=[[dict(role='user',content=row['prompt']+
                  r' Give a brief solution and put the final number in \boxed{}.')] for _,row in items]
    prompts=[tok.apply_chat_template(x,add_generation_prompt=True,return_tensors='pt')[0] for x in turns]
    x=torch.nn.utils.rnn.pad_sequence(prompts,batch_first=True,padding_value=tok.pad_token_id,padding_side='left')
    metadata=dict(model=rev,device='synthetic',eos=eos,pad=tok.pad_token_id,params=live.PARAMS,
                  seed=live.SEED,batch=live.B,k=live.K)
    key=dict(**metadata,indices=[i for i,_ in items],draw_seed=live.SEED+100,
             input_digest=live.sha256(str(x.tolist()).encode()).hexdigest())
    rows=[]
    for j,(_,item) in enumerate(items):
        gold=item['ground_truth']
        for i in range(live.K):
            val=gold if j==0 or (j==3 and i%2) else gold+i+1
            text=r'\boxed{\$'+str(val)+'}'
            ids=tok.encode(text,add_special_tokens=False)+eos
            rows.append([1]*live.CAP if j==2 else ids)
    with TemporaryDirectory() as folder, patch.object(live,'N',live.B):
        path=Path(folder)
        first=path/'part-000.json'
        write(first,dict(key=key,seconds=1.,padded_steps=live.CAP,rows=rows))
        write(path/'pilot.json',dict(metadata=metadata,files={first.name:live.sha256(first.read_bytes()).hexdigest()}))
        result=report.report(path)
        assert result['sample_size']==4 and result['eos_missing']==32
        assert result['full_tokens']==sum(map(len,rows))
        assert result['full_padded_positions']==128*512
        assert result['corrected_currency']==96
        primary=result['parsers']['finished']
        assert primary['invalid']==32 and primary['full_pct']==50
        assert primary['example_order']['paths']['combined']['no_positive']==2
        first.write_text('{}')
        try:
            report.load_batches(path,json.loads((path/'pilot.json').read_text()),tok,rev,False)
        except AssertionError:
            pass
        else:
            raise AssertionError('changed file accepted')
    print('Synthetic generation log, independent prompt rebuild, token, padding, event and tampering checks passed.')


if __name__=='__main__':
    check()
