"""Fixed Qwen2.5-Instruct batches for independent reveal experiments."""
import argparse
from hashlib import sha256
import json
import random
import time

from . import gpu_watch as w
from .live_pilot import MODEL, SOURCE, setup

JOB = w.BASE/'batch'
SEED, N, B, K, CAP = 143278, 64, 4, 32, 512
PARAMS = dict(max_new_tokens=CAP, do_sample=True, temperature=.8, top_p=.95,
              top_k=0, repetition_penalty=1., use_cache=True)


def prompts():
    import pyarrow.parquet as pq
    rows = pq.ParquetFile(SOURCE).read(columns=['prompt','ground_truth']).to_pylist()
    assert len(rows) == 242
    ids = random.Random(SEED).sample(range(2,len(rows)),N)
    return [(i,rows[i]) for i in ids]


def trim(ids,eos,pad):
    end = next((j+1 for j,t in enumerate(ids) if t in eos),len(ids))
    if not (0 < end <= CAP) or any(v != pad for v in ids[end:]):
        raise ValueError('invalid generated sequence or padding')
    if ids[end-1] not in eos and end != CAP:
        raise ValueError('unfinished sequence below cap')
    return ids[:end]


def ready():
    if (not (JOB/'armed').exists() or (w.BASE/'STOP').exists() or
        (JOB/'pilot.json').exists() or not w.idle(w.sample())):
        raise SystemExit(75)


def generate(check=False,cpu=False):
    folder=w.BASE/'batch_cpu' if cpu else JOB
    device='cpu' if cpu else 'cuda:0'
    if cpu:
        folder.mkdir(parents=True,exist_ok=True)
    if not check and not cpu:
        ready()
    import torch,transformers
    tok,_,rev,loader = setup()
    tok.padding_side = 'left'
    selected = prompts()
    def batch(j):
        texts = [tok.apply_chat_template([{'role':'user','content':row['prompt']+
                  r' Give a brief solution and put the final number in \boxed{}.'}],
                  add_generation_prompt=True,tokenize=False) for _,row in selected[j:j+B]]
        packed = tok(texts,return_tensors='pt',padding=True,add_special_tokens=False)
        for s,mask,ids in zip(texts,packed.attention_mask,packed.input_ids,strict=True):
            assert ids[mask.bool()].tolist() == tok.encode(s,add_special_tokens=False)
        return packed
    if check:
        assert trim([1,2,3,3],[2],3)==[1,2] and trim([1]*CAP,[2],3)==[1]*CAP
        for j in range(0,N,B):
            assert batch(j).input_ids.size(0)==B
        print('Inputs, left padding, EOS and cap checks passed.')
        return
    if not cpu:
        ready()
    model = loader.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
                                   attn_implementation='sdpa').eval()
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos,list) else [eos]
    pad = tok.pad_token_id
    if not cpu:
        ready()
    model.to(device)
    sync=(lambda:None) if cpu else torch.cuda.synchronize
    info=dict(model=rev,torch=str(torch.__version__),transformers=transformers.__version__,
              device="cpu" if cpu else torch.cuda.get_device_name(0),eos=eos,pad=pad,params=PARAMS,
              seed=SEED,batch=B,k=K)
    files = {}
    with torch.inference_mode():
        for j in range(0,N,B):
            if (w.BASE/'STOP').exists() or (folder/'STOP').exists():
                return
            dest = folder/f'part-{j:03}.json'
            ids = [i for i,_ in selected[j:j+B]]
            inputs = batch(j).to(device)
            key = dict(**info,indices=ids,draw_seed=SEED+100+j,
                       input_digest=sha256(str(inputs.input_ids.tolist()).encode()).hexdigest())
            if dest.exists():
                record = json.loads(dest.read_text())
                if record['key'] != key:
                    raise ValueError('prior run differs')
            else:
                torch.manual_seed(key['draw_seed'])
                sync()
                start = time.perf_counter()
                output = model.generate(**inputs,pad_token_id=pad,num_return_sequences=K,**PARAMS)
                sync()
                elapsed = time.perf_counter()-start
                prefix = inputs.input_ids.repeat_interleave(K,dim=0)
                assert torch.equal(output[:,:prefix.shape[1]],prefix)
                rows = [trim(s,eos,pad) for s in output[:,prefix.shape[1]:].tolist()]
                assert len(rows)==B*K
                record = dict(key=key,seconds=elapsed,ended=w.now(),rows=rows,
                              padded_steps=output.size(1)-prefix.size(1))
                w.write(dest,record)
            files[dest.name]=sha256(dest.read_bytes()).hexdigest()
            print(w.now(),j,'seconds',round(record['seconds'],2),
                  'tokens',sum(map(len,record['rows'])),flush=True)
    w.write(folder/'pilot.json',dict(metadata=info,files=files,ended=w.now()))


def queue():
    JOB.mkdir(parents=True,exist_ok=True)
    with w.lock(JOB/'watch.lock'):
        stable=None
        while (JOB/'armed').exists() and not (w.BASE/'STOP').exists() and not (JOB/'pilot.json').exists():
            tick=time.monotonic()
            try:
                state=w.sample()
                stable=w.advance(stable,state,tick)
                age=0 if stable is None else int(tick-stable[1])
                w.report('queued',state,idle_seconds=age,experiment='maj.batch_live')
                if age>=w.HOLD:
                    w.guard(state['gpu'],batch=True)
                    stable=None
            except (ValueError,OSError,w.subprocess.SubprocessError) as exc:
                stable=None
                print(w.now(),type(exc).__name__,str(exc)[:300],flush=True)
            if (JOB/'pilot.json').exists() or not (JOB/'armed').exists():
                break
            time.sleep(max(1,w.PERIOD-(time.monotonic()-tick)))
        w.report('completed' if (JOB/'pilot.json').exists() else 'stopped',{},
                 experiment='maj.batch_live')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--cpu',action='store_true',help='Distinct control on CPU with separate logs')
    args=p.parse_args()
    queue() if args.queue else generate(args.check,args.cpu)
