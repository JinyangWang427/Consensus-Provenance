"""Second independent set of questions for evaluating the signed predictions."""
from argparse import ArgumentParser
import json
from pathlib import Path
import time
from . import fresh_qa_generate as g, fresh_smol as s, forecast as f, gpu_watch, data

def questions(task,cache,offline):
    pilot=g.prompts(task,cache,offline)
    try:
        g.N+=f.N
        all_rows=g.prompts(task,cache,offline=True)
    finally:
        g.N-=f.N
    assert all_rows[:g.N]==pilot and len(set(i for i,_,_ in all_rows))==g.N+f.N
    return all_rows[g.N:]

def generate(a):
    import torch, transformers
    from downstream import download as dl
    files=s.FILES if a.smol else {dl.WEIGHT:dl.DIGEST}
    for name,digest in files.items():
        assert data.digest(a.model_dir/name)==digest
    suffix='_smol' if a.smol else ''
    prev=f.qa.OUT/('fresh_qa'+suffix+'_votes.json')
    pilot=json.loads(prev.read_text())
    info=pilot['collection'].copy()
    predictions=json.loads(f.OUT.read_text())
    assert predictions['models'][pilot['model']]['votes_sha256']==data.digest(prev)
    assert predictions['plan']==data.digest(f.PLAN)
    assert info['code']==data.digest(Path(g.__file__)) and info['plan']==data.digest(g.PLAN)
    assert info['model']==(s.REV if a.smol else dl.REVISION)
    if a.smol:
        assert info['wrapper']==data.digest(Path(s.__file__)) and info['extension']==data.digest(s.PLAN)
    info.update(forecast=data.digest(f.OUT),followup_plan=data.digest(f.PLAN),
        followup_code=data.digest(Path(__file__)),device=a.device,torch=torch.__version__,
        transformers=transformers.__version__)
    batch=info['batch']
    tok=transformers.AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,padding_side='left')
    pools={t:questions(t,a.data,a.offline) for t in f.TASKS}
    model=transformers.AutoModelForCausalLM.from_pretrained(a.model_dir,dtype=torch.bfloat16,
                attn_implementation='sdpa',local_files_only=True).eval()
    if a.device=='cuda:0':
        guard=gpu_watch.lock(gpu_watch.SHARED)
        for _ in range(4):
            try:
                if not gpu_watch.idle(gpu_watch.sample()):
                    raise SystemExit('device not idle')
                break
            except gpu_watch.subprocess.TimeoutExpired:
                time.sleep(1)
        else:
            raise SystemExit('telemetry unavailable')
    model.to(a.device)
    assert info['eos']==model.generation_config.eos_token_id
    print(info,flush=True)
    with torch.inference_mode():
        for task,rows in pools.items():
            dest=a.data/'extra'/('smol' if a.smol else 'runs')/task
            dest.mkdir(exist_ok=True,parents=True)
            ordered=sorted(rows,key=lambda x:len(tok.encode(x[1])))
            for start in range(0,f.N,batch):
                cur=ordered[start:start+batch]
                key=dict(info=info,indices=[r[0] for r in cur],prompt_hash=[g.hashstr(r[1]) for r in cur])
                out=dest/f'{start:04d}.json'
                if out.exists():
                    if json.loads(out.read_text())['key']!=key:
                        raise ValueError('resume mismatch')
                    continue
                if (a.data/'STOP').exists():
                    return
                if a.device=='cuda:0' and start%200==0:
                    try:
                        if gpu_watch.sample()['compute_processes']>1:
                            raise SystemExit('yielding device to other users')
                    except gpu_watch.subprocess.TimeoutExpired:
                        print('transient telemetry timeout',flush=True)
                packed=g.packed(tok,cur).to(a.device)
                t=time.perf_counter()
                gen=g.generate(model,tok,packed,g.uniforms(task,key['indices']))
                assert len(gen)==len(cur)*g.K
                gpu_watch.write(out,dict(key=key,tokens=gen,seconds=time.perf_counter()-t))
                print(task,start,packed.input_ids.size(1),sum(map(len,gen)),round(time.perf_counter()-t,3),flush=True)
    if a.device=='cuda:0':
        guard.close()

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    p.add_argument('--data',type=Path,default=g.DEFAULT)
    p.add_argument('--model-dir',type=Path,default=g.MODEL)
    p.add_argument('--smol',action='store_true')
    p.add_argument('--offline',action='store_true')
    generate(p.parse_args())
