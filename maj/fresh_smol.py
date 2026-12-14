"""Repeat the frozen short-answer experiment with SmolLM2."""
from pathlib import Path
from argparse import ArgumentParser
import time
import json
import numpy as np
from . import data, gpu_watch, fresh_qa_generate as g

REV = '31b70e2e869a7173562077fd711b654946d38674'
PLAN = Path(__file__).with_name('fresh_smol_protocol.md')
FILES = {
    'model.safetensors':'f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8',
    'tokenizer.json':'9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c',
    'tokenizer_config.json':'4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df',
    'generation_config.json':'87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013',
    'config.json':'994f50b16abb4ae00880baefe03c10260b5bd608d2bf586f7056ca05a534feea',
    'special_tokens_map.json':'2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52',
    'vocab.json':'82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79',
    'merges.txt':'0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510',
}

def run(a):
    import torch, transformers
    for f,sha in FILES.items():
        assert data.digest(a.model_dir/f)==sha, f
    tok=transformers.AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,padding_side='left')
    assert tok.padding_side=='left' and tok.eos_token_id==2 and tok.pad_token_id is not None
    pools={t:g.prompts(t,a.data,a.offline) for t in g.TASKS}
    model=transformers.AutoModelForCausalLM.from_pretrained(a.model_dir,dtype=torch.bfloat16,
                attn_implementation='sdpa',local_files_only=True).eval()
    if a.device=='cuda:0':
        guard=gpu_watch.lock(gpu_watch.SHARED)
        if not gpu_watch.idle(gpu_watch.sample()):
            raise SystemExit('device not idle')
    model.to(a.device)
    info=dict(model=REV,torch=torch.__version__,transformers=transformers.__version__,
        eos=model.generation_config.eos_token_id,device=a.device,plan=data.digest(g.PLAN),
        code=data.digest(Path(g.__file__)),seed=g.SEED,K=g.K,cap=g.CAP,top_k=20,temp=.8,batch=10,
        extension=data.digest(PLAN),wrapper=data.digest(Path(__file__)))
    assert info['eos']==2
    print(info,flush=True)
    with torch.inference_mode():
        for task,rows in pools.items():
            dest=a.data/'smol'/task
            dest.mkdir(exist_ok=True,parents=True)
            ordered=sorted(rows,key=lambda x:len(tok.encode(x[1])))
            for start in range(0,g.N,10):
                cur=ordered[start:start+10]
                key=dict(info=info,indices=[r[0] for r in cur],prompt_hash=[g.hashstr(r[1]) for r in cur])
                out=dest/f'{start:03d}.json'
                if out.exists():
                    if json.loads(out.read_text())['key']!=key:
                        raise ValueError('resume mismatch')
                    continue
                if (a.data/'STOP').exists():
                    return
                if a.device=='cuda:0' and start%100==0:
                    try:
                        if gpu_watch.sample()['compute_processes']>1:
                            raise SystemExit('yielding device to other users')
                    except gpu_watch.subprocess.TimeoutExpired:
                        print('transient telemetry timeout',flush=True)
                batch=g.packed(tok,cur).to(a.device)
                t=time.perf_counter()
                gen=g.generate(model,tok,batch,g.uniforms(task,key['indices']))
                assert len(gen)==len(cur)*g.K
                gpu_watch.write(out,dict(key=key,tokens=gen,seconds=time.perf_counter()-t))
                print(task,start,batch.input_ids.size(1),sum(map(len,gen)),round(time.perf_counter()-t,3),flush=True)
    if a.device=='cuda:0':
        guard.close()

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    p.add_argument('--data',type=Path,default=g.DEFAULT)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--offline',action='store_true')
    run(p.parse_args())
