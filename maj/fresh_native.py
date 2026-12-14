"""CPU, FP32. Compare the short-answer collector against native greedy generation."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch


def cpu_only():
    os.environ.update(CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false',
                      OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1', RAYON_NUM_THREADS='1', HF_HUB_OFFLINE='1')
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    import torch
    import pyarrow as pa
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def inputs(g, tok, pool):
    """First four prompts with different token lengths in the frozen split order."""
    import torch
    rows, texts, sizes = [], [], set()
    for row in pool:
        ids = tok.apply_chat_template([dict(role='user', content=row[1])],
                                      tokenize=True, add_generation_prompt=True)
        if len(ids) in sizes:
            continue
        sizes.add(len(ids))
        rows.append(row)
        texts.append(ids)
        if len(rows) == 4:
            break
    assert len(rows) == 4 and tok.padding_side == 'left'
    batch = g.packed(tok, rows)
    expected = [[tok.pad_token_id]*(max(sizes)-len(ids)) + ids for ids in texts]
    mask = [[0]*(max(sizes)-len(ids)) + [1]*len(ids) for ids in texts]
    assert torch.equal(batch.input_ids, torch.tensor(expected))
    assert torch.equal(batch.attention_mask, torch.tensor(mask))
    return rows, batch


def trial(g, tok, model, pool):
    import numpy as np
    from transformers import GenerationConfig

    rows, batch = inputs(g, tok, pool)
    eos = model.generation_config.eos_token_id
    terminals = [eos] if isinstance(eos, int) else eos
    pad = tok.pad_token_id
    # The collector samples raw logits. Qwen's saved generation config has
    # repetition_penalty=1.1, so use an explicit unpenalized greedy config.
    cfg = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.,
                           max_new_tokens=g.CAP, use_cache=True, eos_token_id=eos,
                           bos_token_id=model.generation_config.bos_token_id, pad_token_id=pad)
    prediction = model.generate(**batch, generation_config=cfg)
    assert prediction[:, :batch.input_ids.size(1)].equal(batch.input_ids)
    native = []
    for ids in prediction[:, batch.input_ids.size(1):].tolist():
        end = next((j+1 for j,tok_id in enumerate(ids) if tok_id in terminals), len(ids))
        assert all(i == pad for i in ids[end:])
        native.append(ids[:end])
    traced = []

    def capture(_module, args, kwargs):
        traced.append(kwargs['input_ids'].shape[0])

    k = 2
    with patch.object(g, 'K', k):
        handle = model.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            custom = g.generate(model, tok, batch, np.zeros((len(rows)*k,g.CAP), dtype=float))
        finally:
            handle.remove()
    target = [ids for ids in native for _ in range(k)]
    expected = [len(rows)] + [sum(len(seq)>j for seq in target) for j in range(1,max(map(len,target)))]
    digest = lambda ids:g.hashstr(json.dumps(ids, separators=(',',':')))
    mismatches = [i for i, (x,y) in enumerate(zip(target,custom,strict=True)) if x!=y]
    duplicates = sum(custom[i]!=custom[i+1] for i in range(0,len(custom),k))
    return dict(indices=[r[0] for r in rows], prompt_sha256=[g.hashstr(r[1]) for r in rows],
                input_lengths=batch.attention_mask.sum(dim=1).tolist(),
                output_lengths=[len(seq) for seq in native],
                native_eos=[seq[-1] if seq[-1] in terminals else None for seq in native],
                collector_lengths=[len(seq) for seq in custom],
                collector_eos=[seq[-1] if seq[-1] in terminals else None for seq in custom],
                native_repeated_sha256=digest(target), collector_sha256=digest(custom),
                expected_forward_sizes=expected, collector_forward_sizes=traced,
                partial_compaction_steps=sum(a>b for a,b in zip([k*len(rows)]+traced[1:],traced[1:])),
                different_pairs=duplicates, mismatched_rows=mismatches,
                passed=(not mismatches and not duplicates and expected==traced))


def verify_model(g, folder, revision, expected, pools):
    import torch
    import transformers
    from . import data
    for name, sha in expected.items():
        assert data.digest(folder/name)==sha, name
    tok = transformers.AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side='left')
    model = transformers.AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32, attn_implementation='sdpa').eval()
    assert model.device.type=='cpu' and model.dtype==torch.float32
    assert tok.pad_token_id==model.generation_config.pad_token_id
    result = dict(revision=revision, weights=expected['model.safetensors'],
                  eos=model.generation_config.eos_token_id, pad=tok.pad_token_id,
                  saved_repetition_penalty=model.generation_config.repetition_penalty, tasks={})
    with torch.inference_mode():
        for task in g.TASKS:
            x = trial(g, tok, model, pools[task])
            result['tasks'][task] = x
            print(revision[:8],task,x['input_lengths'],x['output_lengths'],x['passed'],flush=True)
    return result


def main(args):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    cpu_only()
    import gc
    import torch
    import transformers
    from downstream import download
    from . import data, fresh_qa_generate as g, fresh_smol as smol
    pools = {t:g.prompts(t,args.data or g.DEFAULT,args.offline) for t in g.TASKS}
    out = dict(device='cpu',dtype='float32',attn='sdpa',torch=torch.__version__,
               transformers=transformers.__version__,cap=g.CAP,k=2,uniform=0.,
               do_sample=False, num_beams=1, repetition_penalty=1.,
               collector_sha256=data.digest(Path(g.__file__)),protocol_sha256=data.digest(g.PLAN),
               smol_protocol_sha256=data.digest(smol.PLAN),sources_sha256=data.digest(g.SOURCES))
    out['qwen'] = verify_model(g,g.MODEL,download.REVISION,{download.WEIGHT:download.DIGEST},pools)
    gc.collect()
    out['smol'] = verify_model(g,args.model_dir,smol.REV,smol.FILES,pools)
    cells = [v for m in ('qwen','smol') for v in out[m]['tasks'].values()]
    out['summary'] = dict(prompts=sum(len(v['indices']) for v in cells),
                          slots=sum(len(v['collector_lengths']) for v in cells),
                          tokens=sum(sum(v['collector_lengths']) for v in cells),
                          eos=sum(e is not None for v in cells for e in v['collector_eos']),
                          smaller_batch_events=sum(v['partial_compaction_steps'] for v in cells),
                          passed_batches=sum(v['passed'] for v in cells))
    dest = g.ROOT/'results/maj/fresh_native.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
    print(out['summary'])
    assert all(v['passed'] for v in cells)
    assert all(sum(x['partial_compaction_steps'] for x in out[m]['tasks'].values()) for m in ('qwen','smol'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True, help='SmolLM2-1.7B-Instruct snapshot')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--offline', action='store_true')
    main(parser.parse_args())
