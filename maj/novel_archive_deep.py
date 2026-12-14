"""Run the DeepScaleR fixed-policy plan with pinned MATH normalization."""
import ast
from collections import Counter
from hashlib import sha256
import re
import warnings

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from . import data, holdout as h, price_transfer
from .novel_archive import initialize, fingerprint, panel, encode, cell, save
from .novel_archive_prepare import settings, fetch, prepare


def parser(args):
    namespace = {}
    for name in ('util.py', 'math_equivalence.py'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            tree = ast.parse((args.root / name).read_bytes(), filename=name)
        tree.body = [s for s in tree.body if isinstance(s, ast.FunctionDef)
                     and (name != 'util.py' or s.name == 'last_boxed_only_string')]
        exec(compile(tree, name, 'exec'), namespace)

    def extract(text):
        last = namespace['last_boxed_only_string'](text)
        m = re.fullmatch(r'\\(?:boxed|fbox)\s*\{(.*)\}', last or '', re.S)
        return (m.group(1).strip() or None) if m else None

    return extract, namespace['_strip_string'], namespace['is_equiv']


def inventory(args, paths):
    # Request just the PRICE questions instead of the (large) answer pools.
    prior = {name:data.get(name,args.cache,args.data,args.offline)[0]
             for name in ('questions','problems')}
    model,part,n,sha = price_transfer.FILES['train']
    rev = data.REV[data.PRICE]
    name = f'cells/{model}_mathtrain/pools/{part}.parquet'
    rel = 'phase3/price/'+rev+'/'+name
    prior['train'] = data.fetch(args.data/'raw'/rel,
        f'https://huggingface.co/datasets/{data.PRICE}/resolve/{rev}/{name}', n, sha, args.offline,
        args.cache/rel if args.cache else None)[0]
    seen = {}
    for name,src in prior.items():
        column = 'problem' if name == 'problems' else 'question'
        seen[name] = {fingerprint(q) for q in pq.read_table(src,columns=[column])[column].to_pylist()}
    used = set.union(*seen.values())
    stamps, refs = [], []
    setup = dict(generator_model='Qwen/Qwen3-4B-Base',generator_temperature=1.,
                 generator_top_p=1.,generator_max_tokens=8192,num_samples=32,dataset='math_deepscaler',
                 source_split='train',generator_chat_template='qwen_instruct_user_boxed_math')
    for src in paths:
        table = pq.read_table(src,columns=['messages','ground_truth',*setup])
        for key, value in setup.items():
            assert table[key].unique().to_pylist() == [value]
        for row in table.select(['messages','ground_truth']).to_pylist():
            msg, = row['messages']
            assert msg['role'] == 'user'
            stamps.append(fingerprint(msg['content'] or ''))
            refs.append((row['ground_truth'] or '').strip())
    count = Counter(stamps)
    n = len(stamps)
    assert n == 10000
    keep = {i:d for i,d in enumerate(stamps) if d != fingerprint('') and refs[i] and count[d]==1 and d not in used}
    out = dict(setup=setup, total=n, repeated_rows=sum(count[d]>1 for d in stamps),
               empty_prompt=stamps.count(fingerprint('')),empty_reference=refs.count(''),
               overlap_rows={k:sum(d in values for d in stamps) for k,values in seen.items()},
               overlap_any=sum(d in used for d in stamps), retained=len(keep),
               retained_digest=sha256(''.join(sorted(keep.values())).encode()).hexdigest(),
               prior_sha256={k:data.digest(path) for k,path in prior.items()})
    print(out,flush=True)
    return out, keep, refs


def main(args):
    paths = fetch(args)
    out = initialize(args)
    out['inventory'], keep, refs = inventory(args, paths)
    if not args.lengths.exists():
        prepare(args,paths)
    out['lengths_sha256'] = data.digest(args.lengths)
    assert out['lengths_sha256'] == '5d2a57fc65efc95bd0c0977f8ff9a5a7fd8cd3152af1b79f39e9f873f9b2ab26'
    lengths = np.load(args.lengths, allow_pickle=False)
    assert lengths.shape == (10000,32)
    tokenizer = Tokenizer.from_file(str(args.root/'tokenizer.json'))
    extract, strip, equivalent = parser(args)
    engine = h.Engine(args.data,args.cache,args.offline)
    rng = np.random.default_rng(h.SEED)
    bank = {'math':{}, 'literal':{}}
    audit = Counter()
    i = -1
    for src in paths:
        for batch in pq.ParquetFile(src).iter_batches(batch_size=64,columns=['completions','pass_count']):
            for x in batch.to_pylist():
                i += 1
                if i not in keep:
                    continue
                texts, gold, t = x['completions'], refs[i], lengths[i]
                assert len(texts)==32
                if i%10 == 0:
                    checks = tokenizer.encode_batch(texts,add_special_tokens=False)
                    assert [len(v.ids) for v in checks] == t.tolist()
                    audit['length_crosschecks'] += 32
                audit['slots'] += 32
                audit['tokens'] += int(t.sum())
                audit['zero_tokens'] += int((t==0).sum())
                audit['at_or_above_cap'] += int((t>=8192).sum())
                boxed = [extract(text) for text in texts]
                normalized = []
                for key in boxed:
                    try:
                        normalized.append((strip(key) or None) if key else None)
                    except (IndexError,AssertionError,ValueError):
                        audit['strip_fallback'] += 1
                        normalized.append(key)
                y = [int(k is not None and equivalent(a,gold)) for k,a in zip(normalized,boxed)]
                lit = [int(a==gold) for a in boxed]
                diff = sum(y)-x['pass_count']
                audit['publisher_passes'] += x['pass_count']
                audit['publisher_count_mismatches'] += int(diff != 0)
                audit['publisher_abs_pass_diff'] += abs(diff)
                audit['publisher_signed_pass_diff'] += diff
                audit['grade_disagreements'] += sum(g!=z for g,z in zip(y,lit))
                cached = {}
                for key, votes, grades in [('math',normalized,y), ('literal',boxed,lit)]:
                    audit[key+'_missing'] += votes.count(None)
                    audit[key+'_passes'] += sum(grades)
                    rows, conflict = encode(votes, grades, t)
                    audit[key+'_conflicting_classes'] += conflict
                    if tuple(rows) not in cached:
                        inspect = i%10 == 0
                        audit['verified_paths'] += int(inspect)
                        cached[tuple(rows)] = panel(rows,engine,rng,inspect)
                    bank[key][keep[i]] = cached[tuple(rows)]
                if (i+1)%500 == 0:
                    print(i+1,flush=True)
    assert i==9999
    out['audit'] = audit
    out['remainder'] = len(keep)%500
    for key, values in bank.items():
        items = [values[d] for d in sorted(keep.values())]
        out['conditions'][key] = [cell(items[i:i+500],group=i//500) for i in range(0,len(items)-499,500)]
        out['conditions']['union_'+key] = [cell(items)]
    save(args,out)


if __name__ == '__main__':
    main(settings(deep=True))
