"""Prepare a frozen secondary test from public GSM8K-Platinum rollouts.

Run python3 -B maj/gsm_data.py, with tokenizers==0.22.2. The first three
shards (filename order) and first 64 of 1,024 completions per source row are
retained. Score protocols use only prefixes of 16 and 32. No split, marker
choice or question inclusion uses a grade or the publisher's pass_count.

This generator was prompted with qwen_instruct_user_boxed_math. Use its final
complete box first. Secondary numeric extraction follows the strict and
flexible alternatives in the EleutherAI lm-evaluation-harness GSM8K task:
https://github.com/EleutherAI/lm-evaluation-harness/blob/b733598568fde3afa0e008892f8e7bb18cd472b6/lm_eval/tasks/gsm8k/gsm8k.yaml
We use exact decimals, prioritize boxes and preserve failed extractions as
abstentions, so this does not reproduce an official harness evaluation.
"""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import pyarrow.parquet as pq
import tokenizers

if __package__:
    from .data import DEFAULT, fetch, digest, math_key, normalized, require
else:
    from data import DEFAULT, fetch, digest, math_key, normalized, require

REPO = 'mnoukhov/gsm8k-platinum-qwen2.5-0.5b-base-1024samples'
REV = '3a2e3cf96cd48d6c2586854cfd920f242e390f8b'
MODEL = 'Qwen/Qwen2.5-0.5B'
TOKENIZER_REV = '060db6499f32faf8b98477b0a26969ef7d8b9987'
TOKENIZER = (7031645, 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539')
SHARDS = (
    (441766347, 'd59b38e4c029bc4711d78d7a3edc3a8dedad300cbcac0fac51017b501a353d44'),
    (448606512, '4e412995803909ed697534691eba76ace555a7f75014387a9b26d90d1f53713c'),
    (439851121, 'aa4047c20b84c7933a4f3dc564e2c1fef7f85b15a725073c128b7c234666bf14'),
)
WIDTH = 64
# A fractional suffix must contain a digit, excluding sentence punctuation.
NUMBER = re.compile(r'[-+]?(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+)')
MARKER = re.compile(r'####\s*\$?\s*(' + NUMBER.pattern + ')')


def parse(text):
    """Return an answer equality key and the extraction channel, without gold."""
    text = text.replace('\N{MINUS SIGN}', '-')
    box = math_key(text)
    if box:
        box = box.replace('\\$', '').strip().rstrip('.')
        if NUMBER.fullmatch(box):
            return Decimal(box.replace(',', '')), 'box'
    last = None
    for hit in MARKER.finditer(text):
        last = hit[1]
    if last is not None:
        return Decimal(last.replace(',', '')), 'marker'
    # A non-numeric box is an explicit but unsupported answer. Do not count
    # an unrelated numeral in the reasoning as the candidate in this case.
    if box:
        return None, 'non_numeric_box'
    for hit in NUMBER.finditer(text):
        last = hit[0]
    if last is None:
        return None, 'missing'
    return Decimal(last.replace(',', '')), 'fallback'


def parse_currency_fixed(text):
    """Opt-in correction for escaped currency. Preserve the frozen parse().

    math_key removes dollar signs inside boxes. Convert an escaped dollar
    first so that no stray backslash survives into numeric validation.
    """
    return parse(text.replace(r'\$', '$'))


def check_parser():
    cases = [(r'11 then \boxed{1,200.00}', (1200, 'box')),
             (r'\boxed{3} then \fbox{-1} then #### 5', (-1, 'box')),
             ('#### 4\n#### $1,207.00.', (1207, 'marker')),
             ('profit minus −30.', (-30, 'fallback')),
             (r'\boxed{\frac{1}{2}}', (None, 'non_numeric_box')),
             ('', (None, 'missing'))]
    for text, expected in cases:
        require(parse(text) == expected, 'numeric parser self-check')
        require(parse_currency_fixed(text) == expected, 'currency parser compatibility')
    # Keep the pre-fix outcome reproducible for the old archives.
    require(parse(r'\boxed{\$1,170}') == (None, 'non_numeric_box'), 'frozen currency handling')
    for text, expected in [(r'\boxed{\$1,170}', (1170, 'box')),
                           (r'\fbox{\$-5.00}', (-5, 'box')),
                           (r'#### \$12', (12, 'marker')),
                           (r'\$4 followed by \boxed{\$7}', (7, 'box')),
                           (r'\boxed{\$5+6}', (None, 'non_numeric_box'))]:
        require(parse_currency_fixed(text) == expected, 'currency parser regression')


def inputs(out, offline):
    raw = out / 'raw' / 'gsm'
    tok, details = fetch(raw / 'tokenizer.json',
                         f'https://huggingface.co/{MODEL}/resolve/{TOKENIZER_REV}/tokenizer.json',
                         *TOKENIZER, offline)
    files = {'tokenizer.json': details}
    paths = []
    for i, (size, key) in enumerate(SHARDS):
        name = f'test-{i:05}-of-00005.parquet'
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/{name}'
        path, files[name] = fetch(raw / name, url, size, key, offline)
        paths.append(path)
    return tok, paths, files


def rows(path):
    fields = ['prompt', 'ground_truth', 'num_samples', 'generator_model',
              'generator_chat_template', 'generator_temperature', 'generator_top_p',
              'generator_max_tokens', 'completions']
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2, columns=fields, use_threads=False):
        for i in range(len(batch)):
            values = [batch.column(k)[i].as_py() for k in range(len(fields) - 1)]
            prompt, gold, samples, model, template, temp, p, maximum = values
            comp = batch.column(len(fields) - 1)[i].values
            require(len(comp) == samples == 1024 and model == MODEL, 'unexpected rollout cell')
            require((template, temp, p, maximum) == ('qwen_instruct_user_boxed_math', 1., 1., 4096),
                    'unexpected generation settings')
            require(type(gold) is int, 'non-integer reference')
            texts = comp.slice(0, WIDTH).to_pylist()
            require(all(isinstance(t, str) for t in texts), 'missing source response')
            yield sha256(normalized(prompt).encode()).hexdigest(), gold, texts


def prefix_agreement(prefixes, width):
    """Compare distinct question rows at matching vs different source slot numbers.

    The diagnostic uses no correctness or voting outcomes. A slot effect might
    reflect shared sampling state, decoding conventions, or another mechanism.
    """
    def pairs(strings):
        return sum(n * (n - 1) for n in Counter(strings).values())
    rows = [r[:width] for r in prefixes]
    total = pairs(s for row in rows for s in row) - sum(pairs(r) for r in rows)
    aligned = sum(pairs(column) for column in zip(*rows, strict=True))
    n = len(rows) * (len(rows) - 1) * width
    return dict(same_slot=aligned / n, different_slots=(total - aligned) / (n * (width - 1)))


def convert(tokenizer, paths):
    count = {k: Counter() for k in [16, 32, WIDTH]}
    ids, groups, grades, lengths, explicit = [], [], [], [], []
    shard_sizes, prefixes = [], []
    for path in paths:
        before = len(ids)
        for uid, gold, texts in rows(path):
            ids.append(uid)
            prefixes.append([text[:24] for text in texts])
            values, channel = zip(*(parse(t) for t in texts))
            enc = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
            lengths.append([len(e.ids) for e in enc])
            codes = {}
            groups.append([-1 if v is None else codes.setdefault(v, len(codes)) for v in values])
            grades.append([v is not None and v == gold for v in values])
            explicit.append([c in ('box', 'marker') for c in channel])
            for k in count:
                count[k].update(channel[:k])
        shard_sizes.append(len(ids) - before)
        print(path.name, shard_sizes[-1], 'question panels', flush=True)
    arrays = dict(ids=np.asarray(ids), group=np.asarray(groups, dtype=np.int16),
                  grade=np.asarray(grades, dtype=bool), tokens=np.asarray(lengths, dtype=np.int32),
                  explicit=np.asarray(explicit, dtype=bool))
    require(arrays['group'].shape == (len(ids), WIDTH), 'panel width')
    require(not arrays['grade'][arrays['group'] == -1].any(), 'abstention grade')
    stats = dict(rows_in_shard=shard_sizes, rows=len(ids), unique_prompts=len(set(ids)),
                 width=WIDTH, format_counts_by_prefix=count,
                 prefix24_by_width={k: prefix_agreement(prefixes, k) for k in count},
                 empty_text_slots=int((arrays['tokens'] == 0).sum()),
                 reencoded_over_cap=int((arrays['tokens'] > 4096).sum()))
    return arrays, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DEFAULT)
    ap.add_argument('--offline', action='store_true')
    args = ap.parse_args()
    check_parser()
    os.environ.setdefault('RAYON_NUM_THREADS', '4')
    tok, paths, files = inputs(args.out, args.offline)
    encoder = tokenizers.Tokenizer.from_file(str(tok))
    encoder.no_padding()
    encoder.no_truncation()
    arrays, stats = convert(encoder, paths)
    dest = args.out / 'gsm.npz'
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        tmp = Path(temp) / dest.name
        np.savez_compressed(tmp, **arrays)
        tmp.replace(dest)
    info = dict(files=files, model=MODEL, tokenizers_version=tokenizers.__version__,
                selection='First 3 of 5 source shards by filename, first 64 of 1024 completions '
                          'in source order. No deduplication. ID hashes group identical normalized prompts.',
                sampling='Temperature 1, top-p 1, cap 4096. Slot order and seeds are undocumented.',
                diagnostic='prefix24_by_width measures identical first 24 characters (or '
                           'the whole string if shorter) across distinct rows at matching and '
                           'different slot indices. A slot effect does not identify its cause.',
                grade='Numeric final box, then ####, then last numeric literal if no box. '
                      'Compare exactly to integer ground_truth. Unsupported and missing answers '
                      'abstain. explicit flags numeric box or #### only. No pass_count used.',
                cost='Retokenized output text, no special tokens added. Excludes prompts, '
                     'unobserved stop tokens and runtime overhead. No generation-token logs.',
                sha256=digest(dest), **stats)
    (args.out / 'gsm-provenance.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
