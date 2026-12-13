"""Compare the frozen GSM adapter against the unmodified lm-eval filters and grader.

Run python3 -B -m maj.parser_audit from the repo root. This post-hoc check
requires the GSM repeat archive, the last two source shards and tokenizer.
The first run downloads eight small, digest-pinned files, then accepts --offline.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import partial
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import comb
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

from . import gsm_data as gsm, gsm_new, screen
from .data import DEFAULT, digest, fetch, normalized, require

REV = 'b733598568fde3afa0e008892f8e7bb18cd472b6'
SOURCE = f'https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/{REV}/'
# Keep the upstream license and per-file attribution in the local cache.
FILES = {
    'LICENSE.md': (1067, 'a806e42547620dffbc2ec0333322c8b3523b4af11e059be14ef81aa5b1ae021f'),
    'lm_eval/tasks/gsm8k/gsm8k.yaml': (1014, '82eb1780b263bc040729032b3e076990c7933f42163c91e359f38820dd1d8833'),
    'lm_eval/api/instance.py': (1060, '9de61baa83b771a91b509613d43a7d2189b4594d745d64e50040ba0daff86590'),
    'lm_eval/api/filter.py': (2149, 'e174744a3ecaff78af34a60d6074bc8945801da50c6028d58f464cb2866c7dfe'),
    'lm_eval/api/registry.py': (22281, 'df76c22a872b5176620b3cd04f8c07f04ba93af66206d62f4670c1f77cf32c45'),
    'lm_eval/api/metrics.py': (19156, 'bf217f7dae049098959886592a059b5132faf45fb456139eb76b9a16dd4ba0a1'),
    'lm_eval/filters/extraction.py': (8679, '6ff7e8cc631b0a8eeab4e37d40c21924e56e73f9d38c5d8ed852666ab32dcb4a'),
    'lm_eval/filters/selection.py': (2105, '5f8264dce91dd1282b84487d703e7e2bb11bef5fd6c93f91b4e51342a4fb76ab'),
}


def harness(folder, offline):
    import sacrebleu  # upstream metrics.py import
    import yaml
    files, modules = {}, {}
    # Only these digest-verified modules are needed. No changes to the installed
    # lm_eval or dependency stubs. Restore the previous import state afterwards.
    with patch.dict(sys.modules):
        for key, (n, h) in FILES.items():
            path, files[key] = fetch(folder/Path(key).name, SOURCE+key, n, h, offline)
            if path.suffix == '.py':
                name = key[:-3].replace('/', '.')
                spec = spec_from_file_location(name, path)
                mod = modules[path.stem] = sys.modules[name] = module_from_spec(spec)
                exec(compile(path.read_bytes(), str(path), 'exec'), mod.__dict__)
            elif path.suffix == '.yaml':
                config = yaml.safe_load(path.read_text())
    registry = modules['registry']
    pipelines = []
    for pipe in config['filter_list']:
        filters = []
        for settings in pipe['filter']:
            args = settings.copy()
            filters.append(partial(registry.get_filter(args.pop('function')), **args))
        pipelines.append(modules['filter'].FilterEnsemble(pipe['name'], filters))
    metric, = config['metric_list']
    options = {k: metric[k] for k in ('regexes_to_ignore', 'ignore_case', 'ignore_punctuation')}
    exact = partial(registry.get_metric(metric['metric']), **options)
    require(set(p.name for p in pipelines) == {'strict-match', 'flexible-extract'}, 'task filters')

    def run(texts, gold):
        items = [modules['instance'].Instance('generate_until', {}, (), i, resps=[text])
                 for i, text in enumerate(texts)]
        for pipeline in pipelines:
            pipeline.apply(items)
            keys = []
            for item in items:
                raw = item.filtered_resps[pipeline.name]
                # Candidate grade is checked with the upstream singleton metric.
                # Our panel extension uses strings normalized by the same options.
                hit = exact(predictions=[raw], references=[f'#### {gold}'])['exact_match']
                key = raw.lower()
                for pattern in options['regexes_to_ignore']:
                    key = re.sub(pattern, '', key)
                key = None if raw == '[invalid]' else key
                require(hit == (key == str(gold)), 'native score and grouping disagree')
                keys.append(key)
            yield pipeline.name, keys

    return run, dict(revision=REV, files=files, pyyaml=yaml.__version__, sacrebleu=sacrebleu.__version__)


def encode(keys):
    table = {}
    return [-1 if x is None else table.setdefault(x, len(table)) for x in keys]


def rows(data):
    meta = json.loads((data/'gsm_repeat-provenance.json').read_text())
    require(digest(data/'gsm_repeat.npz') == meta['sha256'], 'repeat archive checksum')
    with np.load(data/'gsm_repeat.npz', allow_pickle=False) as ref:
        cached = {k: ref[k][726:] for k in ('ids', 'group', 'grade', 'tokens', 'explicit')}
    require(cached['group'].shape == (483, 64), 'repeat shape')
    raw = data/'raw/gsm'
    token_path = raw/'tokenizer.json'
    require(digest(token_path) == gsm.TOKENIZER[1], 'tokenizer checksum')
    tokenizer = gsm.tokenizers.Tokenizer.from_file(str(token_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    i = 0
    for shard, (n, h) in enumerate(gsm_new.SHARDS, 3):
        path = raw/f'test-{shard:05}-of-00005.parquet'
        require(path.stat().st_size == n and digest(path) == h, 'shard checksum')
        for batch in pq.ParquetFile(path).iter_batches(
                batch_size=2, columns=['prompt', 'ground_truth', 'completions'], use_threads=False):
            for j in range(len(batch)):
                prompt, gold = (batch.column(k)[j].as_py() for k in (0, 1))
                uid = sha256(normalized(prompt).encode()).hexdigest()
                require(uid == cached['ids'][i] and type(gold) is int, 'prompt or label mismatch')
                texts = batch.column(2)[j].values.slice(64, 64).to_pylist()
                enc = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
                tokens = [len(x.ids) for x in enc]
                values, channels = zip(*(gsm.parse(text) for text in texts))
                explicit = [c in ('box', 'marker') for c in channels]
                for k, v in [('group', encode(values)), ('grade', [x == gold for x in values]),
                             ('explicit', explicit), ('tokens', tokens)]:
                    np.testing.assert_array_equal(cached[k][i], v)
                yield texts, gold, tokens, values, channels
                i += 1
        print(path.name, i, 'rows verified', flush=True)
    require(i == 483, 'row count')


def panel(keys, grades, tokens):
    counts = Counter(x for x in keys if x is not None)
    max_count = max(counts.values(), default=0)
    top = [x for x, count in counts.items() if count == max_count]
    positive = {x for x, grade in zip(keys, grades, strict=True) if grade}
    target = Fraction(sum(x in positive for x in top), len(top)) if top else Fraction(0)
    p = screen.design(encode(keys), grades, tokens, 16, 'combined')
    require(p.target == target, 'panel score mismatch')
    variance = p.risk + (p.bias**2/(1-p.early) if p.early != 1 else 0)
    # Any panel-unbiased estimator returning zero whenever all first 16
    # grades are zero has variance at least this much by conditioning.
    # Verify attainment by the separate zero-only design and the lower
    # bound for the combined policy using exact fractions throughout.
    q = Fraction(comb(32-sum(grades), 16), comb(32, 16))
    floor = target**2*q/(1-q) if q < 1 else Fraction(0)
    z = screen.design(encode(keys), grades, tokens, 16, 'zeros')
    zvar = z.risk + (z.bias**2/(1-z.early) if z.early != 1 else 0)
    require(zvar == floor <= variance, 'variance lower bound')
    return (float(target), float(variance), float(p.tokens), sum(tokens),
            sum(x is None for x in keys), sum(grades), not top, len(top) > 1)


def summary(records):
    target, variance, cost, full, invalid, correct, empty, tied = np.array(records).T
    n = len(records)
    # Retrospective necessary checkpoint length, not a selected policy.
    floors = []
    for length in range(1, 33):
        q = np.array([comb(32-int(h), length)/comb(32, length) for h in correct])
        var = target**2*q/np.where(q < 1, 1-q, 1)
        floors.append(100*np.sqrt(var.sum())/n)
    require(np.all(np.diff(floors) <= 1.e-12), 'nonmonotone floor')
    return dict(floor_L16_pp=floors[15], first_L_allowing_half_pp=next(
                    i+1 for i, x in enumerate(floors) if x <= .5),
                candidates=32*n, correct=int(sum(correct)), abstained=int(sum(invalid)),
                accuracy_pct=100*correct.mean()/32, valid_pct=100*(1-invalid.mean()/32),
                all_invalid_questions=int(sum(empty)), tied_top_questions=int(sum(tied)),
                full_score_pct=100*target.mean(), full_reencoded_tokens=int(sum(full)),
                savings_pct=100*(1-cost.sum()/full.sum()),
                rmse_pp=100*np.sqrt(variance.sum())/n)


def audit(data, offline):
    gsm.check_parser()
    native, source = harness(data/'raw/parser', offline)
    banks = {start: defaultdict(list) for start in (64, 96)}
    changes = {start: defaultdict(Counter) for start in banks}
    for texts, gold, tokens, values, channels in rows(data):
        modes = {}
        for name, (keys, tags) in [('frozen', (values, channels)),
                                   ('currency', zip(*(gsm.parse_currency_fixed(t) for t in texts)))]:
            modes[name] = list(keys)
            modes[name+'_explicit'] = [v if t in ('marker', 'box') else None
                                       for v, t in zip(keys, tags, strict=True)]
        modes.update(native(texts, gold))
        # Keep the unmodified flexible extractor above as primary. This extra
        # diagnostic masks punctuation-only matches during panel voting.
        modes['flexible-digits'] = [x if x and re.search(r'[0-9]', x) else None
                                    for x in modes['flexible-extract']]
        for start, method in banks.items():
            sl = slice(start-64, start-32)
            for name, row in modes.items():
                key = row[sl]
                reference = gold if name.startswith(('currency', 'frozen')) else str(gold)
                grades = [x == reference for x in key]
                row_stats = panel(key, grades, tokens[sl])
                method[name].append(row_stats)
                base = 'frozen_explicit' if name.endswith('_explicit') or name == 'strict-match' else 'frozen'
                ref = modes[base][sl]
                d = changes[start][name]
                d['validity_flips'] += sum((a is None) != (b is None) for a,b in zip(key, ref))
                d['new_hits'] += sum(h and b != gold for h,b in zip(grades, ref))
                d['lost_hits'] += sum(not h and b == gold for h,b in zip(grades, ref))
                d['changed_panel_scores'] += row_stats[0] != method[base][-1][0]
                if name.startswith('currency'):
                    d['changed_values'] += sum(a != b for a,b in zip(key, ref))
                if name == 'flexible-extract':
                    d['digitless'] += sum(x is not None and not re.search(r'[0-9]', x) for x in key)
    results = {}
    for start, method in banks.items():
        block = results[str(start)] = {}
        for name, records in method.items():
            base = 'frozen_explicit' if name.endswith('_explicit') or name == 'strict-match' else 'frozen'
            block[name] = dict(**summary(records), compared_to=base, **changes[start][name])
            row = block[name]
            shift = row['full_score_pct'] - block[base]['full_score_pct']
            row['target_shift_pp'] = shift
            row['rmse_vs_reference_pp'] = float(np.hypot(shift, row['rmse_pp']))
            print(start, name, *(round(row[k], 4) for k in
                  ('valid_pct', 'accuracy_pct', 'full_score_pct', 'savings_pct', 'rmse_pp')))
    return dict(scope='Same final 483 GSM8K-Platinum prompts, disjoint zero-based slot blocks. '
                      'Native singleton filters and metric only, project 32-slot voting and grade screen. '
                      'Each parser has its own full-panel target. All slots billed including invalid.',
                source=source, generator=gsm.MODEL, data_revision=gsm.REV, tokenizers=gsm.tokenizers.__version__,
                checks='Frozen classes, grades, explicit flags, re-encoded lengths and prompt IDs '
                       'matched cached arrays. Native singleton grades matched grouped-string grades.',
                blocks=results)


if __name__ == '__main__':
    os.environ.setdefault('RAYON_NUM_THREADS', '1')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--data', type=Path, default=DEFAULT)
    p.add_argument('--out', type=Path, default=screen.ROOT/'results/maj/parser_audit.json')
    a = p.parse_args()
    report = audit(a.data, a.offline)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
