"""Prepare 42 public OLMo 3 7B rollout panels. No stopping or score estimates.

Run python3 -B maj/mt_data.py for a standalone download, or use
--cache ../exp_idea4_gp_condorcet/data --offline for verified cached inputs.
With prior derived files in the supplied cache, check all arrays against them
after masking grades of missing answers. The cache is read-only.

CC BY 4.0 data by reasoning-cues, https://creativecommons.org/licenses/by/4.0/
https://huggingface.co/datasets/reasoning-cues/rollouts-mt-control
https://huggingface.co/datasets/reasoning-cues/rollouts-mt-chicken-all
https://huggingface.co/datasets/reasoning-cues/rollouts-mt-question-okay
Prompt and grading framework credited by the cards: https://github.com/sophicle/reason
Reuses the public file selections and conversion conventions of local
exp_idea4_gp_condorcet eval/fresh7.py::pack_mt and eval/scan4.py::local_groups.
Only the mt_sources.json selection is included here. No sibling code is run.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from .data import DEFAULT, digest, fetch, require
else:
    from data import DEFAULT, digest, fetch, require


MANIFEST = Path(__file__).with_name('mt_sources.json')
MANIFEST_SHA = '28d0b6bbd8372726d32d7ce7c37cc7712dcd6c8e950d382b0c0018adb27f27a6'
TASKS = {'aime2024': 30, 'aime2025': 30, 'amc23': 40, 'gpqa_diamond': 198,
         'gsm8k': 1319, 'math500': 500, 'olympiadbench': 300}
PROMPTS = ('boxed', 'rlzero')
MODELS = {
    'mt-control': 'reasoning-cues/olmo3-7b-mt-control',
    'mt-chicken-all': 'reasoning-cues/olmo3-7b-mt-chicken_all',
    'mt-question-okay': 'amil-sophie-kevin/olmo3-7b-mt-question_okay',
}
WIDTH = 32


def source(name, spec, part, args):
    key = Path(name) / part
    mirror = None
    if args.cache:
        for root in ('phase7/fresh', 'phase4/scan'):
            if (args.cache / root / key).is_file():
                mirror = args.cache / root / key
                break
    location = args.out / 'raw' / 'mt' / key
    url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{part}"
    size, checksum = spec['files'][part]
    return fetch(location, url, size, checksum, args.offline, mirror)


def classes(answers):
    codes = {}
    require(all(v is None or (isinstance(v, str) and v) for v in answers), 'answer schema')
    return [-1 if v is None else codes.setdefault(v, len(codes)) for v in answers]


def panel(path, name, prompt, task):
    summary = json.loads(path.read_bytes())
    cell = '/'.join([name.replace('-', '_'), prompt, task])
    require(summary['cell'] == cell and summary['complete'] and summary['arm'] == 'none', cell)
    rows = summary['per_problem']
    n = TASKS[task]
    require(summary['n_problems'] == len(rows) == n, 'incorrect question count')
    require(summary['n_rollouts'] == n * WIDTH and summary['rollouts_per_problem'] == WIDTH,
            'incorrect rollout count')
    require(summary['max_tokens_used'] == [7168], 'unexpected cap')
    require(all(r['rollout_index'] == list(range(WIDTH)) for r in rows.values()), 'slot order')
    ids = np.array(list(rows), dtype=str)
    groups = np.asarray([classes(r['answer']) for r in rows.values()], dtype=np.int32)
    raw = np.asarray([r['correct'] for r in rows.values()])
    costs = np.asarray([r['tokens'] for r in rows.values()])
    require(groups.shape == costs.shape == raw.shape == (n, WIDTH), 'panel shape')
    require(costs.dtype.kind in 'iu' and 0 < costs.min() <= costs.max() < 2**31, 'token costs')
    require(np.isin(raw, [0, 1]).all(), 'binary grades')
    source_grade = raw.astype(bool)
    invalid = groups < 0
    arrays = dict(ids=ids, group=groups, grade=source_grade & ~invalid,
                  tokens=costs.astype(np.int32))
    stats = dict(rows=n, slots=n * WIDTH, invalid=int(invalid.sum()),
                 source_correct_invalid=int((source_grade & invalid).sum()))
    return arrays, stats


def verify_reference(path, arrays):
    with np.load(path, allow_pickle=False) as ref:
        for name, key in (('ids', 'ids'), ('group', 'group'), ('tokens', 'cost')):
            np.testing.assert_array_equal(arrays[name], ref[key])
        np.testing.assert_array_equal(arrays['grade'], ref['grade'] & (ref['group'] >= 0))


def prepare(args):
    require(digest(MANIFEST) == MANIFEST_SHA, 'manifest digest')
    specs = json.loads(MANIFEST.read_bytes())
    require(set(specs) == set(MODELS), 'generator manifest')
    out = args.out / 'mt'
    out.mkdir(parents=True, exist_ok=True)
    refs = args.cache / 'phase7' / 'fresh' if args.cache else None
    parity = refs is not None and any(refs.glob('mt-*__*__*.npz'))
    files, records, ids_by_task = {}, {}, {}
    for name, spec in specs.items():
        require(spec['license'] == 'cc-by-4.0', 'source terms')
        expected = {f'{p}/{t}/summary/none.json' for p in PROMPTS for t in TASKS}
        require(set(spec['files']) == expected | {'README.md'}, 'file selection')
        for part in spec['files']:
            src, files[f'{name}/{part}'] = source(name, spec, part, args)
            if part == 'README.md':
                text = src.read_text()
                require('license: cc-by-4.0' in text and MODELS[name] in text, 'data card')
                continue
            prompt, task, _, _ = part.split('/')
            arrays, stats = panel(src, name, prompt, task)
            ids = set(arrays['ids'].tolist())
            require(len(ids) == TASKS[task] and ids_by_task.setdefault(task, ids) == ids,
                    'inconsistent question inventories')
            dest = out / f'{name}__{prompt}__{task}.npz'
            if parity:
                verify_reference(refs / dest.name, arrays)
            with tempfile.TemporaryDirectory(dir=out) as temp:
                path = Path(temp) / dest.name
                np.savez_compressed(path, **arrays)
                with np.load(path, allow_pickle=False) as z:
                    for k, v in arrays.items():
                        np.testing.assert_array_equal(z[k], v)
                path.replace(dest)
            records[dest.name] = dict(model=name, prompt=prompt, task=task,
                                      source_file=f'{name}/{part}', sha256=digest(dest), **stats)
    require(len(records) == 42 and len(files) == 45, 'incomplete source coverage')
    totals = {k: sum(r[k] for r in records.values())
              for k in ('rows', 'slots', 'invalid', 'source_correct_invalid')}
    info = dict(source_manifest_sha256=MANIFEST_SHA, models=MODELS, files=files,
                attribution='reasoning-cues, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/',
                selection='Three OLMo 3 7B checkpoints, boxed and rlzero prompts, none arm, '
                          'all seven pinned tasks. Keep all 32 original slots per row.',
                changes='Literal answer strings encoded in first-observed order per problem. '
                        'Null answers become -1, with grade set to False. No grade adjudication.',
                cost='Source tokens for every slot. Selected summary max_tokens_used is [7168] '
                     'even though the control and chicken-all cards describe 31744 tokens.',
                dependence='Group shared IDs within task across prompts and checkpoints. '
                           'Two seeded batches of 16. No independent sampling assumption.',
                width=WIDTH, distinct_task_ids=sum(map(len, ids_by_task.values())),
                panels=records, **totals)
    (args.out / 'mt-provenance.json').write_text(json.dumps(info, indent=2) + '\n')
    print(len(records), 'panels,', len(files), 'pinned source files,', totals)
    if parity:
        print('Verified IDs, answer classes, masked grades and costs against all cached panels.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, help='Optional read-only archive root')
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--offline', action='store_true')
    prepare(parser.parse_args())
