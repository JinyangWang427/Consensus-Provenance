"""Build local audit arrays from the authors' AdaptiveConsistency outputs.

    python3 -m pip install 'tqdm==4.67.3'  # in addition to requirements.txt
    python3 -B maj/asc_data.py
    python3 -B maj/asc_data.py --cache ../exp_idea4_gp_condorcet/data --offline

The first invocation downloads a pinned archive and four pinned Python files.
A local cache can supply the same bytes. Source files are checked before use.
No private code or service is needed. Local derived arrays and text stay under
ignored data/. See asc-provenance.json for hashes and counts by source file.

Each answer is parsed and scored with upstream scripts/eval_outputs.py::main
on a singleton, so no plurality or stopping choice is imported. The synthetic
tokens array counts calls, including parse failures. It is *not* a token count.
ids are clustering keys (task and normalized input), deliberately nonunique.
Input canonicalization follows exp_idea4_gp_condorcet eval/public6.py at
7e91ce0. The script does not import that repository.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType
from unicodedata import normalize
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


OUT = Path(__file__).resolve().parents[1] / 'data' / 'maj'
REPO = 'Pranjal2041/AdaptiveConsistency'
REV = '899ab565ebc561c8c16a2217b98224031f1ff1c0'
URL = ('https://drive.usercontent.google.com/download?'
       'id=11ripw7-E5T8a2TZUiD5vbC7QuR_qfZOA&export=download&authuser=0&confirm=t')
SHA = '7885732e81c638f3d0aaa5f74da3282c822f082182b8266ebf2e775f8f581f01'
UPSTREAM = {
    'adaptive_consistency/stopping_criterias.py': '18fbcf3c5657cbc3cfbb53bd5f8b721690e5b5f3fb943edeb30111df7bb19680',
    'adaptive_consistency/main.py': '8a8e3ef5faa47f95f6e87085e08838d0ebb8cc82e18ec21014c416c056ea8620',
    'adaptive_consistency/__init__.py': '114ea41aac2bec864f90d884d664012a09a1e0c1a41178abd4f9ed02d44e001d',
    'scripts/eval_outputs.py': '9454a6afc8926965e1f6efa2d9d4f47be2a30c1262804871aadc0625bca66f92',
}
MEMBER = re.compile(r'adaptive_consistency_outputs/(code-davinci-002|vicuna-13b)/([a-z_]+)/\2_seed([123])\.jsonl')
MODELS = {'code-davinci-002': 'codex', 'vicuna-13b': 'vicuna'}
CAP = 40


def require(ok, why):
    if not ok:
        raise ValueError(why)


def get(args, key, url, digest, limit=100000):
    dest = args.out / 'raw' / 'phase6' / key
    for path in ([args.cache / 'phase6' / key] if args.cache else []) + [dest]:
        if path.is_file():
            require(path.stat().st_size <= limit and sha256(path.read_bytes()).hexdigest() == digest,
                    f'Bad cached file {path}')
            return path
    if args.offline:
        raise FileNotFoundError(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        partial = Path(temp) / 'retrieved'
        with urlopen(url, timeout=180) as src, partial.open('wb') as dst:
            while block := src.read(1 << 20):
                dst.write(block)
                require(dst.tell() <= limit, f'Oversized download {key}')
        require(sha256(partial.read_bytes()).hexdigest() == digest, f'Bad download {key}')
        partial.replace(dest)
    return dest


def singleton_grader(args):
    """Execute only the verified upstream bytes. Retain its exact parser and grader."""
    base = f'https://raw.githubusercontent.com/{REPO}/{REV}/'
    code = {}
    for path, digest in UPSTREAM.items():
        data = get(args, 'upstream/asc/' + path, base + path, digest).read_bytes()
        require(sha256(data).hexdigest() == digest, 'Unexpected upstream source')
        code[path] = compile(data, path, 'exec')
    name = 'adaptive_consistency'
    require(name not in sys.modules, 'Run this script in a fresh Python process')
    package = sys.modules[name] = ModuleType(name)
    package.__path__ = []
    for path, source in code.items():
        if path.endswith('__init__.py'):
            mod = package
            mod.__package__ = name
        else:
            module_name = path[:-3].replace('/', '.')
            mod = sys.modules[module_name] = ModuleType(module_name)
            mod.__package__ = module_name.rpartition('.')[0]
        exec(source, mod.__dict__)
    evaluator = sys.modules['scripts.eval_outputs']
    evaluator.tqdm = lambda stream, **kwargs: stream  # omit one progress bar per answer

    class Recorder:
        def __init__(self):
            self.ac = package.AC(max_gens=1000, stop_criteria=package.stop_criteria_dict['always_false']())

        def should_stop(self, answers, return_dict):
            result = self.ac.should_stop(answers, return_dict=return_dict)
            self.key = result['most_common']
            return result

    record = Recorder()

    @lru_cache(maxsize=65536, typed=True)
    def grade(answer, target, strings):
        record.key = None
        row = dict(answers=[answer], scores=[0], target=target)
        good, n, calls = evaluator.main([row], record, max_gens=1, eval_as_str=strings)
        require(n == calls == 1 and good in (0, 1), 'Unexpected singleton result')
        if record.key is None:
            require(not good, 'Unparsed answer graded correct')
        return record.key, bool(good)

    def parse(raw, target, strings):
        # A few numeric outputs contain JSON arrays or objects. Bypass caching,
        # letting the upstream float parser handle them like any other answer.
        reader = grade.__wrapped__ if isinstance(raw, (dict, list)) else grade
        key, good = reader(raw, target, strings)
        if not strings and key is not None and math.isnan(key):
            # The evaluator casts every slot independently. Avoid reusing the
            # same NaN object across numeric string votes in a Counter.
            return float(raw), good
        return key, good

    return parse


def cluster_id(row, task):
    raw = row.get('input', row.get('inputs'))
    require(isinstance(raw, str), 'Expected text prompt')
    if task == 'strategy_qa':
        raw = re.sub(r'^\s*Q:\s*(.*?)\s*\nAnswer:\s*$', r'\1', raw, flags=re.S)
    text = ' '.join(normalize('NFC', raw).split())
    require(bool(text), 'Empty prompt')
    return task + ':' + sha256(text.encode()).hexdigest()


def build(args):
    args.out.mkdir(parents=True, exist_ok=True)
    archive = get(args, 'asc/outputs.zip', URL, SHA, limit=71840143)
    parse = singleton_grader(args)
    meta = dict(repository=f'https://github.com/{REPO}/tree/{REV}', upstream_sha256=UPSTREAM,
                archive_url=URL, archive_sha256=SHA, cap=CAP, inventory=[], outputs={},
                cost='One per call. tokens is a placeholder. No length or latency inference.',
                selection='All rows with >=40 calls, first 40 positions, repeated prompts retained.',
                clustering='Task and SHA-256 of NFC whitespace-collapsed prompt. Remove StrategyQA Q wrapper.',
                parser='Official singleton grading. -1 means an invalid billed call. No task-level scoring.')
    rows = defaultdict(list)
    inventory = Counter()
    with ZipFile(archive) as bundle:
        members = sorted(x.filename for x in bundle.infolist() if not x.is_dir())
        require(len(members) == len(set(members)) == 76, 'Unexpected number of source files')
        for name in members:
            match = MEMBER.fullmatch(name)
            require(match, f'Unknown source {name}')
            model, task, seed = match.groups()
            strings = not any(s in name for s in ('gsm', 'asdiv', 'svamp'))
            source = sha256()
            sizes = Counter()
            with bundle.open(name) as stream:
                for line in stream:
                    source.update(line)
                    row = json.loads(line)
                    length = len(row['answers'])
                    require(length == len(row['scores']) == len(row['generation']), 'Row length mismatch')
                    sizes[length] += 1
                    if length < CAP:
                        continue
                    groups = np.full(CAP, -1, dtype=np.int16)
                    grades = np.zeros(CAP, dtype=bool)
                    by_key = {}
                    for j, raw in enumerate(row['answers'][:CAP]):
                        key, grades[j] = parse(raw, row['target'], strings)
                        if key is not None:
                            groups[j] = by_key.setdefault(key, len(by_key))
                    rows[model].append((cluster_id(row, task), groups, grades, task, int(seed)))
            inventory.update(sizes)
            meta['inventory'].append(dict(member=name, sha256=source.hexdigest(), lengths=dict(sizes)))
    require(inventory == {1: 281, 40: 45165, 64: 4745}, 'Unexpected source lengths')
    for model, slug in MODELS.items():
        ids, groups, grades, tasks, seeds = zip(*rows[model])
        group = np.stack(groups)
        grade = np.stack(grades)
        dest = args.out / f'asc-{slug}.npz'
        np.savez_compressed(dest, ids=ids, group=group, grade=grade,
                            tokens=np.ones(group.shape, dtype=np.int32),
                            task=tasks, seed=np.asarray(seeds, dtype=np.int16))
        info = dict(model=model, rows=len(ids), clusters=len(set(ids)), tasks=sorted(set(tasks)),
                    invalid_calls=int((group < 0).sum()), sha256=sha256(dest.read_bytes()).hexdigest())
        meta['outputs'][dest.name] = info
        print(dest.name, info)
    meta['clusters_across_models'] = len({x[0] for records in rows.values() for x in records})
    (args.out / 'asc-provenance.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--offline', action='store_true', help='Never download missing files.')
    build(p.parse_args())
