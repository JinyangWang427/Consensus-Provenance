"""Cross-check score.py stopping decisions against two pinned upstream modules.

After building the local NPZ banks, run from the repository root:

    python3 -B maj/check_upstream.py --out results/maj/upstream.json
    python3 -B maj/check_upstream.py --cache ../exp_idea4_gp_condorcet/data \
        --offline --out results/maj/upstream.json

The first command fetches missing source files only. The second can use a local
copy. Both verify source bytes before execution. Dependencies match asc_data.py.
We compare the prefix stopping criteria, charged slots and observed exit grades.
The fixed K score intentionally averages all leading classes and their grades,
independently of the tie convention of either upstream answer-selection tool.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np

if __package__:
    from . import asc_data
    from .score import run, trigger
else:
    import asc_data
    from score import run, trigger


ROOT = Path(__file__).resolve().parents[1]
F2R = 'Bar-A-94/F2R'
REV = '74c9bfb8a5b9126e6c28f1879cd1cf8bade5d9cc'
PATH = 'src/f2r/decide.py'
DIGEST = '54cc01b8bbe17c433532c4f5b0a046609916aec7c53a2570155929348433fd75'
LEVELS = (80, 85, 90, 95, 99)
SOURCES = ('qwen', 'llama', 'hard', 'gsm', 'asc-codex', 'asc-vicuna')
SEED, SAMPLE = 903541, 128


def require(condition, *detail):
    if not condition:
        raise AssertionError(detail)


def load_modules(args):
    src = SimpleNamespace(out=args.data, cache=args.cache, offline=args.offline)
    # Populates adaptive_consistency from the four verified files.
    asc_data.singleton_grader(src)
    asc = sys.modules['adaptive_consistency']
    url = f'https://raw.githubusercontent.com/{F2R}/{REV}/{PATH}'
    raw = asc_data.get(src, 'upstream/f2r/'+PATH, url, DIGEST).read_bytes()
    require(sha256(raw).hexdigest() == DIGEST, 'unexpected F2R source')
    f2r = ModuleType('f2r_decide')
    exec(compile(raw, PATH, 'exec'), f2r.__dict__)
    return asc, f2r


def load(args):
    asc, f2r = load_modules(args)
    rules = {'asc'+str(level): asc.AC(max_gens=1000,
             stop_criteria=asc.BetaStoppingCriteria(conf_thresh=level/100)) for level in LEVELS}
    rules['f2r'] = f2r.f2r
    return rules


def pairs(rules):
    counts = Counter()
    positives = Counter()
    for a in range(1, 41):
        for b in range(min(a, 40-a)+1):
            votes = ['A']*a + ['B']*b
            for rule, oracle in rules.items():
                if rule == 'f2r':
                    # Append a nonanswer to distinguish a repeat exactly at
                    # the last valid slot from the no-repeat fallback.
                    leader, t = oracle(votes+[None])
                    expected = t <= len(votes)
                else:
                    out = oracle.should_stop(votes, return_dict=True)
                    require(0 <= out['prob'] <= 1+1e-12, 'ASC integration error', a, b)
                    expected, leader = bool(out['stop']), out['most_common']
                require(expected == trigger(rule, a, b), 'trigger mismatch', rule, a, b)
                require(not expected or leader == 'A', 'winner mismatch', rule, a, b)
                counts[rule] += 1
                positives[rule] += int(expected)
    return dict(feasible_pairs_per_rule=dict(counts), positive=dict(positives),
                comparisons=sum(counts.values()))


def official(keys, rule, oracle):
    """An early answer must be reached strictly before the final billed slot."""
    k = len(keys)
    if rule == 'f2r':
        letter, n = oracle(keys)
        return (letter if n < k else None), n
    valid = []
    for n, label in enumerate(keys[:-1], 1):
        if label is None:
            continue
        valid.append(label)
        decision = oracle.should_stop(valid, return_dict=True)
        if decision['stop']:
            return decision['most_common'], n
    return None, k


def full(keys, grades):
    freq = Counter(a for a in keys if a is not None)
    if not freq:
        return 0., False
    leaders = [a for a in freq if freq[a] == max(freq.values())]
    means = [Fraction(sum(y for a, y in zip(keys, grades) if a == label), freq[label])
             for label in leaders]
    return float(sum(means)/len(means)), len(leaders) > 1


def verify_stream(rows, rule, oracle, rng):
    k = len(rows)
    keys = [str(x) if x >= 0 else None for x, _, _ in rows]
    grades = [int(y) for _, y, _ in rows]
    winner, t = official(keys, rule, oracle)
    # Verify the identity of the leader in addition to its binary grade.
    expected_t = k
    counts = Counter()
    for j, x in enumerate(keys[:-1], 1):
        if x is None:
            continue
        counts[x] += 1
        top = counts.most_common(2)
        a = top[0][1]
        b = top[1][1] if len(top) > 1 else 0
        if a > b and trigger(rule, a, b):
            require(winner == top[0][0], 'early answer mismatch', rule, keys)
            expected_t = j
            break
    require(t == expected_t, 'stop time mismatch', rule, keys, t, expected_t)
    target, tied = full(keys, grades)
    if winner is not None:
        target = grades[keys.index(winner)]
    paid = []

    def read():
        require(len(paid) < t, 'extra paid slot', rule, keys)
        paid.append(rows[len(paid)])
        return paid[-1]

    value, calls, cost, early = run(k, rule, read, rng, audit=0., method='raw')
    require(calls == t == len(paid), 'callback count', rule, keys)
    require(cost == sum(x[2] for x in paid), 'billed cost', rule)
    require(value == target and early == (winner is not None), 'score mismatch', rule, keys)
    return int(early), int(not early and tied)


def streams(rules, data):
    rng = np.random.default_rng(SEED)
    audit_rng = np.random.default_rng(SEED+1)
    sources = {}
    for slug in SOURCES:
        k = 40 if slug.startswith('asc-') else 32
        path = data/(slug+'.npz')
        with np.load(path, allow_pickle=False) as z:
            groups, grades, costs = (z[key][:, :k] for key in ('group', 'grade', 'tokens'))
        require(groups.shape == grades.shape == costs.shape == (len(groups), k), 'shape', slug)
        ids = rng.choice(len(groups), size=SAMPLE, replace=False)
        hits, ties, n_invalid = Counter(), Counter(), 0
        for i in ids:
            order = rng.permutation(k)
            rows = list(zip(groups[i, order].tolist(), grades[i, order].tolist(), costs[i, order].tolist()))
            n_invalid += int((groups[i] < 0).sum())
            for rule, oracle in rules.items():
                hit, tie = verify_stream(rows, rule, oracle, audit_rng)
                hits[rule] += hit
                ties[rule] += tie
        sources[slug] = dict(K=k, sampled_rows=len(ids), source_sha256=sha256(path.read_bytes()).hexdigest(),
                             invalid_slots=n_invalid, early_by_rule=dict(hits), terminal_ties_by_rule=dict(ties))
    return sources


def check(args):
    rules = load(args)
    pair_check = pairs(rules)
    samples = streams(rules, args.data)
    # Targeted examples cover all-invalid, first crossover at K or at the last
    # valid slot followed by abstentions, a tie and conflicting class grades.
    sentinel = (-1, 0, 4)
    a, b, c = (1, 1, 5), (2, 0, 7), (1, 0, 11)
    probes = [(sentinel,)*7, (a, b, b, c), (a, b, c, sentinel), (a, c, c, b, sentinel, a, b)]
    for n in range(2, 8):
        probes.extend([(a,)*n, (c,)+(a,)*(n-1)+(sentinel,)])
    rng = np.random.default_rng(SEED+2)
    for rows in probes:
        for rule, oracle in rules.items():
            verify_stream(rows, rule, oracle, rng)
    return dict(
        scope='Upstream stopping and early choice on already parsed classes. Exclude nonanswers '
              'from voting, bill every position. A hit at K is a completion. Early scores use the '
              'first representative. Complete scores average tied classes and all within-class '
              'grades, replacing upstream answer-selection defaults.',
        asc=dict(repository=asc_data.REPO, revision=asc_data.REV, sha256=asc_data.UPSTREAM,
                 calls='AC.should_stop with BetaStoppingCriteria on valid answers'),
        f2r=dict(repository=F2R, revision=REV, sha256={PATH: DIGEST},
                 calls='decide.f2r with None for nonanswers'),
        pairs=pair_check, seed=SEED, sources=samples,
        archive_stream_comparisons=SAMPLE*len(SOURCES)*len(rules),
        synthetic_stream_comparisons=len(probes)*len(rules), mismatches=0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--data', type=Path, default=ROOT/'data'/'maj')
    p.add_argument('--out', type=Path, default=ROOT/'results'/'maj'/'upstream.json')
    args = p.parse_args()
    report = check(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n')
    print('Verified', report['pairs']['comparisons'], 'pair comparisons,',
          report['archive_stream_comparisons'], 'archive stream comparisons and',
          report['synthetic_stream_comparisons'], 'synthetic stream comparisons.')
