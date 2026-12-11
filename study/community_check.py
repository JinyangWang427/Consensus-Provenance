"""Reconstruct the conditional test from raw ballots independently of the packet maker."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from community_packets import verified_shards, write_json


def hash_parts(*args):
    value = json.dumps(list(args), separators=(',', ':'), ensure_ascii=False).encode('utf8')
    return hashlib.sha256(value).hexdigest()


def collect(data):
    ballots = defaultdict(list)
    menus = {}
    topology = defaultdict(set)
    fields = ['first_turn_response_' + c for c in 'abcd']
    for path in verified_shards(data):
        for batch in pq.ParquetFile(path).iter_batches(columns=[
                'assigned_lang', 'first_turn_prompt', 'annotator_id', 'first_turn_preferred_response', *fields]):
            for r in batch.to_pylist():
                lang, prompt, worker = r['assigned_lang'], r['first_turn_prompt'], r['annotator_id']
                if not lang or not prompt or not prompt.strip() or worker is None:
                    continue
                # The alternate reconstruction works with slot indices rather than ballot strings.
                answers = [r[field] for field in fields]
                present = [x for x in answers if x and x.strip()]
                if len(set(present)) != len(present):
                    continue
                menu_key = hash_parts(lang, prompt, sorted(present))
                topology[(lang, menu_key, len(present))].add(worker)
                if len(present) != 4:
                    continue
                order = sorted(range(4), key=lambda i: hash_parts('community-focal-v1', menu_key, answers[i]))
                top = r['first_turn_preferred_response']
                position = {'response_' + c: i for i, c in enumerate('abcd')}.get(top)
                vote = order.index(position) if position in order[:2] else None
                ballots[menu_key].append((worker, vote))
                fit = int(hash_parts('community-fit-v1', lang, prompt)[:16], 16) % 5 == 0
                menus[menu_key] = (lang, prompt, fit)
    role_cache = {w: int(hash_parts('external-chat-workers-v1', str(w))[:16], 16) % 3 == 0
                  for workers in topology.values() for w in workers}
    screen = Counter()
    for (_, _, size), workers in topology.items():
        n_target = sum(role_cache[w] for w in workers)
        if len(workers) - n_target >= 5 and n_target >= 1:
            screen[str(size)] += 1
    return ballots, menus, screen, role_cache


def verify(data, seal_path, audit_path):
    seal = json.loads(seal_path.read_text())['cohorts']
    audited = json.loads(audit_path.read_text())['cohorts']
    ballots, menus, topology, reserved = collect(data)
    rows = defaultdict(lambda: defaultdict(list))
    menu_counts, pool = Counter(), defaultdict(set)
    for key, exposures in ballots.items():
        lang, prompt, fit = menus[key]
        if fit:
            continue
        frequency = Counter(w for w, _ in exposures)
        valid = [(w, v) for w, v in exposures if frequency[w] == 1]
        source = [v for w, v in valid if not reserved[w] and v is not None]
        target = [(w, v) for w, v in valid if reserved[w]]
        focal = [(w, v) for w, v in target if v is not None]
        if len(source) < 5 or not focal:
            continue
        pool[lang].update(w for w, v in focal)
        menu_counts[lang] += 1
        b = sum(source)
        a = len(source) - b
        y = sum(v for _, v in focal)
        # Enumerate majority, hidden ballot and the other four ballots directly.
        item = np.zeros(5)  # retained mass, hidden agreement, outside agreement, raw, LOO
        winner_mass = np.zeros(2)
        for k in range(6):
            ways = comb(b, k) * comb(a, 5-k)
            if not ways:
                continue
            panel = [1] * k + [0] * (5-k)
            winner = int(k >= 3)
            ordinary = np.mean([.5 if k-v == 2 else float(v == int(k-v >= 3)) for v in panel])
            support = (y if winner else len(focal)-y) / len(focal)
            for hidden in panel:
                if k-hidden == 2:
                    continue
                mass = ways / (5*comb(len(source), 5))
                item += mass * np.array([1, int(hidden == winner), support, panel.count(winner)/5, ordinary])
                winner_mass[winner] += mass
        b_min, b_max = y/len(target), (y+len(target)-len(focal))/len(target)
        endpoint_mass = [(1-q)*winner_mass[0]+q*winner_mass[1] for q in (b_min, b_max)]
        rows[lang][prompt].append(np.r_[item, min(endpoint_mass), max(endpoint_mass)])
    result = {}
    for lang, prompts in rows.items():
        observed = np.mean([np.mean(v, axis=0) for v in prompts.values()], axis=0)
        point = np.r_[observed[0], observed[1:] / observed[0]]
        names = ['coverage', 'hidden', 'observed', 'raw', 'loo', 'all_reserved_lower', 'all_reserved_upper']
        expected = [seal[lang]['coverage'], *[audited[lang]['rates'][name] for name in names[1:]]]
        discrepancy = np.max(np.abs(point - expected))
        if (discrepancy > 1e-11 or len(prompts) != seal[lang]['test_prompts']
                or menu_counts[lang] != seal[lang]['test_menus']
                or len(pool[lang]) != seal[lang]['reserved_focal_workers']):
            raise ValueError(f'Raw-data cross-check failed: {lang}')
        result[lang] = dict(zip(names, point.tolist()))
    if set(result) != set(seal):
        raise ValueError('Missing language')
    return {'topology_menus_by_option_count_with_5_plus_1': topology, 'rates': result}


def prism_screen(path):
    """Check text/rater multiplicity without using PRISM chosen flags or response scores."""
    with path.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != '55ec67a194ca59d567b57acaeab813cb30abe801e73f9e495597a77ab674d638':
            raise ValueError('Unexpected PRISM revision')
    pairs, menus = defaultdict(set), defaultdict(set)
    conversations = 0
    with path.open() as handle:
        for line in handle:
            r = json.loads(line)
            conversations += 1
            answers = sorted({m['content'] for m in r['conversation_history'] if m['turn'] == 0 and m['role'] == 'model'})
            user, prompt = r['user_id'], r['opening_prompt']
            if not prompt or not user or len(answers) < 2:
                continue
            menus[hash_parts(prompt, answers)].add(user)
            for a, b in combinations(answers, 2):
                pairs[hash_parts(prompt, a, b)].add(user)
    return {'conversations': conversations, 'distinct_exact_pairs': len(pairs),
            'maximum_reviewers_per_pair': max(map(len, pairs.values())),
            'pairs_with_six_reviewers': sum(len(v) >= 6 for v in pairs.values()),
            'menus_with_six_reviewers': sum(len(v) >= 6 for v in menus.values())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'seal', 'audit', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--prism', type=Path, help='Optional pinned conversations.jsonl for the topology screen')
    args = parser.parse_args()
    result = verify(args.data, args.seal, args.audit)
    if args.prism:
        result['prism_screen'] = prism_screen(args.prism)
    write_json(args.out, result)
