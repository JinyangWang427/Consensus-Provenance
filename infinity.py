"""Estimate within-panel vs outside-panel agreement on INFINITY-CHAT pairwise votes.

Usage:
    python infinity.py --data /tmp/infinity-preferences.parquet --output infinity_results.json

Uses NumPy, PyArrow, and requests. If --data is missing, downloads the pinned public
file there. Scores are exact over sampling without replacement. Only the
prompt-cluster bootstrap is stochastic (10,000 replicates, seed 20261211).
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests


REVISION = "e852eba42ac23a4cfa0f8e16ae264883ae11c361"
URL = (
    "https://huggingface.co/datasets/liweijiang/infinite-chats-human-pairwise/"
    f"resolve/{REVISION}/data/train-00000-of-00001.parquet"
)
SHA256 = "4ee28c3310aae10a13bcb37e2c7fafa70a21b56ccbe3fceae5036daa76fab613"
GRADES = (-2, -1, 0, 1, 2)
DIRECTIONS = (-1, 1)
OPERATIONS = ("closest", "random")
METRICS = (
    "closest_selected_match", "closest_outside_match", "closest_gap",
    "random_selected_match", "random_outside_match", "random_gap", "gap_difference",
)


def read_data(path):
    if path.is_file():
        content = path.read_bytes()
    else:
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        content = response.content
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError(f"Data do not match pinned release at {path}")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return pq.read_table(path).to_pylist()


def sign(value):
    return (value > 0) - (value < 0)


def enumerate_panels():
    panels = list(itertools.combinations_with_replacement(GRADES, 5))
    triples = list(itertools.combinations(range(5), 3))
    # Two event masses by panel, rule and support direction. The first event
    # is two nonneutral supporters in agreement; the second also matches the third.
    weights = np.zeros((len(panels), len(OPERATIONS), len(DIRECTIONS), 2))
    panel_sign_counts = np.zeros((len(panels), len(DIRECTIONS)))
    for index, panel in enumerate(panels):
        spans = [panel[t[-1]] - panel[t[0]] for t in triples]
        min_span = min(spans)
        closest = [triple for triple, span in zip(triples, spans) if span == min_span]
        for rule, choices in enumerate((closest, triples)):
            mass = 1 / (3 * len(choices))
            for triple in choices:
                for held in triple:
                    first, second = [sign(panel[t]) for t in triple if t != held]
                    if first != second or first == 0:
                        continue
                    direction = DIRECTIONS.index(first)
                    weights[index, rule, direction, 0] += mass
                    weights[index, rule, direction, 1] += mass * (sign(panel[held]) == first)
        panel_sign_counts[index] = [sum(sign(v) == d for v in panel) for d in DIRECTIONS]
    counts = [tuple(panel.count(g) for g in GRADES) for panel in panels]
    return counts, panel_sign_counts, weights


def metrics(sums):
    within = sums[:, 1] / sums[:, 0]
    outside = sums[:, 2] / sums[:, 0]
    gaps = within - outside
    return np.array([within[0], outside[0], gaps[0], within[1], outside[1], gaps[1], gaps[0] - gaps[1]])


def estimate(records):
    templates, panel_sign_counts, weights = enumerate_panels()
    # Each question contributes jointly to the conditioning and match events.
    # Group at the prompt level before computing CIs: each prompt has 10 pairs.
    prompt_terms = defaultdict(lambda: np.zeros((len(OPERATIONS), 3)))
    sizes = Counter()
    grade_mapping = defaultdict(set)
    for row in records:
        votes = row["human_labels"]
        n = len(votes)
        if n <= 5 or len(row["human_labels_raw"]) != n or not set(votes).issubset(GRADES):
            raise ValueError("Unexpected vote count or scale")
        sizes[n] += 1
        for value, label in zip(votes, row["human_labels_raw"]):
            grade_mapping[value].add(label)
        totals = [votes.count(g) for g in GRADES]
        sign_counts = [sum(sign(v) == d for v in votes) for d in DIRECTIONS]
        # Multivariate hypergeometric mass of the five-person panel's grade counts.
        number_of_panels = math.comb(n, 5)
        mass = np.array([
            math.prod(math.comb(total, count) for total, count in zip(totals, template)) / number_of_panels
            for template in templates
        ])
        if not np.isclose(mass.sum(), 1):
            raise ArithmeticError("Panel masses do not sum to one")
        outside = (np.array(sign_counts) - panel_sign_counts) / (n - 5)
        terms = prompt_terms[row["user_query"]]
        for rule in range(len(OPERATIONS)):
            terms[rule, 0] += mass @ weights[:, rule, :, 0].sum(axis=1)
            terms[rule, 1] += mass @ weights[:, rule, :, 1].sum(axis=1)
            terms[rule, 2] += mass @ (weights[:, rule, :, 0] * outside).sum(axis=1)

    values = np.array(list(prompt_terms.values()))
    sums = values.sum(axis=0)
    stat = metrics(sums)
    if abs(stat[5]) > 1e-9:
        raise ArithmeticError("Uniform random triples failed their exchangeability control")
    rng = np.random.default_rng(20261211)
    bootstrap = np.array([
        metrics(values[rng.integers(0, len(values), size=len(values))].sum(axis=0))
        for _ in range(10_000)
    ])
    prompts = Counter(row["user_query"] for row in records)
    return {
        "dataset": URL,
        "sha256": SHA256,
        "total_pairs": len(records),
        "total_prompts": len(values),
        "prompt_cluster_sizes": dict(Counter(prompts.values())),
        "original_votes_per_pair": dict(sizes),
        "original_votes": sum(n * count for n, count in sizes.items()),
        "labels": {v: sorted(labels) for v, labels in grade_mapping.items()},
        "conditioning_rates": dict(zip(OPERATIONS, (sums / len(records))[:, 0])),
        "metrics": {
            name: {"value": float(stat[i]), "prompt_bootstrap_CI": np.quantile(bootstrap[:, i], [.025, .975]).tolist()}
            for i, name in enumerate(METRICS)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local path to the pinned public Parquet file")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file")
    args = parser.parse_args()
    if args.output.resolve() == args.data.resolve():
        parser.error("--data and --output must be different files")
    results = estimate(read_data(args.data))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
