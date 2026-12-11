"""Assess sensitivity to the globally withheld DICES rater panel."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import comb

from prepare_quota import ROOT, read_dices, reserved, verify


def vote_arrays(ratings, workers):
    people = sorted(workers)
    index = {worker: k for k, worker in enumerate(people)}
    presence = np.zeros((len(ratings), len(people)), dtype=np.int16)
    yes = np.zeros_like(presence)
    for r, panel in enumerate(ratings.values()):
        for worker, vote in panel.items():
            presence[r, index[worker]] = 1
            yes[r, index[worker]] = vote
    return people, presence, yes


def construct(no, yes, size, count):
    no = no.astype(np.float64)
    yes = yes.astype(np.float64)
    return comb(yes, count) * comb(no, size - count) / comb(no + yes, size)


def evaluate(presence, yes, group_a, group_b, holdout):
    groups = (group_a, group_b)
    src = [(presence @ (group & ~holdout), yes @ (group & ~holdout)) for group in groups]
    dst = [(presence @ (group & holdout), yes @ (group & holdout)) for group in groups]
    eligible = (src[0][0] >= 3) & (src[1][0] >= 2) & (dst[0][0] > 0) & (dst[1][0] > 0)
    target = sum(weight * group[1][eligible] / group[0][eligible] for weight, group in zip((0.6, 0.4), dst))
    count = eligible.sum()
    if count == 0:
        raise ValueError("No comparisons in an archival sensitivity partition")
    a, b = [(total[eligible] - y[eligible], y[eligible]) for total, y in src]
    coverage = forecast = observed = pooled = 0.0
    for i, j in product(range(4), range(3)):
        majority = i + j > 2
        margin = min(i + j, 5 - i - j)
        opposed = (i, j) in {(3, 0), (0, 2)}
        kept = 1 if margin < 2 or opposed else 1 / 3
        old_grade = (5 - margin) / 5 if margin < 2 else 0
        grade = 0.6 if opposed else (-0.2 if margin == 2 else old_grade)
        mass = kept * construct(*a, 3, i) * construct(*b, 2, j)
        coverage += mass.sum()
        observed += mass @ (target if majority else 1 - target)
        forecast += grade * mass.sum()
        pooled += old_grade * mass.sum()
    return np.array([count, coverage / count, (forecast - observed) / coverage, (pooled - observed) / coverage])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads((ROOT / "study" / "inputs.json").read_text())
    result = {}
    for name in ("dices-350.csv", "dices-990.csv"):
        verify(args.data / name, pins[name]["sha256"])
        ratings, workers, _ = read_dices(args.data / name)
        people, presence, votes = vote_arrays(ratings, workers)
        women = np.array([workers[worker] == "Woman" for worker in people])
        for prefix, first in (("woman3", women), ("man3", ~women)):
            draws = []
            for k in range(200):
                holdout = np.array([reserved(worker, f"quota-dices-repartition:{k}") for worker in people])
                draws.append(evaluate(presence, votes, first, ~first, holdout))
            raw = np.array(draws)
            fields = ("eligible_items", "coverage", "signed_error", "pooled_signed_error")
            result[f"{Path(name).stem}-{prefix}"] = {
                "n_splits": len(raw), "mean": dict(zip(fields, raw.mean(axis=0).tolist())),
                "central_95_percent": dict(zip(fields, np.quantile(raw, [0.025, 0.975], axis=0).T.tolist())),
                "outside_3_points": float(np.mean(np.abs(raw[:, 2]) > .03)),
            }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
