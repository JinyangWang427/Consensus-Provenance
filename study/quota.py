"""Forecast retained-panel endorsement and test it on globally reserved people."""

import argparse
from collections import defaultdict
from itertools import product
import json
from math import comb
from pathlib import Path

import numpy as np

from prepare_quota import digest


FIELDS = ("coverage", "forecast", "pooled", "raw", "positive")
RULES = ("quota", "pooled_release")
WEIGHTS = {(3, 2): (0.6, 0.4), (2, 1): (0.0, 1.0)}
DRAWS = 3000


def hypergeometric_counts(total, yes, draws):
    denominator = comb(total, draws)
    for k in range(max(0, draws - (total - yes)), min(yes, draws) + 1):
        yield k, comb(yes, k) * comb(total - yes, draws - k) / denominator


def score_row(row):
    panel = tuple(row["panel"])
    ballots = [list(hypergeometric_counts(*values, n)) for values, n in zip(row["source"], panel)]
    result = {rule: np.zeros(len(FIELDS)) for rule in RULES}
    total = sum(panel)
    for (i, wi), (j, wj) in product(*ballots):
        winner = i + j > total / 2
        minority = min(i + j, total - i - j)
        pooled = (total - minority) / total if minority < total // 2 else 0.0
        if panel == (3, 2):
            opposed = (i, j) in {(3, 0), (0, 2)}
            keep = 1.0 if minority < 2 or opposed else 1 / 3
            estimate = 0.6 if opposed else (-0.2 if minority == 2 else pooled)
        else:
            keep = float(i != 1)
            estimate = float(bool(j) == winner)
        raw = 1 - minority / total
        result["quota"] += wi * wj * keep * np.array([1, estimate, pooled, raw, winner])
        old_keep = 1.0 if minority < total // 2 else (total // 2) / total
        result["pooled_release"] += wi * wj * old_keep * np.array([1, pooled, pooled, raw, winner])
    return {k: v.tolist() for k, v in result.items()}


def read_source(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    allowed_keys = {"cohort", "item", "prompt", "panel", "source"}
    if any(set(row) != allowed_keys for row in rows):
        raise ValueError("Expected source-only summaries")
    return rows


def by_cohort(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["cohort"]].append(row)
    return groups


def panel_arrays(records, rule):
    prompts = sorted({row["prompt"] for row in records})
    index = {prompt: k for k, prompt in enumerate(prompts)}
    clusters = np.array([index[row["prompt"]] for row in records])
    item_weights = 1 / np.bincount(clusters)[clusters]
    rows = np.array([row["scores"][rule] for row in records])
    return clusters, item_weights, rows


def summarize_panels(totals, n_prompts):
    coverage, forecast, pooled, raw, _ = totals
    return {"coverage": coverage / n_prompts, **{name: value / coverage for name, value in
            zip(FIELDS[1:4], (forecast, pooled, raw))}}


def calculate(source):
    rows = read_source(source)
    return [{key: row[key] for key in ("item", "prompt", "cohort", "panel")} | {
        "scores": score_row(row)} for row in rows]


def seal_record(source, rows):
    out = {"source_sha256": digest(source.read_text()), "n_items": len(rows), "cohorts": {}}
    for cohort, records in sorted(by_cohort(rows).items()):
        results = {}
        for rule in RULES:
            clusters, item_weights, array = panel_arrays(records, rule)
            results[rule] = summarize_panels(item_weights @ array, len(set(clusters)))
        out["cohorts"][cohort] = {"n_items": len(records), "n_prompts": len(set(clusters)), "rules": results}
    return out


def audit_targets(records, archived):
    panel = tuple(records[0]["panel"])
    positive = np.zeros(len(records))
    groups = []
    for group, weight in enumerate(WEIGHTS[panel]):
        if not weight:
            continue
        worker_set = sorted({worker for record in records for worker, _ in archived[record["item"]][group]})
        worker_ids = {worker: n for n, worker in enumerate(worker_set)}
        votes = np.zeros((len(records), len(worker_ids)))
        mask = np.zeros_like(votes)
        for k, row in enumerate(records):
            for worker, value in archived[row["item"]][group]:
                j = worker_ids[worker]
                votes[k, j] = value
                mask[k, j] = 1.0
        if np.any(mask.sum(axis=1) == 0):
            raise ValueError("Target roster does not cover an eligible group")
        positive += weight * (votes.sum(axis=1) / mask.sum(axis=1))
        groups.append((weight, votes, mask))
    return positive, groups


def error_columns(totals, observed_mass):
    coverage = totals[..., 0]
    observed = observed_mass / coverage
    estimates = totals[..., 1:4] / coverage[..., None]
    differences = estimates - observed[..., None]
    return np.column_stack((observed, differences, np.abs(differences[:, 1:]) - np.abs(differences[:, :1])))


def intervals(values):
    names = ("observed", "error", "pooled_error", "raw_error", "gain_vs_pooled", "gain_vs_raw")
    return dict(zip(names, np.quantile(values, (0.025, 0.975), axis=0).T.tolist()))


def evaluate_cohort(records, archived, draws=DRAWS):
    rng = np.random.default_rng(911037)
    positive, target_groups = audit_targets(records, archived)
    clusters, weights, _ = panel_arrays(records, "quota")
    n = clusters.max() + 1
    cluster_draws = rng.multinomial(n, np.full(n, 1/n), size=draws)
    row_weights = cluster_draws[:, clusters] * weights
    if tuple(records[0]["panel"]) == (3, 2):
        reweighted_positive = np.zeros_like(row_weights)
        for weight, votes, mask in target_groups:
            rater_weights = rng.exponential(size=(draws, votes.shape[1]))
            reweighted_positive += weight * ((rater_weights @ votes.T) / (rater_weights @ mask.T))
        crossed_weights = row_weights
    else:
        _, _, mask = target_groups[0]
        worker_assignment = mask.argmax(axis=1)
        draw = rng.exponential(size=(draws, mask.shape[1]))
        crossed_weights = row_weights * draw[:, worker_assignment]
        reweighted_positive = positive

    out = {}
    for rule in RULES:
        _, _, rows = panel_arrays(records, rule)
        chosen = rows[:, -1]
        other = rows[:, 0] - chosen
        observed_mass = positive * chosen + (1 - positive) * other
        totals = weights @ rows
        point = error_columns(totals[None, :], np.array([weights @ observed_mass]))[0]
        conditional = error_columns(row_weights @ rows, row_weights @ observed_mass)
        crossed_mass = (crossed_weights * (reweighted_positive * chosen + (1 - reweighted_positive) * other)).sum(axis=1)
        crossed = error_columns(crossed_weights @ rows, crossed_mass)
        out[rule] = summarize_panels(totals, n) | {"observed": point[0], "error": point[1],
                    "pooled_error": point[2], "raw_error": point[3], "gain_vs_pooled": point[4],
                    "gain_vs_raw": point[5], "prompt_interval": intervals(conditional),
                    "crossed_interval": intervals(crossed)}
    return {"n_items": len(records), "n_prompts": int(n),
            "target_workers": [mask.shape[1] for _, _, mask in target_groups], "rules": out}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["seal", "audit"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reserved", type=Path)
    parser.add_argument("--sealed", type=Path)
    args = parser.parse_args()
    rows = calculate(args.source)
    seal = seal_record(args.source, rows)
    if args.mode == "seal":
        write(args.out, seal)
        return
    if args.reserved is None or args.sealed is None:
        parser.error("audit needs both --reserved and --sealed")
    if seal != json.loads(args.sealed.read_text()):
        raise ValueError("Source forecasts do not match the sealed artifact")
    archive = json.loads(args.reserved.read_text())
    if {row["item"] for row in rows} != set(archive):
        raise ValueError("Reserved ballots have different eligible cases")
    cohorts = {name: evaluate_cohort(group, archive) for name, group in sorted(by_cohort(rows).items())}
    write(args.out, {"cohorts": cohorts, "source_sha256": seal["source_sha256"],
                    "sealed_sha256": digest(args.sealed.read_text()), "bootstrap_draws": DRAWS})


if __name__ == "__main__":
    main()
