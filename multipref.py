"""Check how simulated consensus trimming changes calibration of released GPT-4 votes.

python multipref.py --human /path/to/human.parquet --gpt4 /path/to/gpt4.parquet --output multipref_results.json
Inputs are the pinned MultiPref files in SOURCES. Requires NumPy and PyArrow.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


REVISION = "12910233a0238a997ebe425656e9dfed7b0ff031"
BASE_URL = f"https://huggingface.co/datasets/allenai/multipref/resolve/{REVISION}"
SOURCES = {
    "human": {
        "url": f"{BASE_URL}/data/train-00000-of-00001.parquet",
        "sha256": "14dfd204e4e25e426a49904e738e1edd5269bc5fcd5fc3b2b9344864c3569d87",
    },
    "gpt4": {
        "url": f"{BASE_URL}/gpt4_overall_binarized/train-00000-of-00001.parquet",
        "sha256": "ac88d93bff37b9a59b89c1c45702375f762f2d8b7a03f60bb8aea1ad7322e221",
    },
}
GRADES = {
    "A-is-clearly-better": -2, "A-is-slightly-better": -1, "Tie": 0,
    "B-is-slightly-better": 1, "B-is-clearly-better": 2,
}
TRIPLES = np.array(list(combinations(range(4), 3)))
TARGETS = ("closest_three", "all_four")
SEED = 18712
REPLICATES = 10000


def verified_table(path, source, columns):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SOURCES[source]["sha256"]:
            raise ValueError(f"{path} does not match {SOURCES[source]['url']}")
    return pq.read_table(path, columns=columns).to_pylist()


def prompt_totals(human_path, gpt4_path):
    judge_rows = verified_table(gpt4_path, "gpt4", ["comparison_id", "chosen", "tie_is_common"])
    judgments = {row["comparison_id"]: row for row in judge_rows}
    if len(judgments) != len(judge_rows):
        raise ValueError("Comparison IDs in the GPT-4 release must be unique")
    human_rows = verified_table(human_path, "human", [
        "comparison_id", "prompt_id", "completion_a", "completion_b",
        "normal_worker_annotations", "expert_worker_annotations",
    ])
    counts = Counter(human_rows=len(human_rows), gpt4_rows=len(judge_rows))
    groups = [defaultdict(lambda: np.zeros(3)) for _ in range(2)]
    for row in human_rows:
        grades = np.array([GRADES[a["overall_pref"]] for a in
                           row["normal_worker_annotations"] + row["expert_worker_annotations"]])
        if len(grades) != 4:
            counts["excluded_other_rater_count"] += 1
            continue
        judge = judgments[row["comparison_id"]]
        if judge["tie_is_common"]:
            counts["excluded_gpt4_tie"] += 1
            continue
        chosen = judge["chosen"][-1]["content"]
        picks_a, picks_b = chosen == row["completion_a"], chosen == row["completion_b"]
        if picks_a == picks_b:
            counts["excluded_ambiguous_response_match"] += 1
            continue
        match = (1 + (1 if picks_b else -1) * np.sign(grades)) / 2
        ranges = np.ptp(grades[TRIPLES], axis=1)
        closest = TRIPLES[ranges == ranges.min()]
        prompt = row["prompt_id"]
        split = int.from_bytes(sha256(prompt.encode()).digest()[:8], "big") % 2
        groups[split][prompt] += [1, match[closest].mean(), match.mean()]
        counts["retained_pairs"] += 1
    return dict(counts), [np.stack(list(g.values())) for g in groups]


def risk(mean_match, confidence):
    return -mean_match * np.log(confidence) - (1 - mean_match) * np.log1p(-confidence)


def analyze(groups):
    train, test = groups
    n_train, n_test = (int(g[:, 0].sum()) for g in groups)
    confidence = train[:, 1:].sum(0) / n_train
    test_match = test[:, 1:].sum(0) / n_test
    # Rows are evaluation targets, columns are the targets used to fit confidence.
    losses = risk(test_match[:, None], confidence[None, :])
    fixed_deltas, refit_deltas = [], []
    rng = np.random.default_rng(SEED)
    for first in range(0, REPLICATES, 100):
        size = min(100, REPLICATES - first)
        cal = train[rng.integers(len(train), size=(size, len(train)))].sum(axis=1)
        ev = test[rng.integers(len(test), size=(size, len(test)))].sum(axis=1)
        cal_rates = cal[:, 1:] / cal[:, :1]
        ev_rates = ev[:, 1:] / ev[:, :1]
        fixed_deltas.append(risk(ev_rates, confidence[0]) - risk(ev_rates, confidence[1]))
        refit_deltas.append(risk(ev_rates, cal_rates[:, :1]) - risk(ev_rates, cal_rates[:, 1:]))
    fixed = np.concatenate(fixed_deltas)
    refit = np.concatenate(refit_deltas)
    fixed_ci = np.quantile(fixed, [0.025, 0.975], axis=0).T
    refit_ci = np.quantile(refit, [0.025, 0.975], axis=0).T
    delta = losses[:, 0] - losses[:, 1]
    return {
        "calibration": {"pairs": n_train, "prompts": len(train),
                        "fitted_confidence": dict(zip(TARGETS, confidence))},
        "test": {"pairs": n_test, "prompts": len(test),
                 "mean_agreement": dict(zip(TARGETS, test_match))},
        "test_nll": {
            target: {
                "by_calibration_target": dict(zip(TARGETS, losses[i])),
                "closest_fit_minus_all_fit": delta[i],
                "ci95_test_prompts_only": fixed_ci[i].tolist(),
                "ci95_refit_and_test_prompts": refit_ci[i].tolist(),
            } for i, target in enumerate(TARGETS)
        },
        "change_in_nll_contrast_from_closest_to_all": {
            "estimate": delta[1] - delta[0],
            "ci95_test_prompts_only": np.quantile(fixed[:, 1] - fixed[:, 0], [0.025, 0.975]).tolist(),
            "ci95_refit_and_test_prompts": np.quantile(refit[:, 1] - refit[:, 0], [0.025, 0.975]).tolist(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", required=True, type=Path)
    parser.add_argument("--gpt4", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    counts, groups = prompt_totals(args.human, args.gpt4)
    result = {
        "revision": REVISION, "sources": SOURCES, "counts": counts,
        "method": {
            "judge": "Released gpt-4-turbo-2024-04-09 binary winner, excluding marked ties and nonunique completion matches.",
            "targets": "Four overall human votes. Simulated closest-three uses minimum ordinal range, uniform over tied triples. A human tie gives half credit.",
            "fit": "One constant probability that the released winner agrees with a human. Estimated separately from each target on calibration prompts.",
            "split": "First 8 bytes of SHA-256 of UTF-8 prompt_id, big-endian modulo 2: 0 calibration, 1 test.",
            "loss": "Pair-weighted mean binary cross-entropy in nats, against individual votes with half credit for a tie.",
            "ci": "Paired percentile bootstrap over whole prompts. Refit intervals independently resample both disjoint splits. Rows stay pair-weighted.",
            "bootstrap_replicates": REPLICATES, "bootstrap_seed": SEED,
        },
        **analyze(groups),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
