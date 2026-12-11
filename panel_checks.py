"""Reproduce the HelpSteer2 panel and calibration audits (CPU, numpy, scipy)."""

import argparse
import gzip
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

REVISION = "990b2711a36180dd19d9c94b8627844866f8982a"
BASE = f"https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/{REVISION}"
FILES = {
    "preference": ("preference/preference.jsonl.gz", "a5cd48600fb7a330cf0ccc8f59051e24e8f236907c379f42eff1ba18da55204b"),
    "ratings_train": ("train.jsonl.gz", "c0d7e91d738d42e8a08070db26c4c09a9c7631308e1f0fd380ff43d130c9f713"),
    "ratings_val": ("validation.jsonl.gz", "610eeb5289494d613c4c0f70aade2df8df0b499f3a24e76d232f74e6909d010a"),
}
REPLICATES = 3000


def load_rows(name, path):
    filename, digest = FILES[name]
    if path:
        blob = path.read_bytes()
    else:
        with urlopen(f"{BASE}/{filename}", timeout=90) as response:
            blob = response.read()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"{name} does not match the pinned release")
    return [json.loads(line) for line in gzip.decompress(blob).splitlines()]


def span(values):
    return max(values) - min(values)


@lru_cache(maxsize=None)
def held_out_comparison(raw, closest):
    """Exact event weights per prompt. Columns are mass, in-triple and reserved hits."""
    stats = np.zeros((3, 3))
    for reserved in range(5):
        other = [j for j in range(5) if j != reserved]
        triples = list(itertools.combinations(other, 3))
        if closest:
            ranges = [span([raw[j] for j in triple]) for triple in triples]
            triples = [triple for triple, width in zip(triples, ranges) if width == min(ranges)]
        weight = 1 / (5 * len(triples) * 3)
        for triple in triples:
            for inside in triple:
                supporters = [raw[j] > 0 for j in triple if j != inside]
                unanimous = supporters[0] == supporters[1]
                within_hit = float(supporters[0] == (raw[inside] > 0)) if unanimous else 0.5
                outside_hit = float(supporters[0] == (raw[reserved] > 0)) if unanimous else 0.5
                contribution = weight * np.array([1, within_hit, outside_hit])
                stats[0] += contribution
                stats[1 if unanimous else 2] += contribution
    return stats


def percentile_interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def panel_summary(examples):
    clusters = defaultdict(list)
    for prompt, raw in examples:
        clusters[prompt].append([held_out_comparison(raw, True), held_out_comparison(raw, False)])
    values = np.stack([np.sum(items, axis=0) for items in clusters.values()])
    point = values.sum(axis=0)
    rng = np.random.default_rng(20261211)
    # Resample complete prompts. All candidate leaveouts for a prompt stay together.
    boot = np.stack([values[rng.integers(len(values), size=len(values))].sum(0) for _ in range(REPLICATES)])
    result = {"rows": len(examples), "unique_prompts": len(clusters)}
    for i, method in enumerate(["closest_triple", "random_triple"]):
        result[method] = {}
        for j, group in enumerate(["all_events", "supporters_agree", "supporters_split"]):
            mass, inside, reserved = point[i, j]
            delta = (boot[:, i, j, 1] - boot[:, i, j, 2]) / boot[:, i, j, 0]
            result[method][group] = {
                "coverage": mass / point[i, 0, 0],
                "in_triple_agreement": inside / mass,
                "reserved_agreement": reserved / mass,
                "gap": (inside - reserved) / mass,
                "gap_95pct_prompt_bootstrap": percentile_interval(delta),
            }
    return result


def nll(slope, gaps, positive_share):
    logits = slope * gaps
    return np.logaddexp(0, logits) - positive_share * logits


def fit_slope(gaps, positive_share):
    return float(minimize_scalar(lambda b: nll(b, gaps, positive_share).mean(),
                                 method="bounded", bounds=(0, 12)).x)


def calibration_summary(examples, report_controls=False):
    # Columns are split, helpfulness difference, retained fraction, full fraction.
    arr = np.asarray(examples)
    tr_gap, tr_sel, tr_full = arr[arr[:, 0] == 0, 1:].T
    gap, selected, full = arr[arr[:, 0] == 1, 1:].T
    slopes = {"selected": fit_slope(tr_gap, tr_sel), "full": fit_slope(tr_gap, tr_full)}
    rng = np.random.default_rng(18712)
    result = {"fit_rows": len(tr_gap), "test_rows": len(gap), "slopes": slopes}
    for label_name, labels in [("selected", selected), ("full", full)]:
        a = nll(slopes["selected"], gap, labels)
        b = nll(slopes["full"], gap, labels)
        delta = a - b
        # One row per prompt in the matched test set. Fitted slopes are held fixed.
        resampled = [delta[rng.integers(len(delta), size=len(delta))].mean() for _ in range(REPLICATES)]
        result[f"{label_name}_test_target"] = {
            "selected_fit_nll": a.mean(), "full_fit_nll": b.mean(),
            "selected_minus_full": delta.mean(),
            "delta_95pct_test_prompt_bootstrap": percentile_interval(resampled),
        }
    if report_controls:
        refit_rng = np.random.default_rng(20261211)
        refit_deltas = {"selected": [], "full": []}
        for _ in range(2000):
            it = refit_rng.integers(len(tr_gap), size=len(tr_gap))
            ih = refit_rng.integers(len(gap), size=len(gap))
            bs = fit_slope(tr_gap[it], tr_sel[it])
            bf = fit_slope(tr_gap[it], tr_full[it])
            for name, labels in [("selected", selected), ("full", full)]:
                delta = nll(bs, gap[ih], labels[ih]) - nll(bf, gap[ih], labels[ih])
                refit_deltas[name].append(delta.mean())
        for name, deltas in refit_deltas.items():
            result[f"{name}_test_target"]["delta_95pct_refit_and_test_bootstrap"] = percentile_interval(deltas)
        successes = np.rint(tr_full * 5).astype(int)
        # Hypergeometric draws select a size-three subset without replacement.
        control_slopes = [fit_slope(tr_gap, rng.hypergeometric(successes, 5 - successes, 3) / 3)
                          for _ in range(200)]
        result["random_3_of_5_fit_slope_percentiles_025_500_975"] = np.quantile(control_slopes, [0.025, 0.5, 0.975]).tolist()
        result["exploratory_accept_if_confidence_at_least_080"] = {}
        for fit, slope in slopes.items():
            keep = expit(slope * abs(gap)) >= 0.8
            full_hits = np.where(gap > 0, full, 1 - full)[keep]
            selected_hits = np.where(gap > 0, selected, 1 - selected)[keep]
            resampled = [full_hits[rng.integers(len(full_hits), size=len(full_hits))].mean() for _ in range(REPLICATES)]
            result["exploratory_accept_if_confidence_at_least_080"][fit] = {
                "accepted": int(keep.sum()), "coverage": keep.mean(),
                "selected_vote_agreement": selected_hits.mean(), "full_vote_agreement": full_hits.mean(),
                "full_vote_agreement_95pct_test_prompt_bootstrap": percentile_interval(resampled),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in FILES:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, help=f"Local {FILES[name][0]} (default: pinned official download)")
    parser.add_argument("--output", type=Path, help="JSON output file (default: stdout)")
    args = parser.parse_args()
    ratings = {}
    for name in ["ratings_train", "ratings_val"]:
        for row in load_rows(name, getattr(args, name)):
            key = (row["prompt"], row["response"])
            if key in ratings and ratings[key] != row["helpfulness"]:
                raise ValueError("Conflicting pointwise ratings for one prompt and response")
            ratings[key] = row["helpfulness"]

    rows = load_rows("preference", args.preference)
    five_all, five_with_triple = [], []
    cohorts = defaultdict(list)
    fractions = defaultdict(list)
    seen_test = set()
    panels = Counter()
    symmetric_weak_votes = Counter()
    for row in rows:
        prompt = row["prompt"]
        raw = tuple(sorted(v["strength"] for v in row["all_preferences_unprocessed"]))
        kept = tuple(sorted(v["strength"] for v in row["three_most_similar_preferences"]))
        panels[len(raw), len(kept)] += 1
        if any(v not in (-3, -2, -1, 1, 2, 3) for v in raw + kept):
            raise ValueError("Unexpected label")
        if len(raw) == 5:
            five_all.append((prompt, raw))
            if len(kept) == 3:
                five_with_triple.append((prompt, raw))
        if len(kept) != 3 or len(raw) not in (3, 4, 5):
            continue
        if kept not in set(itertools.combinations(raw, 3)) or span(kept) != min(map(span, itertools.combinations(raw, 3))):
            raise ValueError("Released triple violates assumed minimum-range selection")
        full = np.mean(np.asarray(raw) > 0)
        selected = np.mean(np.asarray(kept) > 0)
        fractions[len(raw)].append((selected, full))
        if raw == (-1, -1, 1, 1):
            result_key = f"response2_votes_among_retained={sum(x > 0 for x in kept)},published_strength={row['preference_strength']}"
            symmetric_weak_votes[result_key] += 1
        a = ratings.get((prompt, row["response_1"]))
        b = ratings.get((prompt, row["response_2"]))
        if a is None or b is None:
            continue
        split = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8], "big") % 2
        if split == 1:
            if prompt in seen_test:
                raise ValueError("Test bootstrap assumes one matched test row per prompt")
            seen_test.add(prompt)
        values = (split, b - a, selected, full)
        cohorts[str(len(raw))].append(values)
        cohorts["all"].append(values)
    differences = {}
    for n, pairs in fractions.items():
        k, r = np.asarray(pairs).T
        differences[str(n)] = {"rows": len(k), "mean_absolute_fraction_shift": np.abs(k - r).mean(),
                               "strict_majority_reversals": int(np.sum((k - 0.5) * (r - 0.5) < 0))}
    results = {
        "source_revision": REVISION,
        "inputs": {name: {"url": f"{BASE}/{path}", "sha256": digest} for name, (path, digest) in FILES.items()},
        "preference_rows": len(rows),
        "raw_and_retained_counts": {f"{n}_to_{k}": v for (n, k), v in sorted(panels.items())},
        "raw_vs_retained_votes": differences,
        "observed_raw_minus1_minus1_plus1_plus1_with_retained_triple": dict(symmetric_weak_votes),
        "comparison_definition": "Reserve one valid rater of five, pick a triple from the other four, then let two of this triple predict the third and the initially reserved rater. Average all choices and break equal span ties uniformly; tied supporters receive half credit.",
        "heldout_five_with_published_triple": panel_summary(five_with_triple),
        "heldout_all_five_valid_raters": panel_summary(five_all),
        "calibration_definition": "Probability of a positive vote is sigmoid(slope times response2-minus-response1 separately collected helpfulness). Fit Bernoulli NLL on one hash half of prompts. Paired bootstrap resamples test prompts only.",
        "calibration_by_raw_panel_size_among_released_triples": {name: calibration_summary(group, name == "5") for name, group in cohorts.items()},
    }
    output = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
