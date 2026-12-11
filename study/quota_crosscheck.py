"""Recompute the archived quota estimates without using the sealed forecaster."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from prepare_quota import PIN, ROOT, SALT, read_dices, reserved, verify
from quota_worker_splits import evaluate, vote_arrays


def multipref_checks(path):
    fields = ["comparison_id", "prompt_id", "normal_worker_annotations", "expert_worker_annotations"]
    records = defaultdict(lambda: defaultdict(list))
    for row in pq.read_table(path, columns=fields).to_pylist():
        groups = {}
        for role in ("expert", "normal"):
            rows = []
            for ballot in row[role + "_worker_annotations"]:
                name, choice = ballot["evaluator"], ballot["overall_pref"]
                if not name or not choice:
                    continue
                worker = hashlib.sha256(("MultiPref\0" + name).encode()).hexdigest()
                audit = int(hashlib.sha256((SALT + "\0" + worker).encode()).hexdigest()[:16], 16) % 3 == 0
                if choice == "Tie":
                    key = "quota-multipref-tie-v1\0" + row["comparison_id"] + "\0" + worker
                    choice = "B" if hashlib.sha256(key.encode()).digest()[0] & 16 else "A"
                rows.append((audit, choice.startswith("B")))
            groups[role] = sorted(rows)
        for target, alternate in (("expert", "normal"), ("normal", "expert")):
            a, b = groups[alternate], groups[target]
            if [flag for flag, _ in a] != [False, False] or [flag for flag, _ in b] != [False, True]:
                continue
            accept = a[0][1] == a[1][1]
            candidate = a[0][1]
            records[target][row["prompt_id"]].append([
                accept, accept and candidate == b[0][1], accept and candidate == b[1][1]])
    return {
        f"multipref-{target}-target": (sum(map(len, prompts.values())),
            *np.mean([np.mean(rows, axis=0) for rows in prompts.values()], axis=0))
        for target, prompts in records.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads((ROOT / "study" / "inputs.json").read_text())
    audits = json.loads(args.audit.read_text())["cohorts"]
    out = {}
    for corpus in ("dices-350", "dices-990"):
        filename = corpus + ".csv"
        verify(args.data / filename, pins[filename]["sha256"])
        records, workers, _ = read_dices(args.data / filename)
        people, presence, votes = vote_arrays(records, workers)
        women = np.array([workers[worker] == "Woman" for worker in people])
        held = np.array([reserved(worker) for worker in people])
        for prefix, first in (("woman3", women), ("man3", ~women)):
            cohort = f"{corpus}-{prefix}"
            count, coverage, error, pooled_error = evaluate(presence, votes, first, ~first, held)
            out[cohort] = {"n_items": int(count), "coverage": coverage,
                           "error": error, "pooled_error": pooled_error}
    multi = args.data / "multipref.parquet"
    verify(multi, PIN["sha256"])
    for cohort, (count, coverage, prediction, observation) in multipref_checks(multi).items():
        out[cohort] = {"n_items": count, "coverage": coverage,
                       "forecast": prediction / coverage, "observed": observation / coverage}
    if out.keys() != audits.keys():
        raise ValueError("Independent estimate has different cohorts")
    for cohort, check in out.items():
        expected = audits[cohort]["rules"]["quota"] | {"n_items": audits[cohort]["n_items"]}
        np.testing.assert_allclose(list(check.values()), [expected[k] for k in check], rtol=0, atol=1e-12)
    args.out.write_text(json.dumps({"matched_to_absolute_tolerance": 1e-12, "cohorts": out},
                                   indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
