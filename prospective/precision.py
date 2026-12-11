"""Planning calculations using the frozen forecasts and exposure graph, without judgments."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

from fieldwork import locked_inputs, make_packets


def release_forecast(admin):
    mass=sum(r['weight'] for r in admin.values())
    accept={5:1.,4:1.,3:.4}
    acc_mass=sum(r['weight']*accept[r['count']] for r in admin.values())
    good_mass=sum(r['weight']*{5:1.,4:.8,3:0.}[r['count']] for r in admin.values())
    return {'coverage':acc_mass/mass,'forecast':good_mass/acc_mass}


def precision(admin, packets):
    groups = defaultdict(list)
    for item, record in admin.items():
        groups[record["count"]].append(item)
    total = sum(r["weight"] for r in admin.values())
    worker_for = {t: w for w, tasks in packets.items() for t in tasks}
    item_terms, worker_terms = defaultdict(list), defaultdict(list)
    signal = independent_var = independent_bound = mean_f = 0.0
    missing = {}
    for h, items in sorted(groups.items()):
        for item in items:
            r = admin[item]
            f, q = (r["forecasts"][m] for m in ("CoVal_count", "CoVal_constant"))
            task_weight = r["weight"] / (2 * total)
            b = task_weight * (f - q)
            for task in r["assignments"]:
                item_terms[item].append(b)
                worker_terms[worker_for[task]].append(b)
                independent_bound += b * b
                independent_var += 4 * b * b * f * (1 - f)
                signal += task_weight * (f - q) ** 2
                mean_f += task_weight * f
            missing[h] = 2 * abs(b)

    def shared_bound(groups):
        return sum(2 * abs(i * j) for terms in groups.values() for i, j in combinations(terms, 2))

    item_extra, worker_extra = shared_bound(item_terms), shared_bound(worker_terms)
    z = NormalDist()
    threshold = z.inv_cdf(.975)
    standardized = signal / sqrt(independent_var)
    return {
        "scope": "Design only. Full balanced initial allocation, fixed cases, binary votes; no human outcomes.",
        "mean_matched_constant": mean_f,
        "designed_release_on_selected_frame": release_forecast(admin),
        "ideal_independent_exact_transport": {
            "expected_gain": signal, "se": sqrt(independent_var),
            "normal_approx_two_sided_5pct_power": z.cdf(-threshold-standardized)+z.cdf(standardized-threshold),
        },
        "worst_case_se_bounds": {
            "independent_ballots": sqrt(independent_bound),
            "arbitrary_within_prompt": sqrt(independent_bound + item_extra),
            "arbitrary_within_prompt_or_worker": sqrt(independent_bound + item_extra + worker_extra),
        },
        "original_assignment_gain_interval_width_per_unobserved_ballot": missing,
        "three_entire_balanced_packets_unobserved_width": 12 * sum(missing.values()),
        "36_unknowns_in_3_to_2_stratum_width": 36 * missing[3],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("admin", "tasks", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    admin, _ = locked_inputs(args.admin, args.tasks)
    args.out.write_text(json.dumps(precision(admin, make_packets(admin)), indent=2) + "\n")
