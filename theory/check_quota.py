"""Exact finite-panel checks independent of the empirical quota estimator."""

from fractions import Fraction as Q
from itertools import combinations, product
import json
from math import comb


def cases(total, size):
    for yes in combinations(range(total), size):
        yield set(yes)


def main():
    release = [Q(1, 3), Q(1, 3), Q(1), Q(1), Q(1), Q(1)]
    positive = [(1, 2), (2, 1), (3, 0), (2, 2), (3, 1), (3, 2)]
    group_grades = [
        [Q(-1), Q(0), Q(1), Q(2, 3), Q(1), Q(1)],
        [Q(1), Q(-1, 2), Q(0), Q(1), Q(1, 2), Q(1)],
    ]
    checked = 0
    for target_group, grades in enumerate(group_grades):
        size = [3, 2]
        size[target_group] += 1
        for true_yes in product(*(range(n + 1) for n in size)):
            forecast = observed = Q(0)
            for ballots_a, ballots_b in product(*(cases(n, c) for n, c in zip(size, true_yes))):
                ballots = [ballots_a, ballots_b]
                votes = [len(people & set(range(n))) for people, n in zip(ballots, (3, 2))]
                majority = sum(votes) >= 3
                oriented = tuple(votes) if majority else (3 - votes[0], 2 - votes[1])
                i = positive.index(oriented)
                target = (size[target_group] - 1) in ballots[target_group]
                forecast += release[i] * grades[i]
                observed += release[i] * int(majority == target)
            assert forecast == observed, (target_group, true_yes, forecast, observed)
            checked += 1

    # The three-voter identity in a 2+1 panel, with a new ballot in the one-seat group.
    checked_three = 0
    for yes_a, yes_b in product(range(3), repeat=2):
        forecast = observed = 0
        for first, second in product(cases(2, yes_a), cases(2, yes_b)):
            if len(first) == 1:
                continue
            label = len(first) == 2
            forecast += label == (0 in second)
            observed += label == (1 in second)
        assert forecast == observed
        checked_three += 1

    # Rules keeping all wide majorities have e=d=f=1. The degree constraints
    # e=3b, d=a+2b, and f+c=2e determine every remaining probability.
    a, b, c, d, e, f = release
    assert e == 3 * b and d == a + 2 * b and f + c == 2 * e
    by_margin = [Q(1, 5)] * 3 + [Q(3, 5)] * 2 + [Q(1)]
    a, b, c, d, e, f = by_margin
    assert e == 3 * b and d == a + 2 * b and f + c == 2 * e

    # Check coverage against the polynomial formula on interior exact-rational points.
    checked_coverage = 0
    for p, q in product((Q(i, 18) for i in range(19)), repeat=2):
        full = Q(0)
        for i, j in product(range(4), range(3)):
            k = (i, j) if i + j >= 3 else (3 - i, 2 - j)
            full += release[positive.index(k)] * comb(3, i) * comb(2, j) * p**i * (1-p)**(3-i) * q**j * (1-q)**(2-j)
        assert full == 1 - 2*p*(1-p)*(p + 2*(1-p)*q - q*q)
        assert full >= Q(5, 8)
        checked_coverage += 1
    print(json.dumps({
        "five_voter_exact_group_total_cases": checked,
        "three_voter_exact_group_total_cases": checked_three,
        "coverage_identity_grid_points": checked_coverage,
        "old_rule_counterexample": {
            "group_yes_probabilities": [1, 0], "target_weights": [0.6, 0.4],
            "pooled_forecast": 0, "actual_agreement": 0.6,
        },
    }, indent=2))


if __name__ == "__main__":
    main()
