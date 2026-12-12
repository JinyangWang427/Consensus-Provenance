"""Post hoc sensitivity to byte-identical comments in Wikipedia Talk Labels.

Only the published TSV comment field is compared. No text, per-comment digest,
revision identifier or worker identifier is written to the output.
"""
import argparse
import csv
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np

from wiki_forecast import FOLD, TWO, fit_beta, predictors, source, stats
from wiki_prepare import COMMENTS, FILES, sha


def field_index(public, rows):
    """Validate the raw field boundaries with a second, text-mode TSV reader."""
    path = public / COMMENTS
    if sha(path) != FILES[COMMENTS][1]:
        raise ValueError("Unexpected comment archive digest")
    wanted = {r["item"]: (r["sample"], r["split"]) for r in rows}
    texts, seen = {}, set()
    with path.open("rb") as raw, path.open("r", encoding="utf-8", newline="") as decoded:
        tsv = csv.reader(decoded, delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
        header = ["rev_id", "comment", "year", "logged_in", "ns", "sample", "split"]
        if next(tsv) != header or next(raw).rstrip(b"\r\n") != "\t".join(header).encode():
            raise ValueError("Unexpected TSV header")
        for line, cells in zip_longest(raw, tsv):
            if line is None or cells is None or len(cells) != 7:
                raise ValueError("Inconsistent TSV record boundaries")
            fields = line.rstrip(b"\r\n").split(b"\t")
            if fields != [s.encode("utf-8") for s in cells]:
                raise ValueError("Inconsistent TSV field boundaries")
            key = cells[0]
            if key in seen or not key.isdecimal() or not fields[1]:
                raise ValueError("Invalid revision or comment")
            seen.add(key)
            if key in wanted:
                if tuple(cells[-2:]) != wanted[key]:
                    raise ValueError("Metadata disagrees with source split")
                texts[key] = fields[1]
    if set(texts) != set(wanted) or len(wanted) != len(rows):
        raise ValueError("Incomplete or repeated source records")
    return texts, len(seen)


def plan(train, test):
    """Fit the baseline and predict before opening the reserved vote file."""
    alpha = fit_beta(stats(train))
    p = stats(test)
    margins = (p @ FOLD).mean(0)
    coverage = float(margins @ TWO)
    hidden = margins * TWO / coverage
    fitted = hidden @ predictors(alpha)["fitted_beta"]
    wins = np.column_stack([p[:, :3] @ TWO, p[:, 3:] @ TWO[::-1]])
    np.testing.assert_allclose(wins.sum(1).mean(), coverage, rtol=0, atol=1e-12)
    info = dict(train=len(train), test=len(test), coverage=coverage,
                beta_alpha=alpha, predicted=hidden.tolist(), beta_predicted=fitted.tolist())
    return test, wins, info


def evaluate(test, wins, info, held):
    # Each reserved voter pair is sampled uniformly without replacement.
    n, y = np.array([(len(held[r["item"]]), sum(held[r["item"]].values()))
                     for r in test], dtype=np.int64).T
    np.testing.assert_array_equal(n, [r["held_n"] for r in test])
    x = n-y
    negative_winner = np.column_stack([x*(x-1), 2*x*y, y*(y-1)]) / (n*(n-1))[:, None]
    joint = wins[:, :1]*negative_winner + wins[:, 1:]*negative_winner[:, ::-1]
    observed = joint.mean(0) / info["coverage"]
    np.testing.assert_allclose(observed.sum(), 1., rtol=0, atol=1e-12)
    def tv(key):
        return float(np.abs(observed-info[key]).sum()/2)
    return dict(info, observed=observed.tolist(), tv=tv("predicted"),
                beta_tv=tv("beta_predicted"))


def run(public, data):
    path = data / "source.jsonl"
    counts = json.loads((data/"counts.json").read_text())
    if sha(path) != counts["source_sha256"]:
        raise ValueError("Unexpected source file")
    rows = source(path)
    texts, total = field_index(public, rows)
    if total != counts["total_comments"]:
        raise ValueError("Unexpected TSV row count")
    train, test = ([r for r in rows if r["split"] == split] for split in ("train", "test"))
    a, b = (Counter(texts[r["item"]] for r in part) for part in (train, test))
    cross = a.keys() & b.keys()
    all_counts = a+b
    def keep(part, predicate):
        return [r for r in part if predicate(texts[r["item"]])]
    plans = {"original": plan(train, test)}
    for name, predicate in [
        ("drop_cross_split", lambda text: text not in cross),
        ("drop_all_repeated", lambda text: all_counts[text] == 1),
    ]:
        plans[name] = plan(keep(train, predicate), keep(test, predicate))
    held = json.loads((data/"reserved.json").read_text())
    if set(held) != {r["item"] for r in test}:
        raise ValueError("Mismatched reserved roster")
    if any(any(value not in (0, 1) for value in ballot.values()) for ballot in held.values()):
        raise ValueError("Nonbinary reserved ballot")
    return {
        "scope": "Post hoc, eligible train and test revisions only. Compare original comment "
                 "field bytes without normalization. The cross-split check drops all occurrences "
                 "of any text shared by train and test. The strict check drops all occurrences "
                 "of every repeated text in the combined eligible sample. Refit the symmetric "
                 "beta prior on remaining training-source votes in each analysis.",
        "units": "Coverage, probabilities and TV use the unit interval. Point estimates only.",
        "order": "Zero, one, two reserved opponents of the original majority.",
        "policy": TWO.tolist(),
        "verified_tsv_rows": total,
        "unique_train_texts": len(a), "unique_test_texts": len(b),
        "shared_texts": len(cross), "train_revisions_shared": sum(a[k] for k in cross),
        "test_revisions_shared": sum(b[k] for k in cross),
        "analyses": {k: evaluate(*value, held) for k, value in plans.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "data", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    report = run(args.public, args.data)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for label, result in report["analyses"].items():
        print(label, result["train"], result["test"], result["coverage"],
              result["tv"], result["beta_tv"])
