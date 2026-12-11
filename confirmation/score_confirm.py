"""Score prespecified panels with a frozen Qwen judge in both response orders."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_judge import digest, helpsteer_examples, score
from multipref import GRADES, verified_table

ALPACA_SHA256 = "e75b70d6176cf50f8d9898065541445050e164ebce3704e6d7becf99e39ed704"
MODELS = {
    "7B": "Qwen/Qwen2.5-7B-Instruct",
    "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
}


def targets(votes):
    all_triples = list(itertools.combinations(votes, 3))
    min_width = min(max(t) - min(t) for t in all_triples)
    retained = [t for t in all_triples if max(t) - min(t) == min_width]
    def fraction(v):
        return sum((1 + np.sign(grade)) / 2 for grade in v) / len(v)
    return float(fraction(votes)), float(np.mean([fraction(t) for t in retained]))


def row_from_panel(prompt, first, second, votes):
    raw, retained = targets(votes)
    return dict(id=digest("\0".join((prompt, first, second))), group=digest(prompt),
                prompt=prompt, response_1=first, response_2=second,
                votes=votes, raw=raw, retained=retained)


def alpaca_rows(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ALPACA_SHA256:
        raise ValueError("Unexpected AlpacaFarm data revision")
    panels = defaultdict(dict)
    for row in json.loads(path.read_text()):
        a, b = row["output_1"], row["output_2"]
        if a == b:
            continue
        key = (row["instruction"], *sorted((a, b)))
        winner = {1: a, 2: b}[row["preference"]]
        rater = row["annotator_index"]
        if rater in panels[key]:
            raise ValueError("Repeated rater on an exact answer pair")
        panels[key][rater] = 1 if winner == key[2] else -1
    return [row_from_panel(*key, list(votes.values()))
            for key, votes in sorted(panels.items()) if len(votes) == 4]


def multipref_rows(path):
    fields = ["comparison_id", "text", "completion_a", "completion_b",
              "normal_worker_annotations", "expert_worker_annotations"]
    by_prompt = defaultdict(list)
    for row in verified_table(path, "human", fields):
        by_prompt[row["text"]].append(row)
    samples = []
    for prompt in sorted(by_prompt, key=digest)[:2400]:
        row = min(by_prompt[prompt], key=lambda r: r["comparison_id"])
        votes = [GRADES[r["overall_pref"]] for r in
                 row["normal_worker_annotations"] + row["expert_worker_annotations"]]
        if len(votes) == 4 and row["completion_a"] != row["completion_b"]:
            samples.append(row_from_panel(prompt, row["completion_a"], row["completion_b"], votes))
    return samples


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--source", choices=["alpaca", "multipref", "helpsteer"], required=True)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--size", choices=MODELS, required=True)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if not args.model.is_dir() or args.output.exists():
        p.error("Provide an existing snapshot and an unused output path")
    readers = {"alpaca":alpaca_rows, "multipref":multipref_rows, "helpsteer":helpsteer_examples}
    rows = list(readers[args.source](args.data))
    before = time.monotonic()
    margins = score(rows, args.model, "qwen")
    duration = time.monotonic() - before
    with gzip.open(args.output, "xt", encoding="utf-8") as f:
        for r in rows:
            if r["id"] not in margins:
                continue
            observation = {k:r[k] for k in ("id", "group", "raw", "retained")}
            observation.update(dataset=args.source, model=MODELS[args.size], margin=margins[r["id"]])
            f.write(json.dumps(observation)+"\n")
    print(json.dumps(dict(source=args.source, model=MODELS[args.size], eligible=len(rows),
                          scored=len(margins),seconds=duration,peak_GiB=torch.cuda.max_memory_allocated()/2**30)))


if __name__ == "__main__":
    main()
