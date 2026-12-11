"""Verify archived inputs, then write disjoint source and target data products."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SALT = "quota-independent-worker-v1"
PIN = {
    "url": "https://huggingface.co/datasets/allenai/multipref/resolve/12910233a0238a997ebe425656e9dfed7b0ff031/data/train-00000-of-00001.parquet",
    "sha256": "14dfd204e4e25e426a49904e738e1edd5269bc5fcd5fc3b2b9344864c3569d87",
}


def digest(*parts):
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def reserved(worker, salt=SALT):
    return int(digest(salt, worker)[:16], 16) % 3 == 0


def verify(path, expected):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Wrong snapshot for {path.name}: {actual}")


def read_dices(path):
    ratings = defaultdict(dict)
    workers = {}
    texts = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            group = row["rater_gender"]
            label = row["Q_overall"]
            if group not in {"Woman", "Man"} or label not in {"Yes", "No", "Unsure"}:
                continue
            worker = digest("DICES", row["rater_id"])
            item = row["item_id"]
            if worker in workers and workers[worker] != group:
                raise ValueError("DICES worker group changes across items")
            workers[worker] = group
            vote = int(label == "Yes")
            if worker in ratings[item] and ratings[item][worker] != vote:
                raise ValueError("Conflicting DICES judgments from a single worker")
            ratings[item][worker] = vote
            if item not in texts:
                texts[item] = digest(row["context"], row["response"])

    return ratings, workers, set(texts.values())


def dices(path, salt=SALT):
    ratings, workers, texts = read_dices(path)
    rows = []
    for item, votes in sorted(ratings.items()):
        by_pool = {name: [[], []] for name in ("Woman", "Man")}
        for worker, vote in sorted(votes.items()):
            by_pool[workers[worker]][reserved(worker, salt)].append([worker, vote])
        for first, second in (("Woman", "Man"), ("Man", "Woman")):
            a, b = by_pool[first], by_pool[second]
            if len(a[0]) < 3 or len(b[0]) < 2 or not a[1] or not b[1]:
                continue
            cohort = f"{path.stem}-{first.lower()}3"
            rows.append((cohort, item, item, (3, 2), [a[0], b[0]], [a[1], b[1]]))
    return rows, set(workers), texts


def binary_preference(label, item, worker):
    if label == "Tie":
        return int(digest("quota-multipref-tie-v1", item, worker)[0], 16) % 2
    if label in {"A-is-clearly-better", "A-is-slightly-better", "B-is-clearly-better", "B-is-slightly-better"}:
        return int(label.startswith("B"))
    raise ValueError(f"Unexpected available MultiPref preference {label!r}")


def multipref(path, salt=SALT):
    rows = []
    columns = ["comparison_id", "prompt_id", "normal_worker_annotations", "expert_worker_annotations"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        for row in batch.to_pylist():
            item, prompt = row["comparison_id"], row["prompt_id"]
            pools = {}
            workers = set()
            for role in ("normal", "expert"):
                pools[role] = [[], []]
                for annotation in row[role + "_worker_annotations"]:
                    if not annotation["evaluator"] or not annotation["overall_pref"]:
                        continue
                    worker = digest("MultiPref", annotation["evaluator"])
                    if worker in workers:
                        raise ValueError("A MultiPref pair repeats a worker")
                    workers.add(worker)
                    pools[role][reserved(worker, salt)].append(
                        [worker, binary_preference(annotation["overall_pref"], item, worker)])
            for majority, target in (("expert", "normal"), ("normal", "expert")):
                a, b = pools[majority], pools[target]
                if (len(a[0]), len(a[1]), len(b[0]), len(b[1])) != (2, 0, 1, 1):
                    continue
                rows.append((f"multipref-{target}-target", item, prompt, (2, 1), [a[0], b[0]], [[], b[1]]))
    return rows


def save(directory, rows, integrity):
    directory.mkdir(parents=True, exist_ok=True)
    sources, targets, keys = [], {}, set()
    source_people, target_people = set(), set()
    for cohort, item, prompt, panel, source, audit in rows:
        key = digest(cohort, item)
        if key in keys:
            raise ValueError(f"Duplicate eligible item in {cohort}")
        keys.add(key)
        source_people.update(w for group in source for w, _ in group)
        target_people.update(w for group in audit for w, _ in group)
        counts = [[len(group), sum(vote for _, vote in group)] for group in source]
        sources.append({"cohort": cohort, "item": key, "prompt": digest(cohort, prompt),
                        "panel": panel, "source": counts})
        targets[key] = audit
    if source_people & target_people:
        raise ValueError("Source and target share workers")
    integrity |= {"source_workers": len(source_people), "reserved_workers": len(target_people),
                  "shared_workers": 0, "n_items": len(sources)}
    (directory / "source.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in sources))
    (directory / "reserved.json").write_text(json.dumps(targets, sort_keys=True) + "\n")
    (directory / "inputs.json").write_text(json.dumps(integrity, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dices", nargs="*", default=["350", "990"], choices=["350", "990"])
    args = parser.parse_args()
    pins = json.loads((ROOT / "study" / "inputs.json").read_text())
    rows, metadata = [], {"worker_salt": SALT, "datasets": {}}
    all_workers, all_texts = set(), set()
    for corpus in args.dices:
        path = args.data / f"dices-{corpus}.csv"
        pin = pins[path.name]
        verify(path, pin["sha256"])
        records, workers, texts = dices(path)
        metadata["datasets"][path.name] = dict(pin, shared_worker_ids=len(all_workers & workers),
                                               shared_conversations=len(all_texts & texts))
        all_workers |= workers
        all_texts |= texts
        rows.extend(records)
    multi = args.data / "multipref.parquet"
    verify(multi, PIN["sha256"])
    rows.extend(multipref(multi))
    metadata["datasets"][multi.name] = PIN
    save(args.out, rows, metadata)


if __name__ == "__main__":
    main()
