"""Build reproducible blinded packets and audit their dispatch to distinct people."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results" / "prospective_manifest.json"
SEED = "helpsteer-worker-packets-v1"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def locked_inputs(admin_path, tasks_path):
    seal = json.loads(MANIFEST.read_text())
    for path, key in [(admin_path, "admin"), (tasks_path, "tasks")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != seal[key + "_sha256"]:
            raise ValueError(f"{key} differs from the frozen prospective manifest")
    admin = json.loads(admin_path.read_text())
    tasks = [json.loads(line) for line in tasks_path.read_text().splitlines()]
    return admin, {r["task_id"]: r for r in tasks}


def permute(values, namespace):
    return sorted(values, key=lambda v: digest(f"{SEED}/{namespace}/{v}"))


def make_packets(admin):
    # Six disjoint distances on a circle of 60 avoid reusing any worker dyad.
    seats = permute([f"packet-{i:02}" for i in range(1, 61)], "seats")
    shifts = permute([1, *permute(range(2, 30), "distances")[:5]], "rounds")
    packets = {seat: [] for seat in sorted(seats)}
    for h in (3, 4, 5):
        items = permute([k for k, r in admin.items() if r["count"] == h], f"items-{h}")
        if len(items) != 2 * len(seats):
            raise ValueError("Each stratum must contain exactly 120 items")
        for i, item in enumerate(items):
            rank = digest("blind-population-v1" + item)
            task_ids = [digest("task-v1" + rank + str(order))[:22] for order in (0, 1)]
            if set(task_ids) != set(admin[item]["assignments"]):
                raise ValueError("Mirror identifiers differ from the frozen sampling protocol")
            round_id, position = divmod(i, len(seats))
            shift = shifts[(h - 3) * 2 + round_id]
            packets[seats[position]].append(task_ids[0])
            packets[seats[(position + shift) % len(seats)]].append(task_ids[1])
    return {seat: permute(ts, seat) for seat, ts in packets.items()}


def export_packets(admin, tasks, out):
    packets = make_packets(admin)
    task_ids = [t for ids in packets.values() for t in ids]
    if len(set(task_ids)) != len(task_ids) or set(task_ids) != set(tasks):
        raise ValueError("Packets must be a partition of the frozen task IDs")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "release"
        public = staged / "participant"
        public.mkdir(parents=True)
        for seat, ids in packets.items():
            rows = [tasks[t] for t in ids]
            if any(set(r) != {"task_id", "prompt", "answer_A", "answer_B"} for r in rows):
                raise ValueError("Unexpected participant-facing field")
            (public / (seat + ".jsonl")).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        (staged / "assignment.json").write_text(json.dumps(packets, indent=2) + "\n")
        os.rename(staged, out)
    return packets


def read_roster(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["packet", "worker"]:
            raise ValueError("Roster CSV requires packet,worker in that order")
        return list(reader)


def dispatch_audit(admin, packets, roster, backfills, judgments):
    """Validate a full enrollment ledger, including missing and skipped exposures."""
    lookup = {t: item for item, r in admin.items() for t in r["assignments"]}
    first = {}
    current = {}
    exposure = defaultdict(set)
    primary_workers = set()
    seats = set()
    answers = {}

    def expose(task, worker):
        if not isinstance(worker, str) or not worker.strip() or worker.strip() != worker:
            raise ValueError("Invalid pseudonymous worker ID")
        item = lookup[task]
        if item in exposure[worker] or len(exposure[worker]) >= 12:
            raise ValueError("Repeated prompt or more than 12 tasks offered to worker")
        exposure[worker].add(item)
        current[task] = worker

    for record in roster:
        seat, worker = record["packet"], record["worker"]
        if seat not in packets or seat in seats or worker in primary_workers:
            raise ValueError("A primary packet and its real worker must be unique")
        seats.add(seat)
        primary_workers.add(worker)
        for task in packets[seat]:
            expose(task, worker)
            first[task] = worker
    if seats != set(packets):
        raise ValueError("Final enrollment ledger must account for all 60 primary packets")
    for r in judgments:
        key = r["task_id"], r["worker"]
        if key in answers or r["choice"] not in ("A", "B", "Skip"):
            raise ValueError("Duplicate response or invalid choice")
        answers[key] = r["choice"]
    offered = set(first.items())
    for r in backfills:
        task, worker, previous = r["task_id"], r["worker"], r["prior_worker"]
        if task not in current or current[task] != previous or worker in primary_workers:
            raise ValueError("Backfill must follow the current assignee and use a reserve worker")
        old = answers.get((task, previous))
        if (r["reason"], old) not in (("skip", "Skip"), ("no_return", None)):
            raise ValueError("Backfill reason inconsistent with original response")
        expose(task, worker)
        offered.add((task, worker))
    if answers.keys() - offered:
        raise ValueError("Response by a worker outside the exposure ledger")
    first_choices = {t: answers.get((t, w)) for t, w in first.items()}
    return first_choices, {
        "primary_packets": len(seats),
        "distinct_people_offered_tasks": len(exposure),
        "reserve_people": len(set(exposure) - primary_workers),
        "offer_count_histogram": dict(sorted(Counter(map(len, exposure.values())).items())),
        "backfill_reasons": dict(Counter(r["reason"] for r in backfills)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--admin", type=Path, required=True)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    admin, tasks = locked_inputs(args.admin, args.tasks)
    packets = export_packets(admin, tasks, args.out)
    print(f"{len(packets)} blinded packets, {sum(map(len, packets.values()))} assignments")
