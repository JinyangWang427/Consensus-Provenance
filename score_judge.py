"""Reproduce one frozen judge on one pinned dataset with local model weights.

Example:
    python score_judge.py --dataset infinity --data /tmp/pairs.parquet \
        --judge deberta --model-dir /path/to/reward-model-deberta-v3-base \
        --output /tmp/deberta_infinity.jsonl.gz

The output uses the row schema consumed by judge_calibration.py. A positive margin
favors response B; both targets assign one to B, zero to A, and half to a tie.
"""
import argparse
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


MODEL_IDS = {
    "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
    "deberta": "OpenAssistant/reward-model-deberta-v3-base",
}
DATASET_IDS = {"helpsteer2": "HelpSteer2", "infinity": "INFINITY-CHAT"}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def helpsteer_examples(path):
    from panel_checks import load_rows

    for row in load_rows("preference", path):
        raw = [x["strength"] for x in row["all_preferences_unprocessed"]]
        kept = [x["strength"] for x in row["three_most_similar_preferences"]]
        if len(raw) != 5 or len(kept) != 3:
            continue
        if not set(raw).issubset({-3, -2, -1, 1, 2, 3}):
            raise ValueError("Unexpected HelpSteer2 preference score")
        group = digest(row["prompt"])
        yield {
            "id": group, "group": group, "prompt": row["prompt"],
            "response_1": row["response_1"], "response_2": row["response_2"],
            "raw": sum(x > 0 for x in raw) / 5, "retained": sum(x > 0 for x in kept) / 3,
        }


def infinity_examples(path):
    from infinity import GRADES, read_data

    # Here positive scores favor A and zero denotes a tie. Integrate the
    # signed B preference over every five-voter draw and every tied closest triple.
    panels = list(itertools.combinations_with_replacement(GRADES, 5))
    triples = list(itertools.combinations(range(5), 3))
    panel_counts = [tuple(panel.count(g) for g in GRADES) for panel in panels]
    b_vote = {grade: float(grade < 0) + 0.5 * (grade == 0) for grade in GRADES}
    selected_votes = []
    for panel in panels:
        widths = [panel[triple[-1]] - panel[triple[0]] for triple in triples]
        min_width = min(widths)
        closest_scores = [
            np.mean([b_vote[panel[t]] for t in triple])
            for triple, width in zip(triples, widths) if width == min_width
        ]
        selected_votes.append(np.mean(closest_scores))
    for row in read_data(path):
        votes = row["human_labels"]
        category_counts = [votes.count(grade) for grade in GRADES]
        num_draws = math.comb(len(votes), 5)
        panel_probs = [
            math.prod(math.comb(n, k) for n, k in zip(category_counts, counts)) / num_draws
            for counts in panel_counts
        ]
        prompt, a, b = row["user_query"], row["response_1"], row["response_2"]
        yield {
            "id": digest("\0".join((prompt, a, b))), "group": digest(prompt),
            "prompt": prompt, "response_1": a, "response_2": b,
            "raw": float(np.mean([b_vote[v] for v in votes])),
            "retained": float(np.dot(selected_votes, panel_probs)),
        }


def qwen_inputs(tokenizer, row):
    responses = (row["response_1"], row["response_2"])
    encodings = []
    for a, b in (responses, responses[::-1]):
        text = (
            "Select the response that better answers the user's request. Consider correctness, helpfulness "
            "and adherence to the request. Reply only with A or B.\n\nUser request:\n" + row["prompt"]
            + "\n\nResponse A:\n" + a + "\n\nResponse B:\n" + b
            + "\n\nWhich response is better? Reply with the letter."
        )
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
        )
        encodings.append({"input_ids": ids})
    return encodings


def score(rows, model_dir, judge):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if judge == "qwen":
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        letters = [tokenizer.encode(s, add_special_tokens=False) for s in ("A", "B")]
        if any(len(ids) != 1 for ids in letters):
            raise ValueError("The Qwen readout requires single-token A and B labels")
        label_a, label_b = (ids[0] for ids in letters)
        limit, batch_size = 1536, 6
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        if model.config.num_labels != 1:
            raise ValueError("The reward model must have a single scalar output")
        limit, batch_size = 512, 12
    model.eval().to("cuda")
    jobs, scores = [], {}
    for row in rows:
        if judge == "qwen":
            encodings = qwen_inputs(tokenizer, row)
        else:
            encodings = [
                tokenizer(row["prompt"], row[key], add_special_tokens=True, truncation=False, verbose=False)
                for key in ("response_1", "response_2")
            ]
        if max(len(e["input_ids"]) for e in encodings) > limit:
            continue
        scores[row["id"]] = [None, None]
        jobs.extend((row["id"], order, e) for order, e in enumerate(encodings))
    jobs.sort(key=lambda part: len(part[2]["input_ids"]))
    with torch.inference_mode():
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]
            inputs = tokenizer.pad([e for _, _, e in batch], padding=True, return_tensors="pt").to("cuda")
            if judge == "qwen":
                positions = (inputs.attention_mask.cumsum(-1) - 1).clamp_min(0)
                logits = model(**inputs, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                values = logits[:, label_b] - logits[:, label_a]
            else:
                values = model(**inputs).logits[:, 0].float()
            for (item, order, _), value in zip(batch, values.cpu().tolist()):
                scores[item][order] = value
    if judge == "qwen":
        return {item: (forward - reverse) / 2 for item, (forward, reverse) in scores.items()}
    return {item: b - a for item, (a, b) in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Pinned preference.jsonl.gz or INFINITY pairwise Parquet")
    parser.add_argument("--dataset", choices=DATASET_IDS, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local model snapshot, read only")
    parser.add_argument("--judge", choices=MODEL_IDS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New .jsonl.gz score file")
    args = parser.parse_args()
    if not args.data.is_file() or not args.model_dir.is_dir():
        parser.error("Provide an existing local dataset file and model directory")
    if args.output.exists():
        parser.error("Choose a new output path")
    read = helpsteer_examples if args.dataset == "helpsteer2" else infinity_examples
    rows = list(read(args.data))
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate item IDs in the input")
    margins = score(rows, args.model_dir, args.judge)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "xt", encoding="utf-8") as stream:
        for item in sorted(margins):
            row = by_id[item]
            normalized = {
                "model": MODEL_IDS[args.judge], "dataset": DATASET_IDS[args.dataset],
                "id": item, "group": row["group"], "margin": margins[item],
                "retained": row["retained"], "raw": row["raw"],
            }
            stream.write(json.dumps(normalized) + "\n")
    print(f"Wrote {len(margins)} of {len(rows)} pairs to {args.output}")


if __name__ == "__main__":
    main()
