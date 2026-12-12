#!/usr/bin/env bash
# Run from the repository root after preparing the three input archives.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
data=${1:-data/reproduction}
dpo=${2:-data/dpo}
packets=${3:-data/community-replay}
wiki_raw=${4:-data/wiki-public}
target=${5:-data/two-replay}
public=${6:-data/public}
wiki="$target/wiki"
for f in "$data/independent-source.jsonl" "$data/retention_audit.json" "$dpo/held.json" "$packets/reserved.json"; do
    if [[ ! -s "$f" ]]; then
        echo "Missing input $f. See study/panel_results.md for the preparation commands." >&2
        exit 2
    fi
done
mkdir -p "$target"
python3 -B theory/check_panel_depth.py --check
python3 -B theory/check_exchangeable_two.py
python3 -B theory/exchangeable.py
python3 -B theory/check_frontier.py --out "$target/frontier.json"
python3 -B theory/check_joint_audit.py --out "$target/joint_audit.json"
python3 -B theory/curve_decoder.py
python3 -B study/wiki_prepare.py source --public "$wiki_raw" --out "$wiki"
python3 -B study/wiki_forecast.py --source "$wiki/source.jsonl" --out "$target/wiki_predictions.json"
python3 -B study/wiki_prepare.py reserved --public "$wiki_raw" --out "$wiki"
python3 -B study/wiki_audit.py --data "$wiki" --seal "$target/wiki_predictions.json" --out "$target/wiki_audit.json"
python3 -B study/wiki_crosscheck.py --public "$wiki_raw" --predictions "$target/wiki_predictions.json" --out "$target/wiki_crosscheck.json"
python3 -B study/wiki_duplicates.py --public "$wiki_raw" --data "$wiki" --out "$target/wiki_duplicates.json"
python3 -B study/wiki_calibration.py --data "$wiki" --seal "$target/wiki_predictions.json" --audit "$target/wiki_audit.json" --out "$target/wiki_calibration.json"
common=(--data "$data" --dpo "$dpo" --packets "$packets")
python3 -B study/panel_transfer.py "${common[@]}" --out "$target/panel_transfer.json"
python3 -B study/full_panel.py "${common[@]}" --wiki "$wiki" --out "$target/full_panel.json" --table "$target/full_panel_table.tex"
python3 -B paper/frontier.py --results "$target" --figure "$target/frontier.pdf"
python3 -B study/curve_replay.py "${common[@]}" --wiki "$wiki" --results "$target" --out "$target/curve_replay.json"
python3 -B study/opposition.py "${common[@]}" --wiki "$wiki" --results "$target" --out "$target/opposition.json"
python3 -B study/threshold_two.py "${common[@]}" --wiki "$wiki" --results "$target" --out "$target/threshold_two.json"
python3 -B paper/opening_figure.py --input "$target/opposition.json" --figure "$target/rejection.pdf"
python3 -B study/finite_two.py "${common[@]}" --wiki "$wiki" --results "$target" --out "$target/finite_two.json"
python3 -B study/mixture_replay.py "${common[@]}" --wiki "$wiki" --results "$target" --out "$target/mixture_replay.json"
python3 -B study/panel_diagnostic.py "${common[@]}" --wiki "$wiki" --results "$target" --out "$target/panel_diagnostic.json"
python3 -B study/reddit_score_groups.py --data "$data" --dpo "$dpo" --curve "$target/curve_replay.json" --out "$target/reddit_score_groups.json"
python3 -B study/reddit_two_workers.py --public "$public" --data "$data" --dpo "$dpo" --replay "$target/curve_replay.json" --out "$target/reddit_two_workers.json"
python3 -B study/operational_audit.py --public "$public" --results "$target" --out "$target/operational_audit.json"
python3 -B downstream/gradient_audit.py --data "$dpo" --source "$data/independent-source.jsonl" --gram results/dpo_jacobians.npz --transfer "$target/panel_transfer.json" --out "$target/gradient_audit.json"
python3 -B study/check_panels.py --replay "$target"
