#!/usr/bin/env bash
# Run from the repository root after preparing the public inputs.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
out="${1:?choose a new output directory}"
data="${2:-data/maj}"
test "$(realpath -m "$out")" != "$(realpath results/maj)"
mkdir -p "$out"
cp results/maj/frozen.json "$out/"
python3 -B theory/odd_flip.py
python3 -B maj/check_small.py
python3 -B maj/check_upstream.py --data "$data" --out "$out/upstream.json" "${@:3}"
python3 -B maj/asc_native.py --data "$data" --out "$out/asc_native.json" "${@:3}"
python3 -B -m maj.check_open --data "$data" --out "$out/check_open.json" "${@:3}"
python3 -B -m maj.cap_control --data "$data" --out "$out/cap_control.json" "${@:3}"
python3 -B maj/evaluate.py --data "$data" --out "$out"
python3 -B maj/evaluate.py --data "$data" --sources gsm_new --out "$out/last"
python3 -B -m maj.asc_ablation --results "$out" --data "$data" --out "$out/asc_ablation.json" "${@:3}"
python3 -B maj/worst.py --out "$out/worst.json"
python3 -B maj/frontier.py --results "$out"
python3 -B maj/lock.py --data "$data" --out "$out/lock.json"
python3 -B maj/uncertainty.py --data "$data" --out "$out/uncertainty.json"
python3 -B maj/transfer.py --data "$data" --frozen "$out/frozen.json" --out "$out/transfer.json"
python3 -B maj/combined.py --data "$data" --results "$out"
python3 -B maj/check_mixture.py --results "$out" --data "$data"
python3 -B maj/stability.py --data "$data" --results "$out"
python3 -B maj/interval.py --data "$data" --out "$out/interval.json"
python3 -B maj/mean_interval.py --data "$data" --out "$out/mean_interval.json"
for part in gap screen screen_control mt; do
    python3 -B "maj/$part.py" --data "$data" --out "$out/$part.json"
done
python3 -B maj/check_screen_replay.py --data "$data" --out "$out/screen_replay.json"
python3 -B maj/zero_frontier.py --data "$data" --results "$out"
python3 -B maj/figure.py --results "$out"
python3 -B maj/transfer_figure.py --results "$out"
python3 -B maj/verify.py --results "$out"
