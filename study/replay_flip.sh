#!/usr/bin/env bash
# Run at project root. The first argument is a directory for regenerated metrics.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$1
polls=${2:-data}
base=${3:-data/acl-selection-replay}
dpo=${4:-data/dpo}
wiki=${5:-data/wiki}
mkdir -p "$out"
test "$(realpath "$out")" != "$(realpath results)"
python3 -B theory/audit_dominance.py
python3 -B theory/flip_certificate.py --out "$out/flip_certificate.json"
python3 -B theory/flip_curve.py --out "$out/flip_curve.json"
python3 -B theory/flip_small_check.py --float
python3 -B theory/flip_batches.py --out "$out/flip_batches.json"
python3 -B theory/flip_batches_crosscheck.py
python3 -B study/flip_audit.py --alpha "$polls/chaosNLI_alphanli.jsonl" --out "$out/flip_audit.json"
for stem in flip_design flip_curve_design flip_batches_design flip_batches_54 flip_batches_55 curve_replay; do
    cp "results/$stem.json" "$out/$stem.json"
done
python3 -B study/flip_minimax.py --results "$out" --out "$out/flip_minimax.json"
python3 -B study/flip_shift.py --results "$out" --out "$out/flip_shift.json"
python3 -B study/flip_controls.py --data "$base" --dpo "$dpo" --wiki "$wiki" --out "$out/flip_controls.json"
for stem in flip_release flip_certified_release flip_budget_extension flip_batches_release; do
    python3 -B "study/$stem.py" --data "$polls" --out "$out/$stem.json"
done
python3 -B study/flip_batches_release.py --data "$polls" --design "$out/flip_batches_54.json" --out "$out/flip_batches_54_release.json"
python3 -B study/flip_figure.py --results "$out" --out "$out/flip_tradeoff.pdf"
python3 -B study/check_flip.py --replay "$out"
