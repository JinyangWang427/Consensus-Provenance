#!/usr/bin/env bash
# Run after the base archive preparation in reproduction.md.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
out="${1:?choose a new output directory}"
data="${2:-data/maj}"
test "$(realpath -m "$out")" != "$(realpath results/maj)"
mkdir -p "$out"
offline=()
for arg in "${@:3}"; do
    if [[ "$arg" == "--offline" ]]; then offline=(--offline); fi
done
# Regenerate the PRICE analysis. Freeze GSM weights by copying the published policy.
python3 -B -m maj.price_transfer --data "$data" --out "$out/price_transfer.json" "${@:3}"
for mod in price_checks price_batch price_frontier price_risk; do
    python3 -B -m "maj.$mod" --data "$data" --reference "$out/price_transfer.json" --out "$out/$mod.json" "${@:3}"
done
python3 -B -m maj.repeat_frontier --data "$data" --reference "$out" --out "$out/repeat_frontier.json" "${@:3}"
for mod in olmo_audit compare_audit; do
    python3 -B -m "maj.$mod" --data "$data" --out "$out/$mod.json" "${@:3}"
done
python3 -B -m maj.parser_audit --data "$data" --out "$out/parser_audit.json" "${offline[@]}"
cp results/maj/gsm_policy.json "$out/"
python3 -B -m maj.gsm_transfer --data "$data" --lock "$out/gsm_policy.json" --out "$out/gsm_transfer.json"
python3 -B -m maj.verify_transfer --results "$out"
