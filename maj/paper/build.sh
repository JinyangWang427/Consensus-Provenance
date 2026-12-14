#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 SOURCE_DATE_EPOCH=1797206400
python3 -B figures.py
python3 -B qa_tables.py
mkdir -p build
latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error main.tex
cp build/main.pdf main.pdf
