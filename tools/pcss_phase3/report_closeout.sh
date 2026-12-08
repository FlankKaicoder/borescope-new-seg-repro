#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
umask 077
analysis="$1"
j0="$2"
shift 2
cd "$analysis"
mkdir runtime
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
export XDG_CACHE_HOME="$analysis/runtime/cache" MPLCONFIGDIR="$analysis/runtime/matplotlib"
export PYTHONPATH="$analysis/source"
while [[ ! -f "$j0/LAUNCH_EXIT.txt" ]]; do sleep 30; done
date --iso-8601=seconds > START_TIME
trap 'code=$?; date --iso-8601=seconds > "$analysis/END_TIME"; printf "%s\n" "$code" > "$analysis/EXIT_CODE"; exit "$code"' EXIT
python=/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python
"$python" -B -u -m tools.pcss_phase3.report_final --phase3-run "$j0" \
    --phase2-results "$analysis/source/results/pcss_phase2/seed42_h200_20261207" \
    --output "$analysis/results" --verify-checkpoints "$@" > stdout.log 2> stderr.log
