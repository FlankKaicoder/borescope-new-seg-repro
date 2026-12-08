#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
umask 077
analysis="$1"
run="$2"
cd "$analysis"
mkdir runtime
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
export XDG_CACHE_HOME="$analysis/runtime/cache" MPLCONFIGDIR="$analysis/runtime/matplotlib"
export PYTHONPATH="$analysis/source"
while [[ ! -f "$run/LAUNCH_EXIT.txt" ]]; do sleep 30; done
date --iso-8601=seconds > START_TIME
trap 'code=$?; date --iso-8601=seconds > "$analysis/END_TIME"; printf "%s\n" "$code" > "$analysis/EXIT_CODE"; exit "$code"' EXIT
python=/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python
"$python" -B -u -m tools.pcss_phase4.report_final --phase4-run "$run" \
    --phase2-results "$analysis/source/results/pcss_phase2/seed42_h200_20261207" \
    --phase3-results "$analysis/source/results/pcss_phase3/seed42_h200_20261208" \
    --output "$analysis/results" --verify-checkpoints > stdout.log 2> stderr.log
