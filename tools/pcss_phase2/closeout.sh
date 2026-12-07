#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
umask 077
base="${1:?owned training base}"
analysis="${2:?independent reporting source and outputs}"
test -r "$base/CONFIG.json"
test -d "$analysis/tools/pcss_phase2"
mkdir "$analysis/runtime"
export PYTHONPATH="$analysis:$base/source"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= MPLCONFIGDIR="$analysis/runtime/matplotlib"
export XDG_CACHE_HOME="$analysis/runtime/cache" OPENBLAS_NUM_THREADS=2
python=/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python
status=0
while [[ ! -f "$base/LAUNCH_EXIT.txt" ]]; do sleep 30; done
date --iso-8601=seconds > "$analysis/START_TIME"
code="$(cat "$base/LAUNCH_EXIT.txt")"
if [[ ! -d "$base/formal" ]]; then
    printf 'Formal runs have not started. Training launch exit %s\n' "$code" > "$analysis/HOLD.txt"
    status=2
else
    args=()
    if [[ "$code" != 0 ]]; then args+=(--partial); fi
    sha256sum "$analysis/tools/pcss_phase2/report.py" "$analysis/tools/pcss_phase2/report_figures.py" > "$analysis/SOURCE_SHA256"
    "$python" -B -u -m tools.pcss_phase2.report --run "$base" --output "$analysis/results" --verify-checkpoints "${args[@]}" \
        > "$analysis/stdout.log" 2> "$analysis/stderr.log" || status=$?
fi
date --iso-8601=seconds > "$analysis/END_TIME"
printf '%s\n' "$status" > "$analysis/EXIT_CODE"
exit "$status"
