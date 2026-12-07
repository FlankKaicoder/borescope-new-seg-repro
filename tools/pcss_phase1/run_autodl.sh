#!/usr/bin/env bash
set -euo pipefail
base="$(cd -- "$(dirname -- "$0")" && pwd)"
task="${1:?spatial, probe, gradient, or verify}"
attempt="${2:-01}"
case "$attempt" in *[!0-9]*|'') exit 2 ;; esac
case "$task" in spatial|probe|gradient|verify) ;; *) exit 2 ;; esac
run="$base/$task-$attempt"
mkdir -m 700 "$run"
mkdir -m 700 "$run/runtime"
cd "$base/source"
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$run/runtime/yolo" MPLCONFIGDIR="$run/runtime/matplotlib"
export XDG_CACHE_HOME="$run/runtime/cache" TORCH_HOME="$run/runtime/torch" TMPDIR="$run/runtime"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python=/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python
config=configs/pcss_phase1/phase1.json
date --iso-8601=seconds > "$run/START_TIME"
{
  printf '%s\n' "$task"
  sha256sum "$config" tools/pcss_phase1/features.py "tools/pcss_phase1/$task.py"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} > "$run/EXECUTION_IDENTITY"
status=0
args=()
if [[ "$task" = spatial ]]; then
  args+=(--private-output "$run/spatial_roi_mapping.json")
fi
if [[ "$task" = verify ]]; then
  "$python" -u -B -m "tools.pcss_phase1.$task" --config "$config" > "$run/stdout.log" 2> "$run/stderr.log" || status=$?
else
  "$python" -u -B -m "tools.pcss_phase1.$task" --config "$config" --output "$run/results" "${args[@]}" > "$run/stdout.log" 2> "$run/stderr.log" || status=$?
fi
date --iso-8601=seconds > "$run/END_TIME"
printf '%s\n' "$status" > "$run/EXIT_CODE"
exit "$status"
