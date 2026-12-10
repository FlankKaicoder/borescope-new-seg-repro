#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
umask 077
base="$1"
commit="$2"
bundle="$3"
mode="${4:-supervise}"
cd "$base"
trap 'result=$?; date --iso-8601=seconds > "$base/LAUNCH_END.txt"; printf "%s\n" "$result" > "$base/LAUNCH_EXIT.txt"; exit "$result"' EXIT
date --iso-8601=seconds > LAUNCH_START.txt
printf '%s  source.tar.gz\n' "$bundle" | sha256sum --check --strict > LAUNCH_INPUT_CHECK.txt
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export XDG_CACHE_HOME="$base/supervisor_cache" YOLO_CONFIG_DIR="$base/supervisor_cache/yolo"
unset PYTHONPATH PYTHONOPTIMIZE TORCH_CUSTOM_PYTHONPATH
cd "$base/source"
/root/p5env_y26_seed42_20261210/.venv/bin/python -B -u -m tools.pcss_phase5.run "$mode" "$base" "$commit" "$bundle"
