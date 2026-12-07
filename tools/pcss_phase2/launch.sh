#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
umask 077
base="${1:?absolute owned Phase 2 base}"
commit="${2:?deployment commit}"
bundle_sha="${3:?deployed source tar SHA256}"
cd "$base"
test -d source
test -r source.tar.gz
printf '%s  source.tar.gz\n' "$bundle_sha" | sha256sum --check --strict > LAUNCH_INPUT_CHECK.txt
date --iso-8601=seconds > LAUNCH_START.txt
trap 'v=$?; date --iso-8601=seconds > "$base/LAUNCH_END.txt"; printf "%s\n" "$v" > "$base/LAUNCH_EXIT.txt"; exit "$v"' EXIT
cd source
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export XDG_CACHE_HOME="$base/supervisor_cache"
export YOLO_CONFIG_DIR="$base/supervisor_cache/yolo"
unset PYTHONPATH PYTHONOPTIMIZE TORCH_CUSTOM_PYTHONPATH
python=/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python
cd "$base/source"
"$python" -B -u -m tools.pcss_phase2.run supervise "$base" "$commit" "${@:4}"
