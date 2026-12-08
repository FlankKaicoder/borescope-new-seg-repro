#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
umask 077
base="$1"
commit="$2"
bundle_sha="$3"
replay_sha="$4"
initialization_sha="$5"
cd "$base"
printf '%s  source.tar.gz\n%s  REPLAY_PASS.json\n%s  INITIALIZATION_RECEIPT.json\n' \
  "$bundle_sha" "$replay_sha" "$initialization_sha" | sha256sum --check --strict > LAUNCH_INPUT_CHECK.txt
date --iso-8601=seconds > LAUNCH_START.txt
trap 'result=$?; date --iso-8601=seconds > "$base/LAUNCH_END.txt"; printf "%s\n" "$result" > "$base/LAUNCH_EXIT.txt"; exit "$result"' EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=142 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export XDG_CACHE_HOME="$base/supervisor_cache" YOLO_CONFIG_DIR="$base/supervisor_cache/yolo"
unset PYTHONPATH PYTHONOPTIMIZE TORCH_CUSTOM_PYTHONPATH
cd "$base/source"
/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python -B -u -m tools.pcss_phase4.run \
  supervise "$base" "$commit" "$replay_sha" "$initialization_sha"
