#!/usr/bin/env bash
set -eu
r="$1"
cd "$r"
umask 077
set -o noclobber
s="$r/supervisor"
py=/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python
test ! -e "$r/run"
date --iso-8601=seconds > "$s/REAL_LAUNCH.txt"
sha256sum --check --strict "$s/ORIGINAL_SHA256_EXPECTED" > "$s/ORIGINAL_SHA256_BEFORE.txt"
finish() {
    rc=$?
    if ! sha256sum --check --strict "$s/ORIGINAL_SHA256_EXPECTED" > "$s/ORIGINAL_SHA256_AFTER.txt"; then
        rc=90
    fi
    if ! cmp -s "$s/ORIGINAL_SHA256_BEFORE.txt" "$s/ORIGINAL_SHA256_AFTER.txt"; then
        rc=91
    fi
    date --iso-8601=seconds > "$s/REAL_FINISH.txt"
    printf '%s\n' "$rc" > "$s/REAL_EXIT.txt"
    exit "$rc"
}
trap finish EXIT
sha256sum "$r/src/"*.py "$r/src/launch_real_retry.sh" > "$s/EXECUTED_SOURCE_SHA256.txt"
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 "$py" -B "$r/src/stage_isolation.py" "$r/run" \
  > "$s/STAGE_BINDINGS_STDOUT.txt" 2> "$s/STAGE_BINDINGS_STDERR.txt"
test ! -e "$r/run/deliverables/BEGIN_UPDATE3571.json"
test ! -e "$r/run/deliverables/BEGIN_UPDATE3572.json"
env -u PCSS_E171_REAL_GUARD_WORK -u PYTHONPATH -u TORCH_CUSTOM_PYTHONPATH \
  PYTHONHASHSEED=42 PYTHONDONTWRITEBYTECODE=1 "$py" -B "$r/src/run_isolated_e171.py" "$r/run" \
  > "$s/REAL_STDOUT.log" 2> "$s/REAL_STDERR.log"

