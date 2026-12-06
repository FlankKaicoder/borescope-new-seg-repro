#!/usr/bin/env bash
set -eu
set -o noclobber
umask 077
r="$1"
s="$r/supervisor"
q="$s/recovery"
src="$r/src"
test "$(cat "$s/TRAIN_EXIT.txt")" = 1
cmp -s "$s/ORIGINAL_SHA256_BEFORE.txt" "$s/ORIGINAL_SHA256_AFTER.txt"
test -f "$r/run/deliverables/CONTINUATION_HOLD.json"
test ! -e "$q"
mkdir "$q"
sha256sum --check --strict "$s/ORIGINAL_SHA256_EXPECTED" > "$q/ORIGINAL_SHA256_BEFORE.txt"
cmp -s "$s/ORIGINAL_SHA256_BEFORE.txt" "$q/ORIGINAL_SHA256_BEFORE.txt"
sha256sum --check --strict "$s/EXECUTED_SOURCE_SHA256.txt" > "$q/INITIAL_SOURCE_CHECK.txt"
date --iso-8601=seconds > "$q/TRAIN_STARTED.txt"
finish() {
    rc=$?
    if ! sha256sum --check --strict "$s/ORIGINAL_SHA256_EXPECTED" > "$q/ORIGINAL_SHA256_AFTER.txt"; then
        rc=90
    fi
    if ! cmp -s "$q/ORIGINAL_SHA256_BEFORE.txt" "$q/ORIGINAL_SHA256_AFTER.txt"; then
        rc=91
    fi
    date --iso-8601=seconds > "$q/TRAIN_FINISHED.txt"
    printf '%s\n' "$rc" > "$q/TRAIN_EXIT.txt"
    exit "$rc"
}
trap finish EXIT
sha256sum "$src/"*.py "$src/launch_e200.sh" "$src/launch_e200_recovery.sh" > "$q/EXECUTED_SOURCE_SHA256.txt"
env -u PYTHONPATH -u PYTHONOPTIMIZE -u TORCH_CUSTOM_PYTHONPATH \
  PYTHONHASHSEED=42 PYTHONDONTWRITEBYTECODE=1 /root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python \
  -B -u "$src/run_e200_repair_recovery.py" "$r/run" > "$q/TRAIN_STDOUT.log" 2> "$q/TRAIN_STDERR.log"

