#!/usr/bin/env bash
set -eu
umask 077
set -o noclobber
r="$1"
s="$r/supervisor"
test -f "$r/run/deliverables/ISOLATED_INPUT_BINDINGS.json"
test ! -e "$r/run/deliverables/BEGIN_REPAIR.json"
test ! -e "$r/run/deliverables/BEGIN_3572.json"
date --iso-8601=seconds > "$s/REPAIR_STARTED.txt"
finish() {
    rc=$?
    if ! sha256sum --check --strict "$s/ORIGINAL_SHA256_EXPECTED" > "$s/ORIGINAL_SHA256_AFTER.txt"; then
        rc=90
    fi
    if ! cmp -s "$s/ORIGINAL_SHA256_BEFORE.txt" "$s/ORIGINAL_SHA256_AFTER.txt"; then
        rc=91
    fi
    date --iso-8601=seconds > "$s/REPAIR_FINISHED.txt"
    printf '%s\n' "$rc" > "$s/REPAIR_EXIT.txt"
    exit "$rc"
}
trap finish EXIT
sha256sum "$r/src/"*.py "$r/src/launch_repair.sh" > "$s/EXECUTED_SOURCE_SHA256.txt"
env -u PCSS_E171_REAL_GUARD_WORK -u PYTHONPATH -u TORCH_CUSTOM_PYTHONPATH \
  PYTHONHASHSEED=42 PYTHONDONTWRITEBYTECODE=1 /root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python \
  -B "$r/src/run_proto_repair.py" "$r/run" > "$s/REPAIR_STDOUT.log" 2> "$s/REPAIR_STDERR.log"

