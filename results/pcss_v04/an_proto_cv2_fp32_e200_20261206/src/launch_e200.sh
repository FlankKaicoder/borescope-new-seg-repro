#!/usr/bin/env bash
set -eu
set -o noclobber
umask 077
r="$1"
s="$r/supervisor"
test -f "$r/run/deliverables/ISOLATED_INPUT_BINDINGS.json"
test ! -e "$r/run/pilot_an"
src="$r/src"
py=/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python
"$py" -B - "$r" <<'PY' > "$s/ORIGINAL_SHA256_EXPECTED"
import json
from pathlib import Path
import sys
r = Path(sys.argv[1])
binding = json.loads((r / "run/deliverables/ISOLATED_INPUT_BINDINGS.json").read_bytes())
sources = dict(binding["immutable_readonly"])
sources.update({row["source"]: row["sha256"] for row in binding["input_copies"].values()})
for line in (r / "src/R1_R2_ORIGINAL_SHA256_EXPECTED").read_text().splitlines():
    digest, path = line.split("  ", 1)
    assert path not in sources or sources[path] == digest
    sources[path] = digest
for path, digest in sorted(sources.items()):
    assert len(digest) == 64 and path.startswith("/") and "\n" not in path
    print(f"{digest}  {path}")
PY
sha256sum --check --strict "$s/ORIGINAL_SHA256_EXPECTED" > "$s/ORIGINAL_SHA256_BEFORE.txt"
date --iso-8601=seconds > "$s/TRAIN_STARTED.txt"
finish() {
    rc=$?
    if ! sha256sum --check --strict "$s/ORIGINAL_SHA256_EXPECTED" > "$s/ORIGINAL_SHA256_AFTER.txt"; then
        rc=90
    fi
    if ! cmp -s "$s/ORIGINAL_SHA256_BEFORE.txt" "$s/ORIGINAL_SHA256_AFTER.txt"; then
        rc=91
    fi
    date --iso-8601=seconds > "$s/TRAIN_FINISHED.txt"
    printf '%s\n' "$rc" > "$s/TRAIN_EXIT.txt"
    exit "$rc"
}
trap finish EXIT
sha256sum "$src/"*.py "$src/launch_e200.sh" > "$s/EXECUTED_SOURCE_SHA256.txt"
env -u PYTHONPATH -u PYTHONOPTIMIZE -u TORCH_CUSTOM_PYTHONPATH \
  PYTHONHASHSEED=42 PYTHONDONTWRITEBYTECODE=1 "$py" -B -u "$src/run_e200_repair.py" "$r/run" \
  > "$s/TRAIN_STDOUT.log" 2> "$s/TRAIN_STDERR.log"

