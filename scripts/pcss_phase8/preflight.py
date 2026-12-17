"""Phase 8 G0. No removals. Pin the mount translation to a verified reboot."""
import base64
import json
import os
import shutil
import zlib
from pathlib import Path

from scripts.pcss_phase7.delivery import closeout as c
from scripts.pcss_phase6b.p00.archive import require, digest, encoded, load_bytes, save_once

PRIVATE = Path(os.environ["P8_ARCH"])
OLD = Path(os.environ["P7_ARCH"])
OUT = Path(__file__).resolve().parents[2]/"results/pcss_phase8/g0"
GIB = 2**30


def verify_snapshot(previous, current, devices):
    require(current["status"] == "PASS" and len(current["files"]) == 19402, "protection count")
    changed = {}
    for key in ("files", "protected_roots_stats"):
        before, after = previous[key], current[key]
        require(before.keys() == after.keys(), "protection membership")
        count = 0
        for path, row in before.items():
            old = row["device"]
            new = devices[old]
            require(dict(row, device=new) == after[path], "protected identity differs")
            count += old != new
        changed[key] = count
    for key in ("cpu_load","environment_versions","category_counts","protected_file_bytes","protected_roots"):
        require(previous[key] == current[key], "protected " + key)
    return changed


def snapshot():
    source = OLD.parent/"pcss-phase6a-storage-governance-20261214/final-protection"
    raw = load_bytes(source/"PROTECTED_AFTER.json")
    require(digest(raw) == "3b182134214d413794eec325c48084095a335b4c4e36f0454bde690c7cc8b877", "R3 anchor")
    old = json.loads(raw)
    data = load_bytes(source/"PROTECTED_SNAPSHOT_BINDINGS.json")
    require(digest(data) == old["snapshot_bindings_sha256"], "snapshot bindings")
    spec = json.loads(data)
    program = load_bytes(c.live.r3.REMOTE)
    require(digest(program) == spec["source_sha256"] and len(spec["roots"]) == 93
            and len(spec["endpoints"]) == 59 and len(spec["files"]) == 19402
            and not set(spec["roots"].values()) & c.live.r3.OMIT, "R3 scope")
    env, = [p for p,v in spec["roots"].items() if v=="active_venv_root_key_files"]
    require(env == "/root/autodl-tmp/borescope-new-seg-repro/.venv", "original interpreter")
    header = b"PAYLOAD = "+repr(base64.b64encode(zlib.compress(data))).encode()+b"\n"
    out = c.remote.remote("CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "+env+"/bin/python -B -", header+program)
    return old, json.loads(zlib.decompress(base64.b64decode(out)))


def live():
    require(__debug__, "No optimized execution")
    p7 = c.read(c.DEST/"LIVE.json")
    plans = c.observations()
    require(digest(encoded(plans)) == p7["coverage_sha256"], "P6/P7 inventory")
    site = c.preflight.site()
    require(site["pins"] == p7["after"]["pins"] and "3080 Ti" in site["gpu"][0]
            and "12288" in site["gpu"][0] and site["memory"] == 30*GIB, "host and pins")
    devices = [int(x) for x in c.remote.run("stat -c %d /root /root/autodl-tmp").split()]
    require(devices == [74, 66304], "unexpected mount, reverify independently")
    translation = {150:devices[0], 66304:devices[1]}
    before, now = snapshot()
    drift = verify_snapshot(before, now, translation)
    require(drift == dict(files=18949,protected_roots_stats=87), "unrecognized remount")
    require(c.live.replays() == p7["train"], "sealed replay inputs")
    for rows in plans.values():
        for row in rows:
            old = row[4]
            require(old == (66304 if row[0].startswith("/root/autodl-tmp/") else 150), "volume")
            row[4] = translation[old]
    blob = base64.b64encode(zlib.compress(encoded(plans)))
    head = b"import base64,zlib,json\ndata=json.loads(zlib.decompress(base64.b64decode("+repr(blob).encode()+b")))\n"
    counts = json.loads(c.remote.remote(f"CUDA_VISIBLE_DEVICES='' {c.preflight.PY} -B -",head+c.CHECK.encode()))
    require(counts == p7["current"], "live files vs retention")
    end = c.preflight.site()
    free = shutil.disk_usage(PRIVATE).free
    require(site["pins"] == end["pins"] and free > 140*GIB
            and all(x > n*GIB for x,n in zip(end["free"],(8,1,2),strict=True)), "reserves")
    save_once(PRIVATE/"R3_G0_02.json", encoded(now))
    save_once(PRIVATE/"RETENTION_G0_02.json", encoded(plans))
    result = dict(status="PASS_LIVE_G0",observed=end["observed"],gpu=end["gpu"],memory=end["memory"],
                  free=end["free"],windows_free=free,dependencies=end["pins"],train=p7["train"],
                  historical_files=19402,changed_device_only=drift,device_map=translation,
                  historical_snapshot=now["snapshot_sha256"],previous_inventory=p7["coverage_sha256"],
                  inventory=digest(encoded(plans)),protected=sum(x["present"] for x in counts.values()),
                  retired=sum(x["absent"] for x in counts.values()),deleted_by_phase8=0)
    OUT.mkdir(exist_ok=True,parents=True)
    save_once(OUT/"LIVE.json",encoded(result))
    print(result["status"],result["protected"],result["retired"])


if __name__ == "__main__":
    live()
