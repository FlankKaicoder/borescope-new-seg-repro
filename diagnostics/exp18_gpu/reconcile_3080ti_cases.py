"""Reconcile the seven cases with the already sealed server JSON ledgers."""
import argparse
import json
from pathlib import Path
import subprocess

from tools.exp18.amp_gate import case_profile
from tools.exp18.amp_packets import compare_case
from tools.exp18.common import write_json_exclusive

SOURCE = r'''
import gzip, hashlib, json, os
from pathlib import Path
root=Path("/root/autodl-tmp/exp18_cpu/20261125T131451Z/full_a10/replay")
p=root/"attempt_51ce065d6b3f4258af9ed55bf0f8f584/summary.json"
raw=p.read_bytes()
assert hashlib.sha256(raw).hexdigest()=="205249b6f54fa34b8c20c1f6eac70faf30c01772d71c2edb639977c8fd9f266b"
summary=json.loads(raw)
out={}
for step in (2071,2079,2064,984,932,355,2129):
    epoch,slot=divmod(step-1,21)
    commit=summary["commits"][epoch]
    assert commit["epoch"]==epoch and Path(commit["chunk"]).name==commit["chunk"]
    chunk=root/"epochs"/commit["chunk"]
    raw=chunk.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==commit["chunk_sha256"]
    rows=gzip.decompress(raw).splitlines()
    assert len(rows)==21
    row=json.loads(rows[slot])
    assert row["native"]["step"]==step
    out[str(step)]=row
base=Path("/root/autodl-tmp/exp17_j2_repaired_seed42/epoch_cache/epoch_098")
presence={p.name:{"exists":p.is_file(),"bytes":p.stat().st_size if p.is_file() else None}
          for p in [base/"batch_005.pt",base/"batch_012.pt",base/"batch_020.pt"]}
print(json.dumps({"records":out,"server_cached_A":presence,"hostname":os.uname().nodename},ensure_ascii=False))
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                        "-o", "UpdateHostKeys=no", "-o", "ClearAllForwardings=yes", "-o", "ConnectTimeout=8",
                        "borescope7", "/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python -I -B -S -"],
                        input=SOURCE.encode("utf-8"), stdout=subprocess.PIPE, check=True, timeout=60)
    data = json.loads(p.stdout)
    profile = case_profile(Path(__file__).resolve().parents[2])
    rows = []
    for c in profile["cases"]:
        r = data["records"][str(c["step"])]
        compare_case(c, r, r["native"], r["traces"], r["matching"], r["N_replay"])
        rows.append({"step": c["step"], "N_slots": c["N_images"], "S": c["S"],
                     "source_record_sha256": c["record_sha256"]})
    write_json_exclusive(args.output, {"status": "PASS", "scope": "SERVER_FROZEN_JSON_GZIP_METADATA_ONLY",
        "hostname": data["hostname"], "rows": rows, "historical_cached_A_server_original_paths": data["server_cached_A"],
        "configured_local_archive_present": Path("E:/autodlwenjian/exp17/r5/cache-01.tar.gz").is_file(),
        "model": 0, "CUDA": 0, "TRAIN_pixel_replay": 0, "VAL": 0, "TEST": 0})
    print("7/7 sealed cases reconciled", data["server_cached_A"])


if __name__ == "__main__":
    main()
