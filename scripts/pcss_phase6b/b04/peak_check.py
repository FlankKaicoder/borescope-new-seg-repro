"""Verify all four fixed A0 peak receipts locally, optionally against independent replay."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tarfile

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from scripts.pcss_phase6b.analysis.common import read, safe
from scripts.pcss_phase6b.p00.archive import RUN
from scripts.pcss_phase6b.replay_s.strict_receipts import KEYS
from . import peak

SOURCE = {42:"65f44b4939fd73293764f6887c32923ebfa2c6753d5b9215ecd350e05d47d4fc",142:"f2bf99c503f213045d4acc0e1109d5357bba40e72ea35d7d1c2b1f8ac4ccc6a2"}
PLAN = {42:"2e0230544cc6e958606a73f315af5fa39acf5be0ef7e72717ced207585c3d433",142:"532bacb5e78b1bfd2f68707d484775eda88c200cbd46cae22b3ecdaaa4475c56"}
PREFIX = "e485da55701013052c6a8c248e216355d73a5e4c7e1178510deb944eeb4baad6"


def check(root, seed, step, k, n, replay=None):
    directory = root/"b04"/f"pcss_peak_{seed}_{step}_01"
    file = safe(directory/"PEAK.json")
    raw = file.read_bytes()
    package = safe(directory/"run.tar.gz")
    with tarfile.open(package,"r:gz") as packed:
        names = ["PEAK.json","start","end","exit","job.log"]
        require(packed.getnames()==names and all(m.isfile() for m in packed), "Peak package")
        data = {x:packed.extractfile(x).read() for x in names}
    doc = json.loads(raw)
    m, request, identity = [doc[x] for x in ("measurement","input","identity")]
    got = peak.boundary(root/"b02"/f"rs_a0_{seed}_merged01",SOURCE[seed],
                        root/"b04"/f"a0_seed{seed}_01"/"plan",PLAN[seed],step,k,n)
    terminal = ["PASS_L1_PEAK_ONLY",str(step),str(m["peak_allocated_bytes"]),str(m["peak_reserved_bytes"])]
    code = hashlib.sha256(Path(peak.__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    require(raw==data["PEAK.json"] and data["exit"].strip()==b"0"
            and data["job.log"].decode().splitlines()[-1].split()==terminal
            and doc["probe_code_sha256"]==code and doc["status"]==terminal[0]
            and doc["model_epoch"]==doc["model_updates"]==doc["optimizer_steps"]==doc["VAL"]==doc["TEST"]==0
            and doc["restored"] and not doc["formal_training_approved"] and not any(doc["guard"].values()),
            "Probe identity or scope")
    require(got==request and request["seed"]==seed==identity["seed"]==identity["decoder_seed"]
            and identity["recipe"]=="A0" and identity["prefix"]["transfer_sha256"]==PREFIX
            and identity["prefix"]["transferred_keys"]==126 and identity["prefix"]["retained_other_tensors"]
            and identity["auxiliary_state_tensors"]==dict(projection=4,decoder=4)
            and identity["supcon_weight"]==8 and identity["pcss_weight"]==24
            and m["weights"]==dict(supcon=8,pcss=24,yolo=1.), "Different J2")
    require(request["rois"]==m["actual_rois"] and request["slots"]==m["actual_slots"]
            and sorted(m["tal"])==[[7,1],[10,10]] and m["n_bn_unchanged"] and not m["n_has_grad"]
            and 0<m["postclip"]["joint"]<=10.001 and m["postclip"]["decoder"]>0 and
            0<m["moment_reserve_bytes"]<m["peak_allocated_bytes"]<=m["peak_reserved_bytes"]<m["device_bytes"],
            "Gradient, assignment or capacity")
    packet = m["packet"]
    require(set(packet)==set(KEYS[1:6]) and all(packet[x]==request[x] for x in KEYS[1:3]),"Packet identity")
    if replay:
        cls = request["classes"]
        require(replay[step-1]==[step,*[packet[x] for x in KEYS[1:6]],request["rois"],
                                request["slots"],cls[:5]+cls[6:]], "Mismatch with independent replay")
    times = [datetime.fromisoformat(data[k].decode().strip()) for k in ("start","end")]
    return dict(seed=seed,step=step,roi=request["rois"],n=request["slots"],
                peak_allocated=m["peak_allocated_bytes"],peak_reserved=m["peak_reserved_bytes"],
                device=m["device_bytes"],adamw_reserve=m["moment_reserve_bytes"],
                joint=m["postclip"]["joint"],decoder=m["postclip"]["decoder"],
                start=times[0].isoformat(),end=times[1].isoformat(),seconds=(times[1]-times[0]).total_seconds(),
                init=digest(identity),native=identity["initial_native_state_sha256"],
                plan=PLAN[seed],manifest=SOURCE[seed],probe=code,receipt=sha256(file),archive=sha256(package))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index-root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--replay",nargs=2,metavar=("SHA42","SHA142"))
    a=cli.parse_args()
    root=safe(a.index_root/RUN)
    replay={}
    if a.replay:
        for seed,pin in zip((42,142),a.replay,strict=True):
            path=safe(root/"b04"/f"rs_strict_a0_{seed}_01"/"VERIFIED.json")
            require(sha256(path)==pin,"Independent replay changed")
            doc=read(path)
            require(doc["seed"]==seed and doc["keys"]==list(KEYS) and doc["first"]==1 and doc["last"]==200
                    and doc["plan"]==PLAN[seed] and doc["manifest"]==SOURCE[seed],"Wrong replay")
            replay[seed]=doc["rows"]
    probes=[check(root,s,i,k,n,replay.get(s)) for s,i,k,n in
            ((42,355,None,16),(42,2129,25,None),(142,901,22,None),(142,1157,None,16))]
    require(probes[0]["init"]==probes[1]["init"]!=probes[2]["init"]==probes[3]["init"]
            and probes[0]["native"]==read(root/"c02/input01/START.json")["initial_native_state_sha256"]
            and probes[0]["native"]!=probes[2]["native"],"Initialization")
    receipt=write_json_exclusive(a.out,dict(status="PASS_L1_PEAK_ONLY",probes=probes,
                architecture="yolo26n-seg", transfer=PREFIX, independent_replay=a.replay, updates=0))
    print(receipt["sha256"])


if __name__=="__main__":
    main()
