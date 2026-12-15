"""Zero-update, TRAIN-only verification of the single closed Nano spatial prefix."""
import argparse
import gc
import json
import os
from pathlib import Path
import re

from tools.exp18.common import require, sha256, write_json_exclusive
from tools.pcss_v04.pilot_run import set_scratch
from tools.pcss_phase5.run import profile
from scripts.pcss_phase6b.b02.isolation import train_io
from .initialize import initialize
from scripts.pcss_phase6b.replay_s.produce import BASE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True, help="Pinned summary.json of final B05")
    a = p.parse_args()
    path = BASE/"b05_distill_formal_01"
    sealed = path/"summary.json"
    pt = path/"prefix_final.pt"
    require(a.out.parent == BASE and a.out.resolve() == a.out and
            re.fullmatch("b06_prefix_[0-9]{2}",a.out.name) and
            sealed.resolve(strict=True) == sealed and sha256(sealed) == a.pin, "Unexpected identity")
    doc = json.loads(sealed.read_bytes())
    proof = doc["transfer"]
    require(doc["status"]=="FORMAL_COMPLETE" and doc["final_update"]==2000 and
            doc["protocol"]["arch"]=="nano" and doc["resume_exact"] and proof["restored_p4_exact"]
            and pt.resolve(strict=True)==pt and sha256(pt)==proof["transfer_sha256"], "B05 incomplete")
    import fcntl
    with (BASE/"engine.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        a.out.mkdir()
        os.chdir(set_scratch(a.out)/"tmp")
        import torch
        import torchvision
        cfg = profile()
        guard = train_io(a.out)
        with guard.scope():
            result = {}
            for seed in (42,142):
                per_seed = {}
                for arm in ("j0","j1","pcss"):
                    opts = dict(cfg, seed=seed, decoder_seed=seed, recipe="A0", prefix=None)
                    control, co = initialize(arm, opts)
                    del control
                    gc.collect()
                    opts["prefix"] = dict(path=str(pt),sha256=proof["transfer_sha256"])
                    model, probe = initialize(arm, opts)
                    require(all(v==proof[k] for k,v in probe["prefix"].items())
                            and co["initial_native_state_sha256"]!=probe["initial_native_state_sha256"]
                            and not model.optimizer.state and not model.ema.updates, "Unverified prefix")
                    for key in ("initial_projection_sha256","initial_decoder_sha256","adamw_signature_sha256",
                                "native_adamw_signature_sha256","post_native_cpu_rng_sha256"):
                        require(co[key]==probe[key],"Non-prefix state changed")
                    per_seed[arm] = dict(native=probe["initial_native_state_sha256"],
                        coco_native=co["initial_native_state_sha256"], projection=probe["initial_projection_sha256"],
                        decoder=probe["initial_decoder_sha256"],optimizer=probe["native_adamw_signature_sha256"],
                        rng=probe["post_native_cpu_rng_sha256"])
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                for field in ("native","coco_native","optimizer","rng"):
                    require(len({x[field] for x in per_seed.values()})==1, "Native arm mismatch")
                require(per_seed["pcss"]["projection"]==per_seed["j1"]["projection"] is not None,"Projection mismatch")
                result[seed] = per_seed
            require(not any(guard.train.events.values()) and result[42]["j0"]["native"]!=result[142]["j0"]["native"],
                    "Cross-seed identity or guard violation")
            record = dict(status="PASS_INIT",summary=a.pin,transfer=proof,models=result,updates=0,
                          guard=guard.train.events,VAL=0,TEST=0)
            write_json_exclusive(a.out/"VERIFIED.json",record)
            print("PASS_INIT",sha256(a.out/"VERIFIED.json"))


if __name__=="__main__":
    main()
