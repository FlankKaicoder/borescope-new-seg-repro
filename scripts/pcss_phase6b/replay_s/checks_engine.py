"""Deterministic synthetic tests plus opt-in immutable CPU and GPU receipt checks. No training."""
import argparse
import json
from pathlib import Path
import random
import tarfile
import threading
from time import sleep
from unittest.mock import patch

from scripts.pcss_phase6b.engine import initialize as model
from scripts.pcss_phase6b.engine import prefetch as pool
from tools.exp18.common import require, sha256
from .checks import rejects
from .ledger import verified

INITIAL = "2e0c3bea5ab2102840714eb185e70aece387829655842c63891a9eb24e0a4441"
PACKAGE = "bdac9f836b06738f221b3710a45ffc07fffc4840493bf5d13ba7e3ad0bfca745"


def initialization():
    configs = Path(__file__).resolve().parents[3] / "configs"
    cfg = {**json.loads((configs/"pcss_phase2/phase2_seed42.json").read_bytes()),
           **json.loads((configs/"pcss_phase5/phase5_seed42.json").read_bytes()), "recipe":"S", "prefix":None}
    old = model.p5._build_model
    for seed in (42,142):
        for recipe in ("S","A0"):
            for arm in ("j0","j1","pcss"):
                config = dict(cfg,seed=seed,decoder_seed=seed,recipe=recipe)
                identity = dict(native_adamw_signature_sha256=model.ADAMW_NATIVE,
                    initial_native_state_sha256=model.NATIVE_42, post_native_cpu_rng_sha256=model.POST_NATIVE_42,
                    initial_projection_sha256=model.PROJECTION_42 if arm!="j0" else None,
                    initial_decoder_sha256=model.DECODER_42 if arm=="pcss" else None)
                with patch.object(model.p5,"initialize",return_value=(None,identity)):
                    _,proof = model.initialize(arm,config)
                require(proof["prefix"] is None and proof["recipe"]==recipe
                        and model.p5._build_model is old, "Construction scope")
    for bad in [dict(seed=143),dict(recipe="unknown"),dict(prefix=dict(path="relative",sha256="a"*64)),
                dict(proto_fp32=False),dict(amp_initial_scale=4),dict(semantic_precision=None),
                dict(seed=142),dict(decoder_seed=142),dict(schedule_epochs=50)]:
        rejects(model._check,"j0",{**cfg,**bad})
    with patch.object(model.p5,"initialize",side_effect=ValueError("Probe")):
        rejects(model.initialize,"j0",cfg)
    require(model.p5._build_model is old, "Leaked historical constructor override")
    print("PASS 12 initialization configs, 9 negative controls, constructor restored on failure")


class Fake:
    def __init__(self, root, pin, out, arm, **kwargs):
        self.header = {}
        self.spec = dict(probe=False,manifest=pin,arm=arm,seed=42,recipe="S",plan=None,plan_sha=None,stream="hash")
        self.out = out
        self.active = self.child = None
        self.failed = False

    def epoch(self, e):
        self.active = True
        try:
            for i in range(21):
                if (i+e)%4==3:
                    sleep(.0001)
                yield dict(source_step=e*21+i+1), [i]
        finally:
            self.active = None

    def first_batch(self,e):
        return dict(source_step=21*e+1), []

    def close(self):
        require(self.active is None, "Live iterator at shutdown")


def synthetic_pool():
    def create(n=4, limit=10):
        p = pool.ReplayPool("root","pin",Path("unused"),"pcss",workers=n,last_epoch=limit,
                            ram_mib=256*n,timeout=3)
        p.opened = True
        return p

    with (patch.object(pool.stream,"ReplayStream",Fake),
          patch.object(pool,"_charge",lambda pair:pool.RESERVE),
          patch.object(pool,"sha256",return_value="abc"),patch.object(pool,"write_json_exclusive")):
        start = threading.active_count()
        state = random.getstate()
        for count in range(1,6):
            p = create(count)
            for e in range(10):
                require([packet["source_step"] for packet,_ in p.epoch(e)] == list(range(21*e+1,21*(e+1)+1)),
                        "Clock mismatch")
                if (e+1)%5==0:
                    p.assert_idle()
                    require(threading.active_count()==start, "Pump remained at validation")
                if e==4:
                    require(p.first_batch(5)[0]["source_step"] == 106, "Restore clock")
            require(len(p.history)==11, "Unrecorded epoch")
            p.close()
        p = create(4,150)
        for e in (142,143,144):
            require(len(list(p.epoch(e)))==21, "Mid-block resume")
        p.assert_idle()
        p.close()
        p = create()
        iterator = p.epoch(0)
        require(next(iterator)[0]["source_step"]==1, "Unexpected first packet")
        iterator.close()
        p.close()
        require(sum(item["consumed"] for item in p.history)==1 and len(p.history)==4
                and all(h["peak_reserved_bytes"]<=p.budget for h in p.history), "Cancellation or queue budget")
        p = create()

        def broken(e):
            raise ValueError("Injected producer failure")
            yield

        p.readers[1].epoch = broken
        rejects(list,p.epoch(0))
        p.close()
        require(start==threading.active_count() and random.getstate()==state, "Leaked thread or RNG")
    print("PASS 1 to 5 workers, 53 full epochs, restore index, VAL barriers, cancellation, producer failure")


def check_initial(path):
    data = verified(path,"INITIAL.json",INITIAL).read_bytes()
    with tarfile.open(verified(path,"run.tar.gz",PACKAGE),"r:gz") as ar:
        require(ar.getmember("INITIAL.json").isfile() and ar.extractfile("INITIAL.json").read()==data
                and ar.extractfile("exit").read().strip()==b"0", "Unverified E0 archive")
    receipts = json.loads(data)
    require(set(receipts)=={"42","142"}, "Seed coverage")
    for seed, r in receipts.items():
        require(set(r)==set(model.p5.ARMS) and all(v["seed"]==v["decoder_seed"]==int(seed)
                and v["prefix"] is None and v["recipe"]=="S" and v["native_adamw_signature_sha256"]==model.ADAMW_NATIVE
                and v["proto_fp32"] is True and v["semantic_precision"]==model.p5.SEMANTIC_FP32_POLICY
                for v in r.values()), "Role configuration")
        require(all(len({v[k] for v in r.values()})==1 for k in ("initial_native_sha256",
                "initial_native_state_sha256","post_native_cpu_rng_sha256"))
                and r["pcss"]["initial_projection_sha256"]==r["j1"]["initial_projection_sha256"]
                and r["j0"]["initial_projection_sha256"] is None
                and r["j0"]["initial_decoder_sha256"] is r["j1"]["initial_decoder_sha256"] is None,
                "Within-seed E0 mismatch")
    for k, value in dict(initial_native_state_sha256=model.NATIVE_42, initial_projection_sha256=model.PROJECTION_42,
                         initial_decoder_sha256=model.DECODER_42, post_native_cpu_rng_sha256=model.POST_NATIVE_42).items():
        require(receipts["42"]["pcss"][k]==value and len(receipts["142"]["pcss"][k])==64
                and receipts["142"]["pcss"][k]!=value, "Seed not reflected in E0: "+k)
    print("PASS archived six real initializations",sha256(path/"INITIAL.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial",type=Path)
    args = parser.parse_args()
    initialization()
    synthetic_pool()
    if args.initial:
        check_initial(args.initial)
