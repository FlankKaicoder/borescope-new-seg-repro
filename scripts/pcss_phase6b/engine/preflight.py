"""Dry initialization and exact historical E200 four-pass validation through the new observer."""
import argparse
import gc
import os
from pathlib import Path
import shutil
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.pcss_v04 import pilot_run

HISTORICAL = Path("/root/p5h200_y26_seed42_20261210_r3/formal/j0")
CHECKPOINT = "c5ca6d581bfdc42136dba78fb3f0b49391e7bd03d5b837e94271c987dd6bdac0"
MASTER_VAL = "7807d14a0071e4d13831055555380781dbb898d882faeeabc228cb72a8a7a073"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    require(out.resolve()==out and out.parent.name=="p6final_20261214" and out.name.startswith("b06_engine"), "Scope")
    out.mkdir()
    owned = out/"j0"
    owned.mkdir()
    os.chdir(pilot_run.set_scratch(owned)/"tmp")
    import torch
    import torchvision
    from .initialize import initialize
    from .evaluation import Validation, verify_epoch
    from tools.pcss_phase5.run import profile, approved_val
    from tools.pcss_phase5.runtime import restore
    cfg = profile()
    frozen, evaluator = approved_val(cfg)
    guard = pilot_run.PilotIO(owned,frozen)
    rows = {}
    with guard.scope():
        for seed in (142,42):
            identities = {}
            for arm in ("j0","j1","pcss"):
                adapter, identity = initialize(arm,dict(cfg,seed=seed,decoder_seed=seed,recipe="S",prefix=None))
                identities[arm] = identity
                del adapter
                gc.collect()
                torch.cuda.empty_cache()
            require(len({r["initial_native_state_sha256"] for r in identities.values()})==1
                    and identities["pcss"]["initial_projection_sha256"]==identities["j1"]["initial_projection_sha256"]
                    and identities["j0"]["initial_projection_sha256"] is None,"Cross-arm initialization")
            rows[str(seed)] = identities
            print("init",seed,identities["j0"]["initial_native_state_sha256"],flush=True)
        require(rows["42"]["j0"]["initial_native_sha256"]!=rows["142"]["j0"]["initial_native_sha256"], "Seed ignored")
        write_json_exclusive(owned/"INITIAL.json",rows)
        check = pilot_run.json_read(HISTORICAL/"checkpoints/E200.receipt.json")
        require(check["sha256"]==CHECKPOINT and check["epoch"]==200, "Historical J0")
        adapter, _ = initialize("j0",dict(cfg,recipe="A0",prefix=None))
        restored = restore(HISTORICAL,adapter,pilot_run.json_read(HISTORICAL/"START.json")["bindings"],check)
        (owned/"checkpoints").mkdir()
        dest = owned/check["file"]
        with (HISTORICAL/check["file"]).open("rb") as inp,dest.open("xb") as f:
            shutil.copyfileobj(inp,f)
        require(sha256(dest)==CHECKPOINT,"Copy differs")
        binding = dict(arm_id="j0",seed=42,stage="frozen_replay",approval_sha256=digest(rows),
                       prediction_view="one_to_many")
        runner = Validation(output=owned/"val", scratch=owned/"val_runtime", frozen=frozen, guard=guard,bindings=binding)
        results = runner.run_epoch(adapter,epoch=200,checkpoint_path=dest,role_state_sha256=check["role_state_sha256"])
        refs = {}
        for k, ref in results.items():
            data = pilot_run.json_read(pilot_run.verify_file(owned,ref))
            refs[k] = data["evaluation_sha256"]
        require(len(refs)==4 and refs["MASTER_STANDARD"]==MASTER_VAL,"Original MASTER receipt")
        usage = verify_epoch(owned,200,deep=True)
        require(not guard.train.events["blocked_TEST"] and not guard.cpu.events["blocked_TEST"],"Guard")
        write_json_exclusive(owned/"VERIFIED.json",dict(status="PASS",optimizer_steps=0,TEST=0,
                             checkpoint=restored,evaluator=digest(evaluator),predictions=usage,receipts=refs))
        print("PASS",usage["bytes"])


if __name__=="__main__":
    main()
