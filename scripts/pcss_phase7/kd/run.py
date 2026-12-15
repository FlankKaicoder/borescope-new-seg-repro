"""One metered Phase 7 B03P execution. No VAL reads or short-horizon accuracy decisions."""
import argparse
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from . import prefix
from .diagnose import ROSTER, decide
from .prefix import HOME


E000 = "bb500c357d95283f75e32b31a4afff15ddb527717d8286e1b848c40305f293c7"
ORDER = "32682d0336cc83633cc26f89d9d99c62e157a15b905469f299680fdc0b41fc37"


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["l1", "smoke", "formal", "resume"])
    cli.add_argument("--decision", type=Path, required=True)
    cli.add_argument("--decision-sha", required=True)
    cli.add_argument("--trial", default="smoke01")
    cli.add_argument("--l1", type=int, default=1, choices=range(1, 100))
    cli.add_argument("--l1-sha")
    cli.add_argument("--gate")
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--resume-sha")
    args = cli.parse_args()
    require(re.fullmatch(r"smoke[0-9]{2}", args.trial) and
            bool(args.l1_sha) == (args.stage != "l1") and
            bool(args.gate) == (args.stage in ("formal", "resume")) and
            bool(args.resume) == bool(args.resume_sha) == (args.stage == "resume"), "Invalid B03P options")
    return args


def verified_json(path, pin):
    require(path.resolve(strict=True) == path and sha256(path) == pin, "Missing pinned B03P evidence")
    return json.loads(path.read_bytes())


def resolution(args):
    path = args.decision
    require(path.parent.parent == HOME.parent and path.name == "DONE.json" and
            re.fullmatch("b03_diag_[0-9]{2}", path.parent.name), "Unexpected decision source")
    doc = verified_json(path, args.decision_sha)
    require(doc["status"] == "PASS_DIAGNOSTIC" and doc["task"] == "B03P" and
            doc["TEST"] == doc["VAL"] == doc["updates"] == 0 and doc["roster_sha256"] == ROSTER and
            all(sha256(Path(__file__).with_name(k+".py")) == doc["code"][k]
                for k in ("teacher", "roster", "diagnose")), "Stale teacher diagnostic")
    rows = verified_json(path.parent/"private_groups.json", doc["group_scores_sha256"])
    require(decide(doc["diagnostic"], rows, doc["decision"]["available_ram"]) == doc["decision"],
            "Teacher decision did not reproduce")
    return doc["decision"]["selected"]


def latest(args):
    found = []
    for directory in HOME.iterdir():
        if not prefix.segment(directory.name):
            continue
        require(directory.resolve(strict=True) == directory and not (directory/"DONE.json").exists(),
                "B03P already complete or unexpected recovery location")
        for path in directory.glob("state_????.json"):
            require(path.resolve(strict=True) == path, "Checkpoint receipt escaped")
            doc = json.loads(path.read_bytes())
            file = path.with_suffix(".pt")
            require(file.resolve(strict=True) == file and sha256(file) == doc["file_sha256"] and
                    int(file.stem.split("_")[-1]) == doc["update"] and doc["update"] in range(0, 2001, 100),
                    "Invalid recovery checkpoint")
            found.append((doc["update"], file, doc["file_sha256"]))
    require(found and max(found)[1:] == (args.resume, args.resume_sha), "Only latest checkpoint can be resumed")
    return max(found)[0]


def admission(args, size):
    from scripts.pcss_phase7.engine import downstream
    from scripts.pcss_phase7.engine.supervise import PIN
    require(HOME.resolve() == HOME and not (HOME/"TRANSFER.json").exists(), "B03P execution sealed")
    HOME.mkdir(exist_ok=True)
    policy = dict(task="B03P", arm="pre", assignment=downstream.SLOTS["B03P"], seed=42, arch="nano",
                  teacher_size=size, diagnosis=args.decision_sha, blocks=[0, 16], steps=2000, batch=32,
                  order=ORDER, initial=E000, lr=[1e-6, 1e-4, 1e-6], warmup=100, wd=.01, betas=[.9, .999],
                  teacher_sha256=prefix.PIN_TEACHER, coco_sha256=prefix.PIN_NANO, budget=PIN,
                  implementation=downstream.sources())
    probe, smoke = HOME/f"l1_{args.l1:02d}", HOME/args.trial
    if args.stage == "l1":
        require(not (HOME/"CLAIM.json").exists(), "B03P already charged")
        return probe, policy, 0, None
    l1 = verified_json(probe/"L1.json", args.l1_sha)
    require(l1["status"] == "PASS_L1" and l1["task"] == "B03P" and l1["update"]["update"] == 1
            and l1["enabled_gradients"] and l1["TEST"] == l1["VAL"] == 0 and
            l1["policy_sha256"] == digest(policy), "L1 identity")
    policy["l1_sha256"] = args.l1_sha
    if args.stage == "smoke":
        require(not (HOME/"CLAIM.json").exists(), "B03P already charged")
        return smoke, policy, 0, l1
    done = verified_json(smoke/"DONE.json", args.gate)
    require(done["status"] == "SMOKE_PASS" and done["task"] == "B03P" and done["resume_exact"]
            and done["policy_sha256"] == digest(policy) and done["TEST"] == done["VAL"] == 0
            and done["transfer"]["restored_p3_exact"] and done["transfer"]["smoke_excluded"]
            and done["final_update"] == 3 and sha256(smoke/"trace.jsonl") == done["trace_sha256"]
            and sha256(smoke/"smoke_prefix_only.pt") == done["transfer"]["transfer_sha256"]
            and verified_json(smoke/"resume_check.json", done["resume_sha256"])["same_update"],
            "Smoke transfer or recovery evidence")
    meta = verified_json(smoke/"state_0002.json", done["checkpoint_receipt_sha256"])
    require(sha256(smoke/"state_0002.pt") == meta["file_sha256"], "Smoke recovery state")
    if args.stage == "formal":
        charge = SimpleNamespace(task="B03P", arm="pre", trial=args.trial, gate=args.gate)
        minimum = 9*2**30+24*(meta["bytes"]+2**20)
        downstream.charge(charge, policy, minimum)
        return HOME/"formal", policy, 0, done
    claim = json.loads((HOME/"CLAIM.json").read_bytes())
    require(claim["policy_sha256"] == digest(policy) and claim["gate"] == args.gate
            and claim["trial"] == args.trial and claim["budget"] == PIN, "Resume authorization")
    update = latest(args)
    n = next(i for i in range(1, 100) if not (HOME/f"resume{i:02d}").exists())
    return HOME/f"resume{n:02d}", policy, update, done


def reopen(old, args, identity, student, opt, plan, bn0):
    """Allow an interrupted post-U2000 publication to be recovered without a new optimizer call."""
    import torch
    meta = json.loads(args.resume.with_suffix(".json").read_bytes())
    saved = torch.load(args.resume, weights_only=True, map_location="cpu")
    require(saved["protocol"] == identity and saved["update"] == 2000 and saved["next_lr"] is None and
            old.tree_hash(saved) == meta["content_sha256"] and torch.equal(saved["sample_order"], plan),
            "Final checkpoint scope changed")
    student.load_state_dict(saved["student"], strict=True)
    opt.load_state_dict(saved["optimizer"])
    old.restore_rng(saved["rng"])
    old.verify_state(student, opt, 2000, bn0)
    require(old.tree_hash(old.bundle(student, opt, identity, 2000, plan)) == meta["content_sha256"],
            "Final state restoration")


def execute(args, size, out, policy, start, gate, guard, clock):
    import torch
    from scripts.pcss_phase6b.distill import run as old
    from . import student as kd
    from .teacher import geometry_test

    old.configure()
    geometry_test()
    old.resource("start", start)
    plan = old.sample_order()
    require(old.tree_hash(plan) == ORDER and old.schedule(1) == 1e-6 and old.schedule(100) == 1e-4
            and old.schedule(2000) == 1e-6, "Training schedule")
    probe, smoke = args.stage == "l1", args.stage == "smoke"
    end = 1 if probe else 3 if smoke else 2000
    cache, inputs = kd.precompute(size, plan, probe=probe)
    old.resource("teacher_ready", start)
    with patch.object(old, "Student", lambda arch: kd.Student(arch, size)):
        student, opt = old.make_student("nano")
        source = old.tree_hash(student.transfer())
        require(source == E000 and len(student.transfer()) == 348, "COCO P3 initialization")
        bn0 = {k: int(v) for k, v in student.state_dict().items() if k.endswith(".num_batches_tracked")}
        require(bn0, "No tracked BN")
        old.verify_state(student, opt, 0, bn0)
        ident = dict(scope="B03P_FUSED_P3", arch="nano", policy_sha256=digest(policy), inputs=inputs,
                     initial=source, full_initial=old.tree_hash(student.state_dict()), order=ORDER,
                     torch=str(torch.__version__), numpy=str(old.np.__version__), cv2=str(old.cv2.__version__),
                     ultralytics=old.ultralytics.__version__, device=torch.cuda.get_device_name(0),
                     teacher_size=size, precision="FP32", transfer="model.0..16", loss="per-image mean 1-cosine")
        write_json_exclusive(out/"protocol.json", ident)
        if not (probe or smoke):
            require(gate["protocol"] == ident, "Teacher targets, device or initial state changed")
            if args.resume and start == 2000:
                reopen(old, args, ident, student, opt, plan, bn0)
            elif args.resume:
                del student, opt
                student, opt = old.resume(args.resume, args.resume_sha, ident, plan, bn0, start)
            else:
                old.checkpoint(out, student, opt, ident, 0, plan, bn0)
        if probe:
            # The first B32 images are already in the frozen first-batch order.
            local_plan = torch.arange(32).reshape(1, 32)
            row = old.step_once(student, opt, 1, local_plan, cache)
            row["batch_sha256"] = old.tree_hash(plan[0])
            old.verify_state(student, opt, 1, bn0)
            require(not any(guard.train.events.values()), "I/O guard")
            proof = dict(status="PASS_L1", task="B03P", TEST=0, VAL=0, update=row, enabled_gradients=True,
                         policy_sha256=digest(policy), initial=ident["full_initial"],
                         resources=old.resource("probe", 1), seconds=time.monotonic()-clock)
            print("PASS_L1", write_json_exclusive(out/"L1.json", proof)["sha256"], flush=True)
            return
        loop = time.monotonic()
        with (out/"trace.jsonl").open("x", encoding="utf-8") as trace:
            for step in range(start+1, end+1):
                row = old.step_once(student, opt, step, plan, cache)
                if step <= 3:
                    if smoke and step == 1:
                        require(row == gate["update"] and ident["full_initial"] == gate["initial"],
                                "L1 and Smoke initial step differ")
                    elif not smoke:
                        expected = (HOME/args.trial/"trace.jsonl").read_text().splitlines()[step-1]
                        require(row == json.loads(expected), "Formal update differs from Smoke")
                trace.write(json.dumps(row, allow_nan=False)+"\n")
                trace.flush()
                if step % 20 == 0 or smoke:
                    print("CREDIT", step, row["loss"], flush=True)
                    old.resource("progress", step)
                if (smoke and step == 2) or step % 100 == 0:
                    os.fsync(trace.fileno())
                    anchor = old.checkpoint(out, student, opt, ident, step, plan, bn0)
            os.fsync(trace.fileno())
        torch.cuda.synchronize()
        completed = time.monotonic()
        old.verify_state(student, opt, end, bn0)
        state_hash = old.tree_hash(old.bundle(student, opt, ident, end, plan))
        recovery_pin = None
        if smoke:
            del student, opt
            old.random.random()
            old.np.random.random()
            torch.rand(1)
            torch.rand(1, device=old.DEVICE)
            student, opt = old.resume(out/"state_0002.pt", anchor, ident, plan, bn0, 2)
            replay = old.step_once(student, opt, 3, plan, cache)
            old.verify_state(student, opt, 3, bn0)
            require(replay == row and old.tree_hash(old.bundle(student, opt, ident, 3, plan)) == state_hash,
                    "U003 did not reproduce after U002 recovery")
            recovery_pin = write_json_exclusive(out/"resume_check.json", dict(same_update=True,
                step=3, state_sha256=state_hash, checkpoint_sha256=anchor, perturbed_rng=True))["sha256"]
        transfer = kd.transfer(out, student, source, smoke)
    require(not any(guard.train.events.values()), "I/O guard")
    result = dict(status="SMOKE_PASS" if smoke else "FORMAL_COMPLETE", task="B03P", protocol=ident,
                  policy_sha256=digest(policy), gate=args.gate, TEST=0, VAL=0, start_update=start, final_update=end,
                  resume_exact=True, resume_sha256=recovery_pin, replayed_updates=int(smoke),
                  checkpoint_receipt_sha256=sha256(out/"state_0002.json") if smoke else None,
                  state_sha256=state_hash, trace_sha256=sha256(out/"trace.jsonl"), transfer=transfer,
                  resources=old.resource("complete", end), seconds=time.monotonic()-clock,
                  setup_seconds=loop-clock, update_loop_seconds=completed-loop, resumed_sha256=args.resume_sha,
                  lease=os.environ["P7_TOKEN"])
    receipt = write_json_exclusive(out/"DONE.json", result)["sha256"]
    if not smoke:
        write_json_exclusive(HOME/"TRANSFER.json", dict(source=out.name, receipt_sha256=receipt,
                                                        prefix_sha256=transfer["transfer_sha256"]))
        require(prefix.binding()["sha256"] == transfer["transfer_sha256"], "Downstream transfer identity")
    print(result["status"], receipt, transfer["transfer_sha256"], flush=True)


def main():
    from scripts.pcss_phase7.engine.native import check_lease
    from scripts.pcss_phase6b.b02.isolation import train_io
    from tools.pcss_v04.pilot_run import set_scratch
    check_lease()
    args = parser()
    clock = time.monotonic()
    size = resolution(args)
    out, policy, start, gate = admission(args, size)
    out.mkdir()
    write_json_exclusive(out/"POLICY.json", policy)
    os.chdir(set_scratch(out)/"tmp")
    guard = train_io(HOME)
    with guard.scope():
        execute(args, size, out, policy, start, gate, guard, clock)


if __name__ == "__main__":
    main()
