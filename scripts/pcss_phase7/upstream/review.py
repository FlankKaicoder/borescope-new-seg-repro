"""Windows verification of P2000 gate receipts and archived epochs. No model deserialization."""

import json
import math
from pathlib import Path
from statistics import fmean

from scripts.pcss_phase6b.p00.archive import digest, load_bytes, require
from tools.exp18.common import digest as semantic
from ..d02 import audit, plan, recovery, transfer, volume
from ..kd import prefix
from ..preflight import OUT, P7, PINS
from ..storage import pre, scope

BUFFER = "2885b915004a587a8361983e359db7811274d557beda84caf25a311160f70efb"
TARGET = "f9235680137b3c319ecc983f7e55f1f28f7be15c1680131db45062581f6d712d"
IMAGES = "95aceeae280bd5e2b62ea3c2ebcc6f404a108947b49d662f47c3a76ee106518f"


class Restored(pre._Reader):
    """Use recovered receipts and checked PT inventory hashes, never paths from the server."""

    def __init__(self, task, root, rows):
        self.task, self.root = task, root
        self.rows = {r["relative"]: r for r in rows}
        for name, row in self.rows.items():
            if not name.endswith(".pt"):
                raw = load_bytes(root/name)
                require(len(raw) == row["bytes"] and digest(raw) == row["sha256"], "Changed restored member")

    def read(self, name):
        require(not name.endswith(".pt") and name in self.rows, "Outside archive metadata")
        raw = load_bytes(self.root/name)
        require(digest(raw) == self.pin(name), "Restored file changed")
        return raw

    def pin(self, name):
        return self.rows[name]["sha256"]


def check_policy(a, policy):
    require(policy["task"] == a.task and policy["assignment"] == pre.TASKS[a.task]
            and policy["seed"] == 42 and policy["implementation"]["bundle"] == a.lease["bundle"]
            and policy["implementation"]["protocol"] == scope.PIN
            and policy["betas"] == [.9, .999] and policy["lr"] == [1e-6, 1e-4, 1e-6], "Training policy")
    if a.task == "B03P":
        decision = json.loads(load_bytes(OUT/"b03/diag01/DECISION.json"))
        require(policy["teacher_size"] == decision["decision"]["selected"] in (560,1120)
                and policy["diagnosis"] == decision["proof"] == a.command["--decision-sha"]
                and policy["arm"] == "pre" and policy["blocks"] == [0,16] and policy["arch"] == "nano"
                and policy["steps"] == 2000 and policy["batch"] == 32 and policy["order"] == pre.ORDER
                and policy["teacher_sha256"] == prefix.PIN_TEACHER and policy["coco_sha256"] == prefix.PIN_NANO
                and policy["initial"] == pre.COCO_P3 and policy["budget"] == scope.PIN
                and policy["warmup"] == 100 and policy["wd"] == .01, "KD policy")
    else:
        require(policy["initial"] == plan.INITIAL and policy["weights"] == plan.WEIGHTS
                and policy["trial"] == a.trial and policy["storage"] == volume.route(a.task)
                and policy["commit"] == a.command["--commit"] and policy["split"] == "TRAIN"
                and policy["strategy"] == ("A_only" if a.task == "D02AP" else "A_minus_stopgrad_N")
                and policy["population"] == plan.PIN and policy["prefix"] == PINS["B05"][1]
                and policy["updates"] == 2000 and policy["optimizer"] == "AdamW" and policy["clip"] == 10
                and policy["trainable"] == list(transfer.ALLOWED)+["pcss_decoder."] and policy["moments"] == "A_only"
                and policy["roi"] == [16,16] and policy["decoder"] == [64,32,7] and policy["factor"] == 1.3
                and policy["foreground"] == list(plan.CLASSES) and policy["l1_packets"] == list(plan.L1)
                and policy["warm"] == 100 and policy["decay"] == .01 and not policy["tf32"]
                and policy["dtype"] == "FP32" and policy["TEST"] == policy["VAL"] == 0, "D02 policy")


def check_receipt(a, doc, policy):
    check_policy(a, policy)
    require(doc["task"] == a.task and doc["VAL"] == doc["TEST"] == 0
            and doc["policy_sha256" if a.task == "B03P" else "policy"] == semantic(policy), "Result binding")
    if not (a.stage == "l1" and a.task == "B03P"):
        require(doc["lease"] == a.lease["begin"], "Result from another lease")
    if a.stage == "l1":
        require(doc["status"] == "PASS_L1", "Missing L1 result")


def kd_protocol(cfg, policy, l1):
    inputs = cfg["inputs"]
    require(cfg["scope"] == "B03P_FUSED_P3" and cfg["precision"] == "FP32" and cfg["transfer"] == "model.0..16"
            and cfg["initial"] == pre.COCO_P3 and cfg["order"] == pre.ORDER and scope.is_sha(cfg["full_initial"])
            and cfg["teacher_size"] == policy["teacher_size"] == inputs["size"]
            and cfg["policy_sha256"] == semantic(policy) and inputs["train_images"] == (32 if l1 else 668)
            and inputs["teacher_frozen"] and inputs["teacher_buffers"] == BUFFER and inputs["min_per_image"] > 0
            and all(scope.is_sha(inputs[n]) for n in ("images_sha256", "target_sha256", "mask_sha256")),
            "KD teacher, FP32 or geometry")
    if not l1:
        require(inputs["images_sha256"] == IMAGES and (inputs["size"] != 560 or inputs["target_sha256"] == TARGET),
                "Frozen KD targets")


def kd_gate(a, r, p, doc, previous):
    cfg = r.doc("protocol.json")
    l1 = a.stage == "l1"
    kd_protocol(cfg, p, l1)
    result = dict(teacher_size=p["teacher_size"], diagnosis=p["diagnosis"], initial=cfg["full_initial"],
                  targets=cfg["inputs"]["target_sha256"], images=cfg["inputs"]["train_images"])
    if l1:
        pre._kd_trace([doc["update"]], 1)
        require(doc["enabled_gradients"] and doc["initial"] == cfg["full_initial"]
                and "l1_sha256" not in p, "KD L1 gradients")
        return dict(**result, first=semantic(doc["update"]), disposable_steps=1)
    rows = r.trace("trace.jsonl")
    pre._kd_trace(rows, 1)
    checkpoint = r.doc("state_0002.json")
    proof = r.doc("resume_check.json")
    trans = doc["transfer"]
    require(doc["status"] == "SMOKE_PASS" and doc["start_update"] == 0 and doc["final_update"] == len(rows) == 3
            and doc["protocol"] == cfg and doc["gate"] is None and doc["trace_sha256"] == r.pin("trace.jsonl")
            and doc["resume_exact"] and doc["replayed_updates"] == 1 and proof["step"] == 3
            and proof["same_update"] and proof["perturbed_rng"] and proof["state_sha256"] == doc["state_sha256"]
            and checkpoint["update"] == 2 and checkpoint["file_sha256"] == proof["checkpoint_sha256"]
            and doc["checkpoint_receipt_sha256"] == r.pin("state_0002.json")
            and doc["resume_sha256"] == r.pin("resume_check.json")
            and previous["first"] == semantic(rows[0]) and previous["initial"] == cfg["full_initial"]
            and previous["policy"] == semantic({k:v for k,v in p.items() if k != "l1_sha256"})
            and trans["restored_p3_exact"] and trans["smoke_excluded"] and trans["retained_other_tensors"]
            and trans["transfer_sha256"] == a.export and trans["transferred_keys"] == 348
            and trans["teacher_size"] == p["teacher_size"] and trans["source_prefix_sha256"] == pre.COCO_P3
            and trans["prefix_sha256"] != pre.COCO_P3, "KD Smoke replay or transfer")
    r.payload("state_0002.pt", checkpoint["file_sha256"], checkpoint["bytes"])
    r.payload("smoke_prefix_only.pt", a.export)
    return dict(**result, prefix=a.export, checkpoint_bytes=checkpoint["bytes"], disposable_steps=3, replayed=1,
                state=doc["state_sha256"], recovery=doc["resume_sha256"],
                system_required=9*2**30+24*(checkpoint["bytes"]+2**20))


def kd_history(r, execution):
    """Ignore only the uncommitted end of an interrupted segment. No duplicate optimizer credits."""
    rows = []
    for session in pre.folders("B03P", execution["last"]):
        part = r.trace(session+"/trace.jsonl", complete=session == execution["last"])
        pre._kd_trace(part, len(rows)+1)
        upto = max((i for i,s in zip(pre.POINTS, execution["owners"], strict=True) if s == session),
                   default=len(rows))
        require(len(rows) <= upto <= len(rows)+len(part), "Missing committed KD steps")
        rows.extend(part[:upto-len(rows)])
    require(len(rows) == 2000, "KD update budget")
    windows = []
    for end in range(100,2001,100):
        block = rows[end-100:end]
        windows.append(dict(task="B03P", start=end-99, end=end, valid_points=sum(i["valid_points"] for i in block),
                            **{k:fmean(i[k] for i in block) for k in ("loss","backbone_grad","projection_grad")}))
    return windows


def kd_formal(a, r, info, claim, p, doc):
    execution = pre._kd(r, a.probe, a.trial, claim, p, r.doc(a.probe+"/L1.json"))
    cfg = doc["protocol"]
    kd_protocol(cfg, p, False)
    require(execution == info and doc["transfer"]["transfer_sha256"] == a.export
            and (a.operation == "resume") == (execution["last"] != "formal"), "KD formal execution")
    if a.operation == "resume":
        step = doc["start_update"]
        owner = execution["owners"][pre.POINTS.index(step)]
        path = f"{owner}/state_{step:04d}.pt"
        require(a.command["--resume"] == f"{P7}/B03P/{path}" and r.pin(path) == a.command["--resume-sha"]
                == doc["resumed_sha256"], "KD restart boundary")
    results = dict(teacher_size=p["teacher_size"], diagnosis=p["diagnosis"], initial=cfg["full_initial"],
                   targets=cfg["inputs"]["target_sha256"], frames=2000*32, prefix=a.export,
                   transferred_keys=348, final_state=doc["state_sha256"], last_segment_seconds=doc["seconds"],
                   last_segment_loop_seconds=doc["update_loop_seconds"])
    return results, kd_history(r, execution)


def d02_chain(r, folder, rows, doc, owners, smoke):
    previous = None
    for i, owner in zip(volume.SMOKE if smoke else pre.POINTS, owners, strict=True):
        name = f"{folder}checkpoints/U{i:04d}.json"
        ck = r.doc(name)
        start = f"{folder}{owner}/START.json"
        limits = r.doc(start)["mounts"]
        path = f"{owner}/U{i:04d}.pt"
        origin = dict(system_dev=limits["system_dev"], data_dev=limits["data_dev"], start_sha256=r.pin(start))
        require(ck["file"] == path and ck["step"] == i and ck["previous"] == previous
                and ck["history"] == semantic(rows[:i]) and ck["population"] == pre._cohort(rows[:i])
                and ck["policy"] == doc["policy"] and scope.is_sha(ck["state"]) and ck["origin"] == origin
                and origin["system_dev"] != origin["data_dev"] and 0 < ck["bytes"] <= limits["allowance"]
                and limits["physical"] == volume.roots(r.task)[1]+"/"+(r.root.name if smoke else "formal")+"/"+owner,
                "D02 checkpoint chain")
        if not smoke:
            require(r.rows[start]["device"] == origin["system_dev"]
                    and r.rows[folder+path]["device"] == origin["data_dev"], "Changed D02 mount")
        r.payload(folder+path, ck["sha256"], ck["bytes"])
        previous = r.pin(name)
    require(previous == doc["latest"], "Incomplete D02 checkpoints")
    return ck


def d02_gate(a, r, p, doc, previous):
    stream = json.loads(load_bytes(OUT/"d02/metadata01.json"))["positions"]
    init, start = r.doc("s01/INITIAL.json"), r.doc("s01/START.json")
    model = init["model"]
    require(doc["stage"] == start["stage"] == a.stage and doc["session"] == "s01" and not start["resume"]
            and doc["seed"] == 42 and not any(doc["guard"].values()) and stream["schedule"] == plan.PIN
            and doc["document"] == r.pin("POLICY.json") and doc["policy"] == start["policy"] == init["policy"]
            and doc["lease"] == start["lease"] == init["lease"] and init["population"] == stream
            and init["identity"] == doc["identity"] == semantic(model) and model["initial"] == plan.INITIAL,
            "D02 TRAIN or E000")
    pre._io(r, "s01/in", stream)
    l1 = a.stage == "l1"
    rows = doc["rows"] if l1 else r.trace("steps.jsonl")
    for i, row in enumerate(rows, 1):
        require(row["adamw_calls"] == int(not l1) and row["update"] == (1 if l1 else i)
                and sum(row["labels"]) == row["rois"] > 0 and row["empty_foreground"] == 0
                and row["rois"] <= row["foreground"] <= row["valid"] <= row["rois"]*256
                and row["normal_used"] == (row["normal_slots"] if a.task == "D02NP" else 0)
                and math.isclose(row["lr"], pre._lr(row["update"]), abs_tol=1e-16)
                and math.isclose(row["loss"], row["ce"]+row["dice"], rel_tol=1e-6)
                and all(math.isfinite(row[k]) and row[k] > 0 for k in
                        ("loss","grad","decoder_grad","proto_grad","first_grad","p3_grad")), "D02 measurement")
    result = dict(identity=doc["identity"], stream=semantic(stream), peak_allocated=doc["peak_allocated"],
                  peak_reserved=doc["peak_reserved"], strategy=p["strategy"])
    if l1:
        stress = [dict(step=x["source"], rois=x["rois"], sources=x["normal_slots"]) for x in rows]
        require(stress == stream["qualifying_stress"] and doc["updates"] == 0 and doc["population"] == stream
                and [x["source"] for x in rows] == list(plan.L1) and "l1" not in p, "Stress packets")
        return dict(**result, measurements=stress, disposable_steps=0)
    pre._io(r, "s01/restart", stream)
    latest = d02_chain(r, "", rows, doc, ["s01"]*3, True)
    trans, proof = doc["transfer"], r.doc("RESUME.json")
    require(doc["status"] == "PASS_D02" and doc["effective_updates"] == len(rows) == 3 and doc["formal_updates"] == 0
            and doc["population_actual"] == pre._cohort(rows) and doc["population"] == plan.PIN
            and doc["identity"] == p["identity"] == previous["identity"] and p["stream"] == stream
            and semantic({k:v for k,v in p.items() if k not in ("l1","identity","stream")}) == previous["policy"]
            and [x["source"] for x in rows] == [4,5,6] and doc["steps"] == r.pin("steps.jsonl")
            and doc["e0"] == r.doc("checkpoints/U0000.json")["state"]
            and doc["first3_rows"] == semantic(pre._fixed(rows)) and doc["recovery"] == r.pin("RESUME.json")
            and proof["checkpoint"] == r.pin("checkpoints/U0002.json") and proof["perturbed_rng"]
            and proof["replay_calls"] == 1 and proof["independently_loaded_source"] == 6
            and proof["status"] == "PASS" and proof["trace"] == rows[-1]["receipt"]
            and proof["direct"] == proof["restored"] == latest["state"] == doc["first3_state"]
            and doc["smoke_rejected"] and trans["sha256"] == doc["prefix"] == r.pin("smoke_prefix_only.pt")
            and trans["source"] == model["before"] != trans["result"] and trans["protected"] == model["frozen"]
            and trans["tensors"] == 500 and trans["policy"] == doc["policy"] and trans["stage"] == "smoke"
            and trans["task"] == a.task and trans["updates"] == 3, "D02 Smoke replay or transfer")
    size = volume.allowance(latest["bytes"])
    return dict(**result, disposable_steps=3, replayed=1, state=latest["state"], first3=doc["first3_rows"],
                recovery=doc["recovery"], prefix=doc["prefix"], checkpoint_bytes=latest["bytes"],
                system_required=volume.SYSTEM_MIN, data_required=volume.DATA_MIN+22*size)


def d02_formal(a, r, info, claim, p, doc, smoke, population):
    report, windows, done = audit.verify_arm(a.task, r.root/"formal", a.pin, *population)
    rows = r.trace("formal/steps.jsonl")
    latest = d02_chain(r, "formal/", rows, doc, info["owners"], False)
    session = "formal/"+info["last"]+"/"
    start, model = r.doc(session+"START.json"), r.doc(session+"INITIAL.json")["model"]
    trans = done["transfer"]
    require(doc == done and doc["session"] == info["last"] and doc["lease"] == start["lease"]
            and start["resume"] == a.command.get("--resume-pin") and start["stage"] == a.operation
            and trans["source"] == model["before"] != trans["result"] and trans["protected"] == model["frozen"]
            and trans["tensors"] == 500 and not doc["smoke_rejected"] and trans["stage"] == "formal"
            and trans["sha256"] == r.pin("formal/prefix_final.pt") and p["identity"] == semantic(model)
            and r.doc("formal/FIRST3.json")["gate"] == claim["gate"]
            and smoke["state"] == doc["first3_state"] and smoke["first3"] == doc["first3_rows"]
            and pre._fixed(rows[:3]) == pre._fixed(r.trace(a.trial+"/steps.jsonl")), "D02 continuation")
    report.update(transferred_keys=500, final_state=latest["state"], strategy=p["strategy"], classes=doc["classes"])
    return report, windows
