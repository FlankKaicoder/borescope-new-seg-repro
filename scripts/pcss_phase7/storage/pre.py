"""Closed, TRAIN-only P2000 inventories. No GPU, ML package, pickle execution or release permit."""

import json
import math
from pathlib import Path
import pickletools
import re
import zipfile

from scripts.pcss_phase6b.p00.archive import guarded, load_bytes, require
from scripts.pcss_phase6b.rotation.transfer import LIMIT
from tools.exp18.common import digest as semantic
from . import scope

SCHEMA = "P7_UPSTREAM_V1"
TASKS = {s["id"]: s for s in json.loads(load_bytes(scope.BUDGET))["slots"] if s["arm"] == "pre"}
SCHEDULE = "9dd21c8299d52d3fb74183e3c049d6a41b2a0d65d43ac96542942103ae0ad2c2"
INITIAL = "2e972d1055f7ab703d9cd428e2c25faf81f98f04be1023bed7723e000777d71f"
COCO_P3 = "bb500c357d95283f75e32b31a4afff15ddb527717d8286e1b848c40305f293c7"
ORDER = "32682d0336cc83633cc26f89d9d99c62e157a15b905469f299680fdc0b41fc37"
HISTOGRAM = [848, 1563, 2259, 2477, 959, 2630]
POINTS = list(range(0, 2001, 100))


def identity(task, trial, l1):
    require(task in ("B03P", "D02AP", "D02NP") and TASKS[task]["kind"] == "P2000"
            and TASKS[task]["seed"] == 42 and re.fullmatch(r"smoke[0-9]{2}", trial)
            and type(l1) is int and 1 <= l1 <= 99 and int(trial[-2:]) > 0
            and (task == "B03P" or int(trial[-2:]) == l1), "P2000 task or gate")
    return f"l1_{l1:02d}"


def pt_zip(z, task, name):
    """Inspect the P2000 container and serialized string keys without loading any Python object."""
    require(task in TASKS and isinstance(name, str) and ".." not in name and "\\" not in name, "P2000 member")
    entries = z.infolist()
    paths = [item.filename for item in entries]
    require(len(paths) == len(set(paths)) and "archive/data.pkl" in paths
            and all(re.fullmatch(r"archive/(?:data\.pkl|version|byteorder|\.format_version|"
                                 r"\.storage_alignment|\.data/serialization_id|data/[0-9]+)", p)
                    for p in paths) and all(item.compress_type == zipfile.ZIP_STORED for item in entries)
            and z.read("archive/version").strip().isdigit() and z.read("archive/byteorder").strip() == b"little",
            "Unexpected serialized container")
    ids = sorted(int(p.rsplit("/", 1)[-1]) for p in paths if p.startswith("archive/data/"))
    require(ids and ids == list(range(len(ids))), "Missing tensor storage")
    values = {value for op, value, _ in pickletools.genops(z.read("archive/data.pkl"))
              if op.name in ("BINUNICODE", "SHORT_BINUNICODE", "UNICODE", "BINUNICODE8")}
    require({str(i) for i in ids} <= values, "Missing persistent IDs")
    kd = task == "B03P"
    smoke = name.startswith("smoke")
    if name.endswith(("prefix_final.pt", "smoke_prefix_only.pt")):
        require(re.fullmatch(r"smoke[0-9]{2}/smoke_prefix_only\.pt|(?:formal|resume[0-9]{2})/prefix_final\.pt", name)
                and not values.intersection({"optimizer", "student_state", "rng", "project.weight"})
                and not any(k.startswith(("pcss_decoder.", "region_projection.")) for k in values), "Foreign export")
        needed = {"format", "task", task, "seed", "updates"}
        if kd:
            needed.update({"P7_B03P_FUSED_P3_V1", "state_dict", "prefix_sha256", "source_prefix_sha256",
                           "teacher_sha256", "coco_sha256", "SMOKE_ONLY" if smoke else "FINAL"})
            prefixes = tuple(f"model.{i}." for i in range(17))
        else:
            needed.update({"P7_D02_FROZEN_PREFIX_V1", "values", "policy", "before", "after", SCHEDULE,
                           INITIAL, "smoke" if smoke else "formal", "model.23.proto.cv2.conv.weight"})
            prefixes = tuple(f"model.{i}." for i in range(23)) + tuple(
                "model.23.proto."+k+"." for k in ("feat_refine", "feat_fuse", "cv1", "upsample", "cv2"))
        names = {k for k in values if k.startswith("model.")}
        # Independent T02 topology. Both native sets are plain dicts of cloned CPU tensors, with no aliases.
        native_keys = ("b878f9914d3a7852450c63423a86b81012a54b6447f78375ecbfe43164870709" if kd else
                       "7d8e8c4017a248ef6551df9113846e8aec4af79efd474221b262596f9f6061a4")
        require(len(names) == len(ids) == (348 if kd else 500) and semantic(sorted(names)) == native_keys
                and all(k.startswith(prefixes) for k in names), "Export escaped native subset")
    else:
        rule = (r"(?:formal|smoke[0-9]{2}|resume[0-9]{2})/state_[0-9]{4}\.pt" if kd else
                r"(?:formal|smoke[0-9]{2})/s[0-9]{2}/U[0-9]{4}\.pt")
        require(re.fullmatch(rule, name), "Unknown state")
        needed = {"protocol", "student", "optimizer", "rng", "update", "next_lr", "sample_order",
                  "python", "numpy", "cpu", "cuda", "state", "param_groups", "model.0.conv.weight"}
        if kd:
            needed.update({"B03P_FUSED_P3", "project.weight", "teacher_size", "policy_sha256", ORDER, COCO_P3})
        else:
            needed.update({"history", "signature", "initial", SCHEDULE, "model.23.proto.cv2.conv.weight",
                           "pcss_decoder.0.weight", "pcss_decoder.2.weight"})
        if not name.endswith("0000.pt"):
            needed.update({"exp_avg", "exp_avg_sq", "step"})
    require(needed <= values, "Missing P2000 tensor or metadata")
    return len(ids)


def folders(task, last):
    if task == "B03P":
        require(last == "formal" or re.fullmatch("resume[0-9]{2}", last) and last != "resume00", "KD session")
        count = 0 if last == "formal" else int(last[-2:])
        return ["formal"] + [f"resume{i:02d}" for i in range(1, count+1)]
    require(re.fullmatch("s[0-9]{2}", last) and last != "s00", "D02 session")
    return [f"s{i:02d}" for i in range(1, int(last[-2:])+1)]


def io_names(root):
    return {root+"/"+s for s in ("SPEC.json", "STREAM.json", "WORKER.json")}


def roster(task, trial, l1, execution):
    """Derive only the exact supported names, including the committed session for each checkpoint."""
    probe = identity(task, trial, l1)
    owners = execution["owners"]
    sessions = folders(task, execution["last"])
    require(len(owners) == len(POINTS) and set(owners) <= set(sessions) and owners[0] == sessions[0]
            and sorted(owners, key=sessions.index) == owners, "Checkpoint session sequence")
    names = {"CLAIM.json", probe+"/L1.json", probe+"/POLICY.json",
             trial+"/DONE.json", trial+"/POLICY.json", trial+"/smoke_prefix_only.pt"}
    if task == "B03P":
        require(set(execution) == {"last", "owners"}, "Unexpected KD metadata")
        names.update({"TRANSFER.json", probe+"/protocol.json", trial+"/protocol.json", trial+"/trace.jsonl",
                      trial+"/resume_check.json", trial+"/state_0002.json", trial+"/state_0002.pt",
                      sessions[-1]+"/DONE.json", sessions[-1]+"/prefix_final.pt"})
        for session in sessions:
            names.update(session+"/"+k for k in ("POLICY.json", "protocol.json", "trace.jsonl"))
        states = [f"{owner}/state_{i:04d}.pt" for owner, i in zip(owners, POINTS, strict=True)]
        names.update(n[:-3]+".json" for n in states)
        prefix = sessions[-1]+"/prefix_final.pt"
    else:
        require(set(execution) == {"last", "owners", "pools", "progress"}, "Unexpected D02 metadata")
        names.update({"formal/POLICY.json", "formal/DONE.json", "formal/FIRST3.json",
                      "formal/steps.jsonl", "formal/prefix_final.pt", trial+"/RESUME.json", trial+"/steps.jsonl"})
        for root in (probe, trial):
            names.update(root+"/s01/"+k for k in ("START.json", "INITIAL.json"))
            names.update(io_names(root+"/s01/in"))
        names.update(io_names(trial+"/s01/restart"))
        for i in (0, 2, 3):
            names.update({f"{trial}/checkpoints/U{i:04d}.json", f"{trial}/s01/U{i:04d}.pt"})
        for session in sessions:
            names.update("formal/"+session+"/"+k for k in ("START.json", "INITIAL.json"))
        for key in ("pools", "progress"):
            s = execution[key]
            require(s == sorted(set(s)) and set(s) <= set(sessions) and owners[-1] in s, "Incomplete replay evidence")
        for session in execution["progress"]:
            names.add("formal/"+session+"/progress.jsonl")
        for session in execution["pools"]:
            root = "formal/"+session+"/in"
            names.add(root+"/POOL.json")
            for i in range(5):
                names.update(io_names(root+f"/p{i}"))
        names.update(f"formal/checkpoints/U{i:04d}.json" for i in POINTS)
        states = [f"formal/{owner}/U{i:04d}.pt" for owner, i in zip(owners, POINTS, strict=True)]
        prefix = "formal/prefix_final.pt"
    names.update(states)
    protected = dict(initial=states[0], recovery=states[-2:], final=states[-1], prefix=prefix,
                     release_allowed=False)
    return sorted(names), protected


def original_roots(plan):
    """Physical roots for Windows publication. The archive uses POSIX paths on both hosts."""
    task = plan["task"]
    require(task in TASKS and plan["base"] == scope.ROOT+"/"+task and plan["arm"] == "pre", "Archive roots")
    if task == "B03P":
        return plan["base"]
    from ..d02 import volume
    return "|".join(volume.roots(task))


def _base(task, name):
    if task == "B03P":
        return scope.ROOT+"/"+task
    from ..d02 import volume
    return volume.physical(task, name).removesuffix("/"+name)


def expected(plan, task, arm):
    base = f"{scope.ROOT}/{task}"
    require(plan["type"] == "pre" and plan["schema"] == SCHEMA and plan["task"] == task
            and arm == plan["arm"] == "pre" and plan["seed"] == 42 and plan["base"] == base
            and plan["budget"] == scope.PIN and plan["torch_cpu_epochs"] == [] and not plan["e2e"]
            and scope.is_sha(plan["claim_sha256"]), "Unrecognized P2000 inventory")
    names, protected = roster(task, plan["trial"], plan["l1"], plan["execution"])
    rows = plan["members"]
    require([r["relative"] for r in rows] == names and plan["protection"] == protected
            and {r["relative"]: r["sha256"] for r in rows}["CLAIM.json"] == plan["claim_sha256"],
            "P2000 membership or protection changed")
    seen, devices = set(), {}
    for m in rows:
        path = _base(task, m["relative"])
        key = m["device"], m["inode"]
        require(devices.setdefault(path, m["device"]) == m["device"] and key not in seen
                and m["server_path"] == path+"/"+m["relative"] == "/"+m["member"]
                and scope.is_sha(m["sha256"]) and m["nlink"] == 1 and 0 <= int(m["mode"], 8) <= 0o777
                and 0 <= m["bytes"] < LIMIT and (m["bytes"] > 0 or m["relative"].endswith(
                    ("/trace.jsonl", "/progress.jsonl"))), "Invalid upstream member identity")
        seen.add(key)
    require(set(devices) == set(original_roots(plan).split("|")) and len(set(devices.values())) == len(devices),
            "P2000 missing or overlapping devices")
    return names


class _Physical:
    """The existing P6 framed sender opens only owner / logical_name."""

    def __init__(self, task):
        self.task = task

    def __truediv__(self, name):
        target = Path(_base(self.task, name))/name
        if self.task != "B03P" and target != Path(scope.ROOT)/self.task/name:
            from scripts.pcss_phase6b.p00.archive import exists
            require(not exists(Path(scope.ROOT)/self.task/name), "Shadow D02 state")
        return target


def stream(raw, owned, plan, start):
    from scripts.pcss_phase6b.rotation.transfer import send
    task = plan["task"]
    expected(plan, task, "pre")
    require(owned == Path(plan["base"]), "Wrong upstream stream root")
    routed = _Physical(task)
    send(raw, routed, plan["members"], start)
    for m in plan["members"]:
        name = m["relative"]
        root = _base(task, name)
        require(routed/name == Path(m["server_path"]) and
                scope.entry(Path(root), name, root)[0] == m, "Upstream changed")


class _Reader:
    """Only constant or regex-constrained names under one declared, immutable task root."""

    def __init__(self, task):
        self.task = task
        self.base = f"{scope.ROOT}/{task}"
        self.root = Path(self.base)
        guarded(self.root, True)
        self.rows, self.cache = {}, {}

    def read(self, name):
        if name not in self.cache:
            row, data = scope.entry(self.root, name, self.base, True)
            require(name not in self.rows or self.rows[name] == row, "Changed receipt")
            self.rows[name], self.cache[name] = row, data
        return self.cache[name]

    def doc(self, name):
        return json.loads(self.read(name))

    def pin(self, name):
        if name not in self.rows:
            root = _base(self.task, name)
            self.rows[name], _ = scope.entry(Path(root), name, root)
        return self.rows[name]["sha256"]

    def payload(self, name, pin, length=None):
        require(self.pin(name) == pin and (length is None or self.rows[name]["bytes"] == length),
                "Upstream payload mismatch")

    def trace(self, name, complete=True):
        raw = self.read(name)
        require(not complete or not raw or raw.endswith(b"\n"), "Incomplete committed trace")
        records = raw.splitlines()
        if not complete and raw and not raw.endswith(b"\n"):
            records = records[:-1]
        return [json.loads(line) for line in records]


def _lr(i):
    if i <= 100:
        return .0001*i/100
    return .000001+.5*(.0001-.000001)*(1+math.cos(math.pi*(i-100)/1900))


def _kd_trace(rows, first):
    for i, x in enumerate(rows, first):
        require(x["update"] == i and 1 <= i <= 2000 and math.isclose(x["lr"], _lr(i), abs_tol=1e-16)
                and math.isfinite(x["loss"]) and -.0001 <= x["loss"] <= 2.0001 and x["valid_points"] > 0
                and all(math.isfinite(x[k]) and x[k] > 0 for k in ("backbone_grad", "projection_grad"))
                and scope.is_sha(x["batch_sha256"]), "KD update")


def _kd(r, probe, trial, claim, policy, l1):
    seal = r.doc("TRANSFER.json")
    sessions = folders(r.task, seal["source"])
    last = sessions[-1]
    smoke = r.doc(trial+"/DONE.json")
    final = r.doc(last+"/DONE.json")
    base = r.doc(probe+"/POLICY.json")
    require(policy == dict(base, l1_sha256=r.pin(probe+"/L1.json")) and
            l1["policy_sha256"] == semantic(base) and l1["enabled_gradients"] and
            policy["arch"] == "nano" and policy["blocks"] == [0, 16] and policy["order"] == ORDER
            and policy["batch"] == 32 and policy["steps"] == 2000 and policy["initial"] == COCO_P3
            and policy["teacher_size"] in (560, 1120) and scope.is_sha(policy["diagnosis"]), "KD objectives")
    probe_cfg = r.doc(probe+"/protocol.json")
    cfg = r.doc(trial+"/protocol.json")
    require(cfg["scope"] == probe_cfg["scope"] == "B03P_FUSED_P3"
            and probe_cfg["inputs"]["train_images"] == 32 and cfg["inputs"]["train_images"] == 668
            and cfg["full_initial"] == l1["initial"] == probe_cfg["full_initial"]
            and cfg["initial"] == COCO_P3 and cfg["order"] == ORDER and cfg["policy_sha256"] == semantic(policy)
            and cfg["teacher_size"] == policy["teacher_size"] and cfg["inputs"]["teacher_frozen"]
            and cfg["precision"] == "FP32" and cfg["transfer"] == "model.0..16", "KD initialization")
    for dataset, proof, n in ((trial, smoke, 3), (last, final, 2000)):
        trans = proof["transfer"]
        require(proof["task"] == r.task and proof["protocol"] == cfg and proof["policy_sha256"] == semantic(policy)
                and proof["resume_exact"] and proof["final_update"] == n and proof["VAL"] == proof["TEST"] == 0
                and proof["status"] == ("SMOKE_PASS" if n == 3 else "FORMAL_COMPLETE")
                and trans["restored_p3_exact"] and trans["smoke_excluded"] == (n == 3)
                and trans["transferred_keys"] == 348 and trans["retained_other_tensors"]
                and trans["source_prefix_sha256"] == COCO_P3 and trans["prefix_sha256"] != COCO_P3,
                "KD transfer or training proof")
        r.payload(dataset+("/smoke_prefix_only.pt" if n == 3 else "/prefix_final.pt"), trans["transfer_sha256"])
    require(seal["prefix_sha256"] == final["transfer"]["transfer_sha256"]
            and r.pin(last+"/DONE.json") == seal["receipt_sha256"] and final["gate"] == claim["gate"],
            "KD final publication")
    resume = r.doc(trial+"/resume_check.json")
    require(smoke["resume_sha256"] == r.pin(trial+"/resume_check.json") and resume["same_update"]
            and resume["step"] == 3 and resume["perturbed_rng"] and resume["state_sha256"] == smoke["state_sha256"],
            "Smoke continuation proof")

    def checkpoint(s, i):
        name = f"{s}/state_{i:04d}"
        d = r.doc(name+".json")
        require(d["update"] == i and scope.is_sha(d["content_sha256"])
                and scope.is_sha(d["identity_sha256"]), "KD state")
        r.payload(name+".pt", d["file_sha256"], d["bytes"])
        return d

    restored = checkpoint(trial, 2)
    require(smoke["checkpoint_receipt_sha256"] == r.pin(trial+"/state_0002.json")
            and restored["file_sha256"] == resume["checkpoint_sha256"], "KD recovery binding")
    smoke_rows = r.trace(trial+"/trace.jsonl")
    require(len(smoke_rows) == 3 and smoke_rows[0] == l1["update"]
            and r.pin(trial+"/trace.jsonl") == smoke["trace_sha256"], "KD smoke trace")
    _kd_trace(smoke_rows, 1)
    seen, owners, history = {}, [], []
    for s in sessions:
        require(r.doc(s+"/POLICY.json") == policy and r.doc(s+"/protocol.json") == cfg, "KD resume policy")
        start = max(seen, default=0)
        rows = r.trace(s+"/trace.jsonl", complete=s == last)
        _kd_trace(rows, start+1)
        if s == last:
            require(final["start_update"] == start and final["trace_sha256"] == r.pin(s+"/trace.jsonl")
                    and final["resumed_sha256"] == (seen[start]["file_sha256"] if seen else None),
                    "KD final segment")
        for i in POINTS:
            if not (r.root/s/f"state_{i:04d}.json").exists():
                continue
            require(i == len(seen)*100 and i <= start+len(rows), "KD out-of-order or repeated boundary")
            seen[i] = checkpoint(s, i)
            owners.append(s)
        require(seen and (s != last or len(rows)+start == 2000), "Incomplete KD ledger")
        history.extend(rows[:max(seen)-start])
    require(list(seen) == POINTS and len(history) == 2000 and history[:3] == smoke_rows
            and len({x["identity_sha256"] for x in seen.values()} | {restored["identity_sha256"]}) == 1
            and seen[2000]["content_sha256"] == final["state_sha256"], "Incomplete KD execution")
    return dict(owners=owners, last=last)


def _io(r, root, inputs):
    cfg = r.doc(root+"/SPEC.json")
    proof = r.doc(root+"/STREAM.json")
    worker = r.doc(root+"/WORKER.json")
    require(cfg["manifest"] == inputs["native"] and cfg["plan_sha"] == inputs["overlay"]
            and (cfg["seed"], cfg["recipe"], cfg["arm"], cfg["mode"]) == (42, "A0", "pcss", "strict")
            and proof["spec_sha256"] == worker["spec_sha256"] == r.pin(root+"/SPEC.json")
            and proof["worker_sha256"] == r.pin(root+"/WORKER.json") and not any(worker["guard"].values())
            and proof["history"] == worker["history"], "D02 stream identity")
    return r.pin(root+"/STREAM.json")


def _cohort(rows):
    fields = ("update", "source", "native", "trace", "receipt", "rois", "labels", "valid",
              "foreground", "empty_foreground", "normal_slots", "lr")
    return semantic([{k: x[k] for k in fields} for x in rows])


def _fixed(rows):
    return [{k: v for k, v in x.items() if k not in {"seconds", "allocated", "reserved"}} for x in rows]


def _d02_trace(r, folder, policy, smoke):
    done = r.doc(folder+"/DONE.json")
    rows = r.trace(folder+"/steps.jsonl")
    n = 3 if smoke else 2000
    stage = "smoke" if smoke else "formal"
    require(done["status"] == "PASS_D02" and done["stage"] == stage and done["task"] == r.task
            and done["effective_updates"] == n == len(rows) and done["formal_updates"] == (0 if smoke else 2000)
            and done["seed"] == 42 and done["TEST"] == done["VAL"] == 0 and not any(done["guard"].values())
            and done["steps"] == r.pin(folder+"/steps.jsonl") and done["population"] == SCHEDULE
            and done["population_actual"] == _cohort(rows) and done["identity"] == policy["identity"]
            and done["policy"] == semantic(policy) and done["document"] == r.pin(folder+"/POLICY.json")
            and done["smoke_rejected"] == smoke and done["first3_rows"] == semantic(_fixed(rows[:3])),
            "D02 trajectory binding")
    paired = r.task == "D02NP"
    previous = 0
    for i, x in enumerate(rows, 1):
        require(x["update"] == i and previous < x["source"] <= 2174 and x["adamw_calls"] == 1
                and sum(x["labels"]) == x["rois"] > 0 and x["empty_foreground"] == 0
                and x["valid"] >= x["foreground"] >= x["rois"] and scope.is_sha(x["receipt"])
                and all(math.isfinite(x[k]) and x[k] > 0 for k in ("loss", "grad", "first_grad", "p3_grad",
                                                                  "decoder_grad", "proto_grad"))
                and x["normal_used"] == (x["normal_slots"] if paired else 0)
                and math.isclose(x["lr"], _lr(i), abs_tol=1e-16), "D02 step")
        previous = x["source"]
    require([x["source"] for x in rows[:3]] == [4, 5, 6]
            and [sum(x["labels"][i] for x in rows) for i in range(6)] == done["classes"]
            and sum(x["rois"] for x in rows) == done["rois"] and sum(x["normal_used"] for x in rows) == done["normal_used"]
            and (smoke or done["classes"] == HISTOGRAM and previous == 2174
                 and sum(x["normal_slots"] for x in rows) == 9844), "D02 exposure")
    proof = done["transfer"]
    require(proof["sha256"] == done["prefix"] and proof["stage"] == stage and proof["task"] == r.task
            and proof["updates"] == n and proof["source"] != proof["result"]
            and proof["policy"] == done["policy"] and proof["tensors"] > 0, "D02 transfer")
    r.payload(folder+("/smoke_prefix_only.pt" if smoke else "/prefix_final.pt"), done["prefix"])
    owners = []
    previous = None
    checkpoints = {}
    for i in ([0, 2, 3] if smoke else POINTS):
        pin_name = f"{folder}/checkpoints/U{i:04d}.json"
        d = r.doc(pin_name)
        owner = d["file"].split("/")[0]
        require(re.fullmatch(r"s[0-9]{2}", owner) and owner != "s00" and (not smoke or owner == "s01")
                and d["file"] == f"{owner}/U{i:04d}.pt" and d["policy"] == done["policy"] and d["step"] == i
                and d["previous"] == previous and d["history"] == semantic(rows[:i])
                and d["population"] == _cohort(rows[:i]) and scope.is_sha(d["state"]), "D02 continuation chain")
        from ..d02 import volume
        path, origin = volume.locate(r.root/folder, d["file"], i, done["policy"])
        require(origin == d["origin"] and path == _Physical(r.task)/(folder+"/"+d["file"]),
                "D02 physical state mismatch")
        r.payload(folder+"/"+d["file"], d["sha256"], d["bytes"])
        previous = r.pin(pin_name)
        checkpoints[i] = d
        owners.append(owner)
    require(previous == done["latest"], "D02 latest checkpoint")
    return rows, done, checkpoints, owners

def _d02(r, probe, trial, claim, policy, l1):
    from ..d02 import volume
    base = r.doc(probe+"/POLICY.json")
    require(policy["storage"] == volume.route(r.task), "D02 physical roots")
    require(l1["policy"] == semantic(base) and l1["document"] == r.pin(probe+"/POLICY.json")
            and l1["updates"] == 0 and [x["source"] for x in l1["rows"]] == [4, 21, 355, 2129]
            and not any(x["adamw_calls"] for x in l1["rows"]) and not any(l1["guard"].values())
            and policy == dict(base, l1=r.pin(probe+"/L1.json"), identity=l1["identity"], stream=l1["population"])
            and policy["initial"] == INITIAL and policy["population"] == policy["stream"]["schedule"] == SCHEDULE
            and policy["strategy"] == ("A_only" if r.task == "D02AP" else "A_minus_stopgrad_N")
            and policy["updates"] == 2000 and policy["split"] == "TRAIN"
            and r.doc("formal/POLICY.json") == policy, "D02 common objective")
    for folder, stage, cfg in ((probe, "l1", base), (trial, "smoke", policy)):
        name = folder+"/s01/"
        start = r.doc(name+"START.json")
        init = r.doc(name+"INITIAL.json")
        require(start["stage"] == stage and start["policy"] == init["policy"] == semantic(cfg)
                and init["identity"] == semantic(init["model"]) == policy["identity"]
                and init["population"] == policy["stream"] and not start["resume"], "Probe initialization")
        _io(r, name+"in", policy["stream"])
    _io(r, trial+"/s01/restart", policy["stream"])
    smoke_rows, smoke, samples, _ = _d02_trace(r, trial, policy, True)
    rows, final, points, owners = _d02_trace(r, "formal", policy, False)
    resume = r.doc(trial+"/RESUME.json")
    report = r.doc("formal/FIRST3.json")
    require(smoke["recovery"] == r.pin(trial+"/RESUME.json") and resume["status"] == "PASS"
            and resume["checkpoint"] == r.pin(trial+"/checkpoints/U0002.json")
            and resume["perturbed_rng"] and resume["replay_calls"] == 1 and resume["independently_loaded_source"] == 6
            and samples[0]["state"] == points[0]["state"] == smoke["e0"]
            and samples[3]["state"] == resume["direct"] == resume["restored"] == smoke["first3_state"]
            and final["recovery"] == r.pin("formal/FIRST3.json") and report["gate"] == claim["gate"]
            and report["state"] == smoke["first3_state"] == final["first3_state"]
            and report["rows"] == smoke["first3_rows"] == final["first3_rows"]
            and _fixed(rows[:3]) == _fixed(smoke_rows), "L1 / smoke / recovery evidence")
    last = final["session"]
    sessions = folders(r.task, last)
    pools, progress = [], []
    for i, s in enumerate(sessions):
        name = "formal/"+s+"/"
        start = r.doc(name+"START.json")
        init = r.doc(name+"INITIAL.json")
        boundary = max((k for k in POINTS if points[k]["file"].split("/")[0] < s), default=0)
        pin = r.pin(f"formal/checkpoints/U{boundary:04d}.json") if i else None
        require(start["stage"] == ("resume" if i else "formal") and start["resume"] == pin
                and start["policy"] == init["policy"] == semantic(policy)
                and init["identity"] == semantic(init["model"]) == policy["identity"]
                and init["population"] == policy["stream"], "D02 resumed from wrong state")
        if (r.root/name/"progress.jsonl").exists():
            segment = r.trace(name+"progress.jsonl", complete=s == owners[-1])
            through = max((k for k in POINTS if points[k]["file"].split("/")[0] == s), default=boundary)
            require(len(segment)+boundary >= through and segment[:through-boundary] == rows[boundary:through],
                    "Committed partial session differs")
            progress.append(s)
        if (r.root/name/"in/POOL.json").exists():
            pool = r.doc(name+"in/POOL.json")
            pins = [_io(r, name+f"in/p{j}", policy["stream"]) for j in range(5)]
            require(pool["workers"] == 5 and pool["receipts"] == pins and pool["manifest"] == policy["stream"]["native"]
                    and pool["plan_sha"] == policy["stream"]["overlay"] and pool["last_epoch"] == 104
                    and (s != owners[-1] or not pool["cancelled"]), "Incomplete D02 pool")
            pools.append(s)
    return dict(last=last, owners=owners, progress=progress, pools=pools)


def freeze(task, trial, l1):
    """Read exactly one completed P2000, including its linked L1 and Smoke. Do not traverse caches."""
    probe = identity(task, trial, l1)
    r = _Reader(task)
    claim = r.doc("CLAIM.json")
    policy = r.doc(trial+"/POLICY.json")
    decision = r.doc(probe+"/L1.json")
    require(claim["task"] == task == policy["task"] == decision["task"] and claim["arm"] == "pre"
            and claim["trial"] == trial and claim["gate"] == r.pin(trial+"/DONE.json")
            and claim["assignment"] == policy["assignment"] == TASKS[task] and claim["budget"] == scope.PIN
            and policy["seed"] == 42 and claim["policy_sha256"] == semantic(policy)
            and decision["status"] == "PASS_L1" and decision["TEST"] == decision["VAL"] == 0, "P2000 admission")
    execution = (_kd if task == "B03P" else _d02)(r, probe, trial, claim, policy, decision)
    names, protected = roster(task, trial, l1, execution)
    require(sorted(r.rows) == names, "Missing or unreferenced upstream proof")
    plan = dict(schema=SCHEMA, type="pre", task=task, arm="pre", seed=42, base=r.base,
                budget=scope.PIN, claim_sha256=r.pin("CLAIM.json"), e2e=False, trial=trial, l1=l1,
                execution=execution, members=[r.rows[k] for k in names], torch_cpu_epochs=[], protection=protected)
    expected(plan, task, "pre")
    return plan
