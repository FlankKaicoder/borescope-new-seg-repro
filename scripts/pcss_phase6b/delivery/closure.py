"""Cross-check the public Phase 6B-E delivery without network, weights or datasets.

From the repository root, run python -B -m scripts.pcss_phase6b.delivery.closure
to verify closure01.json. The initial publication uses --write-new. The existing
Windows and live-server audits are inputs, not repeated by this offline check.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[3] / "results/pcss_phase6b"
DEST = BASE / "e00/closure01.json"
PIN = "4b905ccf7f3ab21b09c844d1903fea5d2d8dcdc4e3f8c6e3123df6a8142408e9"
E = "e00/evidence01/"


def check(condition, context):
    if not condition:
        raise ValueError(context)


def content(key):
    path = BASE/key
    check(path.resolve(strict=True) == path and path.is_relative_to(BASE)
          and ".." not in path.parts and path.is_file(), key)
    return path.read_bytes()


def sha(key):
    return hashlib.sha256(content(key)).hexdigest()


def obj(key):
    return json.loads(content(key))


def table(key):
    return list(csv.DictReader(content(key).decode("utf-8-sig").splitlines(), strict=True))


def eligible(cost, row, live, weights):
    task = cost["task"]
    tag = ("c" if int(task[1:]) < 4 else "d") + task[1:]
    formal = tag + "/formal01/"
    record = obj(formal+"verification.json")
    smoke = obj(tag+"/smoke_check01/verification.json")
    rot = obj(tag+"/rotation01.json")
    check(smoke["reduction"] == "SMOKE_VERIFIED" and smoke["updates"] == 105
          and smoke["done_sha256"] == cost["gate"] and smoke["native_state"] == record["native_state"]
          and record["reduction"] == "FORMAL_VERIFIED" and record["all_archives_raster_checked"]
          and sha(formal+"verification.json") == cost["reduction_sha256"]
          and record["done_sha256"] == cost["done_sha256"]
          and record["updates"] == int(cost["updates"]) == 4200
          and record["jobs"] == 160 and record["archives"] == 80, task+" formal")
    receipts = table(formal+"receipts.csv")
    roles = ("MASTER", "EMA")
    expected = {(str(n), role+"_"+mode) for n in range(5,201,5)
                for role in roles for mode in ("STANDARD","FIXED")}
    check(len(receipts) == len(expected) and {(x["epoch"],x["job"]) for x in receipts} == expected
          and all(bool(x["archive"]) == x["job"].endswith("_STANDARD") for x in receipts)
          and len({x["document"] for x in receipts}) == 160, task+" receipts")
    trace = table(formal+"trajectory.csv")
    check(len(trace) == 160 and {(x["epoch"],x["role"]+"_"+x["mode"]) for x in trace} == expected,
          task+" trajectory")
    endpoints = [x for x in table(E+"endpoints.csv") if x["task"] == task]
    states = [x for x in weights if x["task"] == task]
    check(len(states) == 4 and {(x["role"],x["span"]) for x in states}
          == {(r,s) for r in roles for s in ("BEST","LAST")}, task+" roles")
    kept = rot["retained_epochs"]
    for state in states:
        role = state["role"]
        points = [x for x in trace if x["role"] == role and x["mode"] == "STANDARD"]
        best = max(points, key=lambda x:(float(x["box_ap50_95"])+float(x["mask_ap50_95"]),int(x["epoch"])))
        point = best if state["span"] == "BEST" else max(points,key=lambda x:int(x["epoch"]))
        metric, = [x for x in endpoints if x["role"] == role and x["span"] == state["span"]]
        check(point["epoch"] == state["epoch"] == metric["epoch"]
              and all(metric[k] == v if k in ("epoch","role","mode") else float(metric[k]) == float(v)
                      for k,v in point.items()), task+" joint selection")
        check({k:state[k] for k in receipts[0]} in receipts and int(state["epoch"]) in kept
              and state["job"] == state["role"]+"_STANDARD", task+" endpoint")
    check(row["rotation"] == rot["status"] == "CONFIRMED" and row["kind"] == "FORMAL"
          and row["task"] == live["task"] == rot["task"] == task
          and row["archive_sha256"] == cost["archive_sha256"] == rot["package"]
          and row["verified_sha256"] == cost["receipt_sha256"] == rot["verified_receipt"] == live["receipt"]
          and row["archive_bytes"] == cost["archive_bytes"] and row["member_bytes"] == cost["members_bytes"]
          and row["seed"] == cost["seed"] == str(live["seed"]) and row["arm"] == live["arm"] == cost["arm"]
          and int(row["pt_crc"]) == 41 and int(row["npz_crc"]) == 80
          and int(row["members"]) == 607 and int(row["removed_bytes"]) == rot["retention"]["logical_bytes"]
          and int(row["removed"]) == rot["retention"]["removed"] == live["confirmed_absent"]
          and int(row["resident"]) == live["members_hashed"] == 607-int(row["removed"])
          and live["permit"] == rot["retention"]["permit_sha256"], task+" archive")
    check(kept == live["epochs"] == list(map(int,row["kept_epochs"].split()))
          and {0,195,200} <= set(live["cpu_reloaded"]) <= set(kept)
          and set(kept).isdisjoint(rot["removed_epochs"])
          and sorted(kept+rot["removed_epochs"]) == list(range(0,201,5)), task+" retained")
    return rot


def verify():
    ev = obj(E+"EVIDENCE.json")
    check(sha(E+"EVIDENCE.json") == PIN and ev["status"] == "PASS_8_FORMAL_6_PAIRED"
          and all(sha(E+k) == v for k,v in ev["tables"].items()), "evidence")
    fair = "d08/fairness01/FAIRNESS.json"
    check(sha(fair) == ev["fairness"] and obj(fair)["status"] == "PASS_FORMAL_FAIRNESS"
          and sha("b04/a0_formal_01/AUDIT.json") == ev["exposure"], "fairness")
    for key, pin in zip(("d05","d08"), ev["independent_replay"], strict=True):
        name = key+"/formal_replay01.json"
        check(sha(name) == pin and obj(name)["checked"] == 4200
              and obj(name)["status"] == "PASS_FORMAL_STEP_IDENTITIES", key)
    costs, weights = table(E+"costs.csv"), table(E+"weights.csv")
    check([c["task"] for c in costs] == [f"T{i:02}" for i in range(1,9)]
          and len(weights) == 32 and {c["task"]:c["receipt_sha256"] for c in costs} == ev["windows_receipts"],
          "task roster")
    pretrain = obj("b05/formal_receive_01/verification.json")
    live = obj("e00/live01.json")
    old = live["historical"]
    check(pretrain["status"] == "PASS" and pretrain["steps"] == 2000
          and pretrain["exposures"] == 64000 and pretrain["smoke_resume_exact"]
          and live["train"]["prefix"] == pretrain["transfer_sha256"]
          and live["status"] == "PASS_LIVE_PROTECTION" and live["evidence_sha256"] == PIN
          and old["differences"] == 0 and len(live["arms"]) == 8
          and {x["arm"] for x in old["cpu_load"] if x["status"] == "PASS"} == {"j0","j1","pcss"}, "live")
    restored, export = obj("e00/restored01.json"), obj("e00/export01.json")
    members = restored["members"]
    check(restored["evidence"] == PIN and restored["status"] == "RESTORED_4_FULL_STATES"
          and len(members) == 4 and {(m["task"],m["span"]) for m in members}
          == {(t,s) for t in ("T02","T06") for s in ("BEST","LAST")}, "restore")
    for member in members:
        check(any(all(x[k] == member[k] for k in ("task","epoch","role","span","checkpoint","state"))
                  and x["role"] == "MASTER" for x in weights), "restore state")
    first, = [x for x in members if x["task"] == "T02" and x["span"] == "BEST"]
    check(export["source"]["checkpoint_sha256"] == first["checkpoint"]
          and export["source"]["role_state_sha256"] == first["state"]
          and export["status"] == "PASS" and export["val"]["ok"] and export["val"]["images"] == 154
          and export["val"]["unequal_masks"] == export["val"]["unpaired_images"] == 0
          and export["val"]["effective_pairs"] == 271 and not export["board"] and not export["TEST"]
          and export["labels_read"] == 0, "export")
    figures = obj("e00/figures01/figures.json")
    check(figures["evidence"] == PIN and len(figures["assets"]) == 4
          and all(sha("e00/figures01/"+k) == v for k,v in figures["assets"].items()), "figures")
    resources = obj("engine/resources04/resources.json")
    jobs = table("engine/resources04/sessions.csv")
    seconds = Counter()
    for job in jobs:
        seconds[job["category"]] += int(job["seconds"])
    sums = {k:sum(float(x[k]) for x in costs) for k in ("wall_seconds","train_seconds","val_seconds","predictions")}
    check(not resources["outstanding"] and resources["closed"] == len(jobs)
          and resources["seconds"] == seconds and seconds["GPU_DOWNSTREAM"] == sums["wall_seconds"]
          and sum(x["category"] == "GPU_DOWNSTREAM" for x in jobs) == 8
          and sum(x["category"] == "GPU_PRETRAIN" for x in jobs) == 1
          and all(x["exit_code"] == "0" for x in jobs if x["category"] in ("GPU_DOWNSTREAM","GPU_PRETRAIN")),
          "GPU sessions")
    telemetry = table("engine/resources04/telemetry.csv")
    check(len(telemetry) == resources["telemetry_samples"], "telemetry")
    peaks = {k:int(max(float(x[k]) for x in telemetry)) for k in ("used_mib","anon_bytes","memory_bytes")}
    peaks.update({k:max(int(x[k]) for x in costs) for k in ("allocated","reserved")})
    return ev, costs, weights, live, export, resources, sums, peaks


def aggregate():
    ev, costs, weights, live, export, resources, sums, peaks = verify()
    published = obj("e00/archives01/totals.json")
    rows = table("e00/archives01/packages.csv")
    inventory = {x["package"]:x for x in rows}
    check(published["status"] == "PASS_WINDOWS_8_FORMAL_ARCHIVES" and published["evidence_sha256"] == PIN
          and published["packages_csv_sha256"] == sha("e00/archives01/packages.csv")
          and len(rows) == len(inventory) == published["packages"]
          and published["confirmed_rotations"] == published["formal_packages"] == 8
          and inventory["e00-export-01"]["archive_sha256"] == export["package"]
          and inventory["e00-export-01"]["verified_sha256"] == export["archive_receipt"],
          "Windows audit")
    for k in ("archive_bytes","members","member_bytes","removed","removed_bytes","resident","pt_crc","npz_crc","kept_pt"):
        check(sum(int(x[k]) for x in rows) == published[k], k)
    records = {}
    for cost in costs:
        task = cost["task"]
        row, = [x for x in rows if x["task"] == task]
        arm, = [x for x in live["arms"] if x["task"] == task]
        records[task] = eligible(cost,row,arm,weights)
    pch, window = obj("b04/pch_rotation01.json"), obj("b04/rotation_window01.json")
    shared = [records[t]["retention"] for t in ("T02","T03")]
    check(pch["permit"] == live["pch"]["permit"] and pch["removed"] == live["pch"]["absent"] == 10
          and pch["package"] == inventory["d00-pch-01"]["archive_sha256"]
          and set(window["approved"]) == {pch["permit"],*(x["permit_sha256"] for x in shared)}
          and window["logical_bytes"] == pch["logical_bytes"] + sum(x["logical_bytes"] for x in shared)
          and window["removed"] == pch["removed"] + sum(x["removed"] for x in shared)
          and window["net_change"] == window["after"]["root"]-window["before"]["root"], "rotation window")
    net = window["net_change"] + sum(v["availability_bytes"]["system"]["change"]
                                     for k,v in records.items() if k not in ("T02","T03"))
    foot = obj("e00/closing_snapshot01.json")
    check(not foot["review_return_files"] and not foot["gpu_compute_processes"]
          and not foot["memory_events"]["oom_kill"] and foot["ssh_verified"]
          and foot["review_station_sha256"] == obj("b03/basis01.json")["station"]
          and foot["graph_sha256"] == export["graph"]["sha256"]
          and foot["restored_files_verified"] == 4 and foot["index_sha256"] == published["index_sha256"],
          "closing snapshot")
    # The telemetry log is a tarball inside a separately hashed publication tarball.
    log = obj("e00/supervisor_log01.json")
    check(log["outer"] == inventory["e00-resources-01"]["archive_sha256"]
          and log["receipt"] == inventory["e00-resources-01"]["verified_sha256"]
          and log["inner"] == resources["log_package_sha256"]
          and log["member"] == "e00_resources01/logs.tar.gz", "nested telemetry log")
    pins = ["e00/supervisor_log01.json","p00_history/preflight.json","b03/basis01.json","b04/rotation_window01.json","b04/pch_rotation01.json",
            "engine/resources04/resources.json","engine/resources04/telemetry.csv","engine/resources04/sessions.csv",
            "b05/formal_receive_01/verification.json","e00/closing_snapshot01.json","e00/archives01/totals.json",
            "e00/export01.json","e00/restored01.json","e00/live01.json","e00/figures01/figures.json", E+"EVIDENCE.json"]
    pins.extend(("p00_history/summary.json","e00/overview01/verification.json",
                 "e00/overview01/overview.html","e00/overview01/overview.csv"))
    for task in records:
        tag = ("c" if int(task[1:]) < 4 else "d") + task[1:]
        pins.extend(tag+"/"+x for x in ("rotation01.json","smoke_check01/verification.json",
                                       "formal01/receipts.csv","formal01/trajectory.csv"))
    return dict(status="COMPLETE_VAL_ONLY", source_sha256={k:sha(k) for k in pins},
                selected="T02_SEED42_J0_MASTER_BEST_E175", checkpoint=export["source"]["checkpoint_sha256"],
                onnx=export["graph"]["sha256"], formal_downstream=len(records), pretraining=1, downstream=sums,
                updates=ev["updates"], validation_receipts=ev["validation_receipts"], predictions=ev["prediction_archives"],
                gpu_supervisor_seconds=sum(v for k,v in resources["seconds"].items() if k.startswith("GPU_")),
                peaks=peaks, packages=published["packages"], members=published["members"],
                kept_pt=published["kept_pt"], hashed_resident=published["resident"],
                removed=published["removed"]+pch["removed"], logical_bytes=published["removed_bytes"]+pch["logical_bytes"],
                measured_rotation_windows_net_bytes=net)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write-new", action="store_true")
    args = cli.parse_args()
    result = aggregate()
    if args.write_new:
        with DEST.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(result,stream,sort_keys=True,indent=2,allow_nan=False)
            stream.write("\n")
    check(result == obj("e00/closure01.json"), "closure record changed")
    print(result["status"], sha("e00/closure01.json"))


if __name__ == "__main__":
    main()
