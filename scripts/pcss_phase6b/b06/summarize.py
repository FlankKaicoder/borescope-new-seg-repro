"""Verify B06 local L1 receipts, aggregate diagnostics and construct workload scenarios, no GPU or datasets."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import tarfile

BASE = Path(__file__).resolve().parents[3]
HISTORY = BASE / "results/pcss_phase5/seed42_h200_20261210"
VARIANTS = ("native", "dense", "small", "p2")
ARMS = ("j0", "j1", "pcss")
RUNS = ("native03", "dense03", "small03", "p203", "native04", "native05", "small05", "p205")
INDEX = (13, 21, 355, 2129)
MIB = 2**20
GIB = 2**30


def check(test, msg):
    if not test:
        raise ValueError(msg)


def raw(path):
    check(path.resolve(strict=True) == path and path.is_file(), "Unexpected input")
    return path.read_bytes()


def h(data):
    return sha256(data).hexdigest()


def clean(path, obj):
    data = (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)+"\n").encode()
    check(not any(t in data for t in (b"/root/", b"source_id", b"image_id", b"Users/", b":\\")), "Private data")
    with path.open("xb") as f:
        f.write(data)


def verify(root, case):
    folder = root/case
    if case == "size01":
        files = {"SIZES.json"}
    elif case == "export01":
        files = {v+".json" for v in VARIANTS} | {"SUMMARY.json"}
    else:
        results = json.loads(raw(folder/"RESULT.json"))
        files = {"RESULT.json", "STRUCTURE.json"}
        for r in results["observations"]:
            check(r["arm"] in ("j0","pcss") and r["step"] in INDEX, "Unknown step")
            files.add(f'{r["arm"]}_{r["step"]:04d}.json')
    archive = folder/"run.tar.gz"
    buf = raw(archive)
    check(len(buf) < 2**20, "Not a diagnostic receipt")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        check(len(members) == len(files)+4 and {m.name for m in members} == files|{"start","end","exit","job.log"}
              and all(m.isfile() and m.size < 2**20 for m in members), "Unexpected receipt members")
        by_name = {m.name: tar.extractfile(m).read() for m in members}
    check(by_name["exit"].strip() == b"0", "Process error")
    duration = (datetime.fromisoformat(by_name["end"].decode().strip()) -
                datetime.fromisoformat(by_name["start"].decode().strip())).total_seconds()
    check(duration >= 0 and all(raw(folder/file) == by_name[file] for file in files), "Transferred data differ")
    return ({file[:-5]:json.loads(by_name[file]) for file in files},
            dict(tar_sha256=h(buf), seconds=duration, members=len(members), result_files=len(files)))


def diagnostic(run, files, identities):
    result = files["RESULT"]
    variant = run[:-2]
    static = result["static"]
    transfer = files["STRUCTURE"]["transfer"]
    oom = {"p203":[("pcss",355)], "small03":[("j0",13), ("pcss",13)]}.get(run, [])
    check(result["name"] == variant and result["optimizer_steps"] == 0 and not any(result["events"].values())
          and result["status"] == ("HOLD_OOM" if oom else "PASS_L1")
          and files["STRUCTURE"] == dict(static,transfer=transfer), "Wrong run header")
    check(static["output_shape"] == [1,43,34000 if variant=="p2" else 8400]
          and static["proto_shape"] == [1,32,160,160]
          and static["initial_dense_parity"] == (variant in ("native","dense"))
          and transfer["initialized"] == len(transfer["missing"]), "Structure mismatch")
    keep = []
    observed = []
    for r in result["observations"]:
        arm, step = r["arm"], r["step"]
        check(files[f"{arm}_{step:04d}"] == r, "Log and row disagree")
        observed.append((arm,step))
        if (arm,step) in oom:
            check(r["status"] == "OOM", "Expected OOM stop")
            keep.append(r)
            continue
        check(r["images"] == (28 if step==21 else 32) and math.isfinite(r["loss"]) and r["grad_norm"]>0
              and r["seconds"]>0 and r["native_sha256"] == identities.setdefault(step,r["native_sha256"]),
              "Mismatched native sample")
        if run[-2:] != "03":
            check(r["offload"] == run.endswith("05") and len(r["postclip_sha256"]) == 64
                  and r["maxrss_kib"]>0, "Missing full gradient digest")
        roi, normal = {13:(10,10),21:(6,6),355:(18,16),2129:(25,14)}[step] if arm=="pcss" else (0,0)
        check((r["roi"],r["normal"]) == (roi,normal), "Auxiliary coverage mismatch")
        check([t["topk"] for t in r["tal"]] == ([10] if variant=="dense" else [10,7]), "Criterion topology")
        for t in r["tal"]:
            check(t["anchors"] == static["output_shape"][-1] and t["gt"]>=t["selected"]
                  and t["tiny_wh"]>=t["tiny_selected"] and t["positive"]>=t["p2_positive"], "TAL counts")
        evidence = r["shared_norm"]
        if step==13:
            check(min(evidence["dense"])>0 and (variant=="dense" or evidence["single"]==[None,None]),
                  "Unexpected shared gradient")
            if arm=="pcss":
                check(min(evidence["pcss24"])>0 and evidence["supcon8"][0]>0 and evidence["supcon8"][1] is None,
                      "Auxiliary gradient mismatch")
        keep.append({k:v for k,v in r.items() if k!="native_sha256"})
    expected = [(a,s) for a in ("j0","pcss") for s in INDEX if not any(a==u and s>v for u,v in oom)]
    check(observed == expected, "Incomplete or duplicated fixture")
    return dict(variant=variant, offload=run.endswith("05"), status=result["status"], static=static,
                transfer=transfer, samples=keep, optimizer_steps=0)


def consistency(runs):
    # Only Nano04/05 are paired for the full digest of all non-null gradients after clipping.
    for a,b in (("native03","native04"), ("native04","native05"), ("p203","p205")):
        for x,y in zip(runs[a]["samples"],runs[b]["samples"]):
            if x.get("status") == "OOM":
                continue
            fields = ["arm","step","loss","grad_norm","images","tal","roi","normal","shared_norm"]
            if a == "native04":
                fields.append("postclip_sha256")
            check(all(x[k]==y[k] for k in fields), f"Diagnostic drift: {a} {b}")
    summary = {}
    for name in ("native03","dense03","small05","p205"):
        run = runs[name]
        rows = run["samples"]
        check(all(rows[i]["tal"]==rows[i+4]["tal"] for i in range(4)), "J0 and PCSS assignment differ")
        out = {}
        for j,head in enumerate(rows[0]["tal"]):
            out["one2many" if j==0 else "one2one"] = {
                key:sum(row["tal"][j][key] for row in rows[:4]) for key in head if key not in ("anchors","topk")}
        summary[run["variant"]] = out
    check(summary["native"]["one2many"]==summary["dense"]["one2many"], "Dense assignment change")
    return summary

def costs(runs, sizes):
    check(not sizes["checkpoint_written"] and sizes["synthetic_moments"] and sizes["optimizer_steps"]==0
          and len(sizes["rows"]) == 12, "Unexpected sizing input")
    checkpoints = {(r["name"],r["arm"]):r["bytes"] for r in sizes["rows"]}
    raw_summary = raw(HISTORY/"summary.json")
    raw_epochs = raw(HISTORY/"train_by_epoch.csv")
    historical = json.loads(raw_summary)["arms"]
    epochs = list(csv.DictReader(raw_epochs.decode("utf8").splitlines()))
    prior = {}
    for arm in ARMS:
        r = [x for x in epochs if x["architecture"]=="yolo26" and x["arm"]==arm and x["status"]=="COMPLETE"]
        check(len(r)==200 and sum(int(x["updates"]) for x in r)==4200 and historical[arm]["steps"]==4200,
              "Unexpected historical horizon")
        seconds = sum(float(x["train_seconds"]) for x in r)
        prior[arm] = dict(train_s=seconds, total_s=historical[arm]["wall_seconds"],
                          residual_s=historical[arm]["wall_seconds"]-seconds)
    estimates = {}
    for run in ("native03","native04","native05","dense03","small05","p205"):
        source = runs[run]
        name = source["variant"]
        times, memory = {}, {}
        for arm in ("j0","pcss"):
            rr = [x for x in source["samples"] if x["arm"]==arm]
            hot = [x for x in rr if x["step"] in (355,2129)]
            check(len(hot)==2 and all(x["images"]==32 for x in hot), "Need two warm B32 measurements")
            times[arm] = mean(x["seconds"] for x in hot)
            memory[arm] = dict(allocated_gib=max(x["peak_allocated"] for x in rr)/GIB,
                               reserved_gib=max(x["peak_reserved"] for x in rr)/GIB,
                               process_rss_gib=max(x.get("maxrss_kib",0) for x in rr)/MIB or None)
        times["j1"] = times["j0"] * prior["j1"]["train_s"] / prior["j0"]["train_s"]
        # Preserve historical non-update wall time and replace update segment only. Not a throughput guarantee.
        hours = {a:(prior[a]["residual_s"]+4200*times[a])/3600 for a in ARMS}
        sizes_mib = {a:checkpoints[name,a]/MIB for a in ARMS}
        estimates[run] = dict(reference_seconds=times, peaks=memory, arm_hours=hours,
                              six_arm_hours=2*sum(hours.values()), checkpoint_mib=sizes_mib,
                              planning_gib=10.75+44*(math.ceil(max(sizes_mib.values()))+2)/1024,
                              six_arm_states_only_gib=2*41*sum(sizes_mib.values())/1024)
    return dict(measurements=estimates, history=prior, summary_sha256=h(raw_summary.replace(b"\r\n",b"\n")),
                epochs_sha256=h(raw_epochs.replace(b"\r\n",b"\n")),
                assumptions=["Two B32 isolated timings at fixtures 355 and 2129, all PCSS active",
                             "J1 unmeasured. Proxy scales J0 by historical J1/J0 training duration",
                             "4200 steps with historical non-update remainder. No extrapolated VAL or archive uplift",
                             "No complete run measured. Sizing uses memory-only synthetic optimizer moments"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    source, output = args.source.absolute(), args.output.absolute()
    check(source.name=="b06" and source.resolve(strict=True)==source and output.resolve()==output
          and not output.is_relative_to(source) and output.name=="b06", "Independent output path required")
    inventory, runs, identities = {}, {}, {}
    for run in RUNS:
        files, inventory[run] = verify(source,run)
        runs[run] = diagnostic(run,files,identities)
    tal = consistency(runs)
    export, inventory["export01"] = verify(source,"export01")
    for name in VARIANTS:
        r = export[name]
        check(r["status"] == export["SUMMARY"]["statuses"][name] == "PASS" and r["comparison"]["tensor_parity"]
              and r["variant"] == name and len(r["comparison"]["fixed_postprocessing_views"])==2
              and all(t["allclose"] for t in r["comparison"]["tensors"])
              and r["postprocess"]["n"]==96 and r["layout"]["metadata"]["end2end"]=="False"
              and not ({"NonMaxSuppression","RoiAlign"} & r["operators"].keys()), "Export contract")
    size, inventory["size01"] = verify(source,"size01")
    budget = costs(runs,size["SIZES"])
    output.mkdir(parents=True,exist_ok=False)
    clean(output/"diagnostics.json",runs)
    clean(output/"deployment.json",export)
    clean(output/"sizing.json",size["SIZES"])
    clean(output/"planning.json",budget)
    clean(output/"verification.json",dict(archives=inventory, train_fixture_count=len(identities),
          binding_across_arms=True, TAL_unique_fixture_aggregation=tal, native04_05_postclip_equal=8,
          native03_04_loss_gradnorm_tal_equal=8, p203_05_partial_loss_gradnorm_tal_equal=6,
          successful_samples=sum("status" not in s for r in runs.values() for s in r["samples"]),
          oom_samples=sum(s.get("status")=="OOM" for r in runs.values() for s in r["samples"]),
          optimizer_steps=0, status="RECEIPTS_CHECKED_INCLUDING_NEGATIVES"))
    print("Validated",len(inventory),"local receipt archives")


if __name__ == "__main__":
    main()
