"""Offline V1 VAL audit for historical P5/P6 anchors and completed P7 arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from scripts.pcss_phase6b.analysis import common as c, native_order, reduce
from scripts.pcss_phase6b.engine import evaluation as val
from . import stats

BASE = c.BASE / "results/pcss_phase6b"
P6 = {
    "T02": ("c02", "70aa8e42b0f7061213eab98e308ab9eaa9e8b1bdbd65071bd12f8363e80b1bb5"),
    "T04": ("d04", "87e97bfe9183aef1de5054925a6fbb7925aaf216a50341a85754ed73d4b818b4"),
    "T05": ("d05", "8a49e7c1348f5ab2c077ebfdc36733a91fa080a31f04bff997258ee6a6aa89b5"),
    "T06": ("d06", "02320e4dc5657fb3c8c905f4bd5dd9a84deeeca24a47d51b999fafd3dd9e66a1"),
    "T07": ("d07", "2c8de050ac0c7b01497ba5c9921ac93030ff02ab01aedf0b6f65d39f19f982c8"),
    "T08": ("d08", "c12bddacf6ae540ee78bb2e186d652e0a1a534f7c90d747b3e75836f5a8bd8ba"),
}
P5 = {"P5J0": "j0", "P5J1": "j1", "P5J2": "pcss"}
EVIDENCE = "4b905ccf7f3ab21b09c844d1903fea5d2d8dcdc4e3f8c6e3123df6a8142408e9"
SPECIAL = {"T02": [175, 180], "T04": [175, 180], "T06": [180, 190], "T07": [180, 190]}
DATA = ("aps", "points", "strata", "contours", "identities", "native")


def save_sample(dest, head, records, order, arrays):
    keys = np.array(list(records))
    values = list(records.values())
    arrays.update(images=keys, order=order.astype("<i4"),
                  n_pred=np.array([len(r["conf"]) for r in values]),
                  n_gt=np.array([len(r["target_cls"]) for r in values]))
    for item in ("conf", "pred_cls", "target_cls", "tp_m", "tp"):
        arrays[item] = np.concatenate([r[item] for r in values])
    name = "{task}_{role}_{epoch:03d}.npz".format(**head)
    with (dest/name).open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return c.sha256(dest/name)


def record(data, dest, head, path, records, table, order=None, refs=None):
    with np.load(path, allow_pickle=False) as z:
        receipt = json.loads(str(z["receipt"]))
        matrices = {k: z["ap_"+k] for k in stats.DOMAINS}
    c.require(head["role"] == receipt["role"] and head["epoch"] == receipt["epoch"]
              and receipt["split"] == "VAL" and receipt["TEST"] == 0, "VAL identity")
    data["aps"].extend(stats.ap_rows(head, matrices))
    private = None
    if records is not None:
        if order is None:
            order = np.argsort(-np.concatenate([r["conf"] for r in records.values()])).astype("<i4")
        for domain in stats.DOMAINS:
            check = c.ap_matrix(list(records.values()), domain, order)
            c.require(np.allclose(check, matrices[domain], rtol=0, atol=1e-12), "Endpoint AP identity")
        report, arrays = stats.operating(head, records, table)
        for key, values in report.items():
            data[key].extend(values)
        if refs:
            expected = [v for v in refs if v["role"] == head["role"] and int(v["epoch"]) == head["epoch"]]
            for row in report["points"]:
                for item in expected:
                    if item["point"] == row["point"]:
                        c.require(all(float(item[k]) == row[k] for k in ("mask_tp", "mask_fp", "conf_ge")),
                                  "Historical operating changes")
        private = save_sample(dest, head, records, order, arrays)
    data["identities"].append(dict(**head, source=c.sha256(path), checkpoint=receipt["checkpoint_sha256"],
        state=receipt["role_state_sha256"], document=receipt["formal_standard_val_receipt_sha256"],
        evaluation=receipt["evaluation_sha256"], sample=private))


def csv_rows(path):
    with c.safe(path).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def historical_p5(root, task, table, dest, data):
    arm = P5[task]
    pin = next(r for r in csv_rows(BASE/"b01/analysis01/identity.csv") if r["arm"] == arm)
    path = c.safe(root/(arm+".npz"))
    c.require(c.sha256(path) == pin["sha256"], "P5 archive")
    c.safe(root/"run01"/(c.b01.RUN[arm]+".tar.gz"))
    records, receipt = c.b01.load_one(root, arm, *table[:2])
    c.require(receipt["sha256"] == pin["sha256"], "Historical VAL")
    head = dict(task=task, seed=42, role="MASTER", epoch=receipt["epoch"],
                best=True, last=receipt["epoch"] == 200, tail=None, special=False)
    record(data, dest, head, path, records, table)


def historical_refs(task, orders):
    e = BASE/"e00/evidence01"
    c.require(c.sha256(e/"EVIDENCE.json") == EVIDENCE, "Baseline evidence identity")
    c.require(c.sha256(e/"operating.csv") == c.read(e/"EVIDENCE.json")["tables"]["operating.csv"],
              "Operating hash")
    proof = c.read(BASE/P6[task][0]/"formal01/verification.json")
    c.require(proof["orders_sha256"] == c.sha256(c.safe(orders/"orders.json"))
              and proof["done_sha256"] == P6[task][1], "Historical order pin")
    return [r for r in csv_rows(e/"operating.csv") if r["task"] == task]


def served(root, task, table, dest, data, pin, orders):
    c.require(c.sha256(c.safe(root/"DONE.json")) == pin, "Complete arm required")
    done = c.read(root/"DONE.json")
    n, rem = divmod(done["effective_updates"], 21)
    c.require(done["stage"] == "formal" and done["status"] == "TRAIN_COMPLETE" and done["TEST"] == 0
              and done["seed"] in (42, 142) and n in (50, 200) and rem == 0 and done["val_passes"] == 4*n//5,
              "H200/F50 only")
    c.require(c.sha256(c.safe(root/"epochs.jsonl")) == done["epochs_sha256"], "Epoch journal")
    epochs = [json.loads(row) for row in (root/"epochs.jsonl").read_bytes().splitlines()]
    c.require([e["epoch"] for e in epochs] == list(range(1, n+1)), "Epoch count")
    refs = historical_refs(task, orders) if task in P6 else None
    if orders:
        native_order.validate(c.safe(orders), pin, n//5)
    joint = {role: [] for role in c.ROLES}
    for event in epochs[4::5]:
        epoch = event["epoch"]
        check = val.verify_epoch(root, epoch, deep=False)
        c.require(check == event["predictions"] and event["checkpoint"]["sha256"] == check["checkpoint_sha256"],
                  "Epoch identity")
        for role in c.ROLES:
            best = done["endpoint"]["best"][role]["epoch"]
            special = role == "MASTER" and epoch in SPECIAL.get(task, [])
            head = dict(task=task, seed=done["seed"], role=role, epoch=epoch, best=epoch == best,
                        last=epoch == n, tail=epoch >= n-25, special=special)
            for mode in ("FIXED", "STANDARD"):
                job = role+"_"+mode
                path = c.safe(root/"val"/f"validation_{epoch:03d}_{job}.json")
                doc = c.read(path)
                b, metrics = doc["binding"], doc["evaluation"]
                cfg = metrics["configuration"]
                c.require(c.sha256(path) == event["val"][job]["sha256"]
                          and c.digest(metrics) == doc["evaluation_sha256"]
                          and b["split"] == "VAL" and b["role"] == role and b["mode"] == mode
                          and b["stage"] == "formal" and b["seed"] == done["seed"]
                          and b["execution_id"] == task and b["epoch"] == epoch
                          and b["checkpoint_sha256"] == check["checkpoint_sha256"]
                          and b["evaluation_state_sha256"] == event["checkpoint"]["role_state_sha256"][role]
                          and b["evaluator_sha256"] == val.EVALUATOR_SHA256 and b["val_files_sha256"] == val.VAL_FILES_SHA
                          and b["prediction_view"] == "one_to_many" and cfg["precision"] == "FP32"
                          and cfg["conf"] == (.25 if mode == "FIXED" else .001)
                          and cfg["iou"] == .7 and cfg["max_det"] == 300 and cfg["fixed_conf"] == .25
                          and cfg["imgsz"] == 640 and cfg["mask_ratio"] == 4, "Evaluation settings or binding")
                summary, _ = reduce.summarize_metrics(metrics, role, mode, epoch)
                data["native"].append(dict(task=task, seed=done["seed"], **summary))
            joint[role].append((metrics["box_map"]+metrics["mask_map"], epoch))
            records = reduce.prediction(root, epoch, role, metrics, table, deep=True, orders=orders)
            stem = f"{epoch:03d}_{role}"
            npz = root/"predictions"/(stem+".npz")
            chosen = head["best"] or head["last"] or special
            order = native_order.order_for(orders, stem, list(records.values()), npz) if chosen and orders else None
            record(data, dest, head, npz, records if chosen else None, table, order, refs)
        if epoch % 50 == 0:
            print(task, epoch, "both roles verified", flush=True)
    for role in c.ROLES:
        fitness, epoch = max(joint[role])
        seal = done["endpoint"]["best"][role]
        c.require(epoch == seal["epoch"] and abs(fitness-seal["fitness"]) <= 1e-12, "Best identity")


def process(item):
    task, root, gt, dest, pin, orders = item
    table = c.load_gt_rows(gt)
    data = {key: [] for key in DATA}
    if task in P5:
        historical_p5(root, task, table, dest, data)
    else:
        served(root, task, table, dest, data, pin, orders)
    print(task, len(data["aps"]), "AP rows", flush=True)
    return data


def make_jobs(args):
    if args.history:
        c.require(not any((args.arm, args.orders, args.done_sha, args.task)), "Separate historical and new arms")
        root = c.safe(args.history)
        return ([(task, c.safe(root/"b01"), args.gt, args.private, None, None) for task in P5]
                + [(task, c.safe(root/tag/"input01"), args.gt, args.private, pin, c.safe(root/tag/"order01"))
                   for task, (tag, pin) in P6.items()])
    c.require(args.arm and args.done_sha and args.task and args.orders and c.label(args.task) not in {*P5, *P6},
              "New task requires a sealed arm and original confidence permutations")
    return [(args.task, c.safe(args.arm), args.gt, args.private, args.done_sha, args.orders)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "arm", "orders", "gt", "out", "private"):
        parser.add_argument("--"+name, type=Path, required=name in ("gt", "out", "private"))
    parser.add_argument("--done-sha")
    parser.add_argument("--task")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = parser.parse_args()
    args.gt = c.safe(args.gt)
    items = make_jobs(args)
    c.require(not args.private.resolve().is_relative_to(c.BASE)
              and not args.out.resolve().is_relative_to(args.private.resolve())
              and not args.private.resolve().is_relative_to(args.out.resolve())
              and not args.out.exists() and not args.private.exists(), "Fresh public/private destinations")
    for _, root, *_ in items:
        c.require(not args.out.resolve().is_relative_to(root)
                  and not args.private.resolve().is_relative_to(root), "Inputs are immutable")
    c.outdir(args.private)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        reports = list(pool.map(process, items))
    out = c.outdir(args.out)
    sizes, hashes = {}, {}
    for field in DATA:
        rows = [r for report in reports for r in report[field]]
        path = out/(field+".csv")
        c.csv_out(path, rows)
        sizes[field] = len(rows)
        hashes[field] = c.sha256(path)
    c.save_json(out/"REPLAY.json", dict(status="PASS", split="VAL", gt=c.GT_SHA, val=val.VAL_FILES_SHA,
        evaluator=val.EVALUATOR_SHA256, numpy=np.__version__, inputs=[i[0] for i in items],
        done={i[0]: i[4] for i in items if i[4]}, sizes=sizes, tables=hashes))
    print("PASS", sizes)


if __name__ == "__main__":
    main()
