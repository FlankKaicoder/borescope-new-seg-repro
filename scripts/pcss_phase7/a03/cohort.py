"""A03 TRAIN-only Windows evidence joins. The Windows side reads historical audit files only."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from scripts.pcss_phase6b.b04 import evidence as prior
from scripts.pcss_phase6b.b04.adapter import read_plan_epoch
from scripts.pcss_phase7.stages.inputs import REPLAY
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .identity import TRAIN, CATALOGUE, EXPECTED, validate

PINS = {
    42: ("d05","8a49e7c1348f5ab2c077ebfdc36733a91fa080a31f04bff997258ee6a6aa89b5",
         "a8ef662867df538392798806eed6ec6b828600b15d0868daa5843dfd3d53f74c"),
    142: ("d08","c12bddacf6ae540ee78bb2e186d652e0a1a534f7c90d747b3e75836f5a8bd8ba",
          "65c11fd16f09e275bb50b412c10d9888f089e973cb2c0768bd964e0ec115a830"),
}
WINDOWS = ((1,80),(41,120),(1,200))


def roster(root):
    archive = root/prior.ROUND
    pending = archive/"b03/returns"
    require(pending.resolve(strict=True)==pending and not any(
        p.name.startswith("B03_decisions_") and p.suffix.lower()==".json" for p in pending.iterdir()),
        "B03 returns require a separate reconciliation and a new gate")
    _, full, _ = prior.metadata(root)
    opinions = prior.opinion(full,archive/"b03/baseline/pcss_review.csv",prior.REVIEW)
    require(Counter(opinions.values())=={"UNREVIEWED":521},"B03 baseline changed")
    risky = {v["image_id"] for v in full.values() if v["risk"]}
    rows = {}
    for key,r in sorted(full.items()):
        rows[key] = dict(source=r["image_id"],group=r["group"],ordinal=int(r["ordinal"]),
                         cls=int(r["class_id"]),label=r["class_name"],scale=r["band"],tier=r["evidence"],
                         repair=r["repair"],n_sha256=r["n_sha256"],review_b03=opinions[key],
                         risk=r["risk"],flagged_frame=r["image_id"] in risky,
                         Q0=True,Q1=not r["risk"],Q2_candidate=r["image_id"] not in risky,
                         screen={k:float(r[k]) for k in ("fg_mae","bg_mae","mae_best","mae_zero","valid_gt")})
    provenance = dict(geometry=prior.GEOM,original_alerts=prior.SCREEN,screen=prior.PAIRS,review=prior.REVIEW,
                      plan={str(s):REPLAY[s][1] for s in REPLAY},train=TRAIN,catalogue=CATALOGUE)
    value = dict(schema="P7_A03_Q_V1",inputs=provenance,rows=rows,rows_sha256=digest(rows),decision_changes=0)
    validate(value)
    return value


def selection(archive, seed, cohort):
    name,receipt,pin = PINS[seed]
    folder = archive/name/"input01"
    done = json.loads(prior.checked(folder/"DONE.json",receipt))
    policy = json.loads((folder/"POLICY.json").read_bytes())
    native,plan = REPLAY[seed]
    require(digest(policy)==done["policy_sha256"] and done["stage"]=="formal" and done["TEST"]==0
            and done["arm"]=="pcss" and done["seed"]==seed and done["effective_updates"]==4200
            and policy["plan_sha"]==plan and policy["manifest"]==native and policy["config"]["recipe"]=="A0",
            "T05 or T08 bindings")
    per = prior.table(archive/f"b04/a0_seed{seed}/per_polygon.csv",pin)
    summary = {r["polygon"]:r for r in per}
    require(summary.keys()==cohort.keys() and len(per)==521,"B04 row identities")
    folder_plan = archive/f"b04/a0_seed{seed}_01/plan"
    header = json.loads(prior.checked(folder_plan/"SEALED.json",plan))
    require(header["source_manifest_sha256"]==native and header["seed"]==seed and header["recipe"]=="A0"
            and header["catalogue_sha256"]==CATALOGUE and header["native_sha256"]==TRAIN
            and header["review_sha256"]==prior.REVIEW and header["quality_sha256"]==prior.PAIRS,"Plan identity")
    steps = prior.checked(folder/"steps.jsonl",done["steps_sha256"]).splitlines()
    require(len(steps)==4200,"Incomplete ledger")
    exposures, tokens, pairs = Counter(), [], []
    for epoch in range(200):
        used = set()
        for row in read_plan_epoch(folder_plan,plan,epoch):
            step = row["step"]
            actual = json.loads(steps[step-1])
            keys = row["selected"]
            labels = Counter(cohort[k]["cls"] for k in keys)
            six = [labels[k] for k in prior.AUX]
            slots = len({cohort[k]["source"] for k in keys})
            require(len(keys)==len(set(keys))==len(row["target_sha256"]) and not used.intersection(keys)
                    and row["classes"]==[labels[k] for k in range(7)] and actual["step"]==step
                    and actual["epoch"]==epoch+1 and actual["selected_class_exposures"]==actual["class_exposures"]==six
                    and actual["active_rois"]==len(keys) and actual["normal_images"]==slots
                    and (not keys or actual["n_bn_unchanged"] is True), "Strict step drift")
            used.update(keys)
            exposures.update(keys)
            pairs.append((actual["native_batch_sha256"],actual["trace_sha256"]))
            tokens.append(keys)
    require(digest(pairs)==policy["native_sha256"], "TRAIN trace chain")
    for key,r in summary.items():
        x = cohort[key]
        require((r["image"],r["group"],r["label"],r["size"],r["risk"],r["opinion"],r["evidence"]) ==
                (x["source"],x["group"],x["label"],x["scale"],x["risk"],x["review_b03"],x["tier"])
                and int(r["strict"])==exposures[key] and (not x["risk"] or int(r["historical"])==exposures[key]),
                "Changed PCSS supervision")
    return tokens


def group_stats(rows):
    frame = {r["source"] for r in rows}
    group = {r["group"] for r in rows}
    return dict(polygons=len(rows),images=len(frame),groups=len(group),
                historical=sum(r["tier"]==EXPECTED[0] for r in rows),
                new_user=sum(r["tier"]==EXPECTED[1] for r in rows))


def report(value, plans):
    rows = value["rows"]
    levels = ("Q0","Q1","Q2_candidate","risk","flagged_frame")
    quality,windows,classes = [],[],[]
    for q in levels:
        keys = {k for k,v in rows.items() if v[q]}
        for label in ("ALL",*prior.CLASSES):
            members = [rows[k] for k in sorted(keys) if label=="ALL" or rows[k]["label"]==label]
            diffs = [r["screen"]["fg_mae"]-r["screen"]["bg_mae"] for r in members]
            quality.append(dict(level=q,label=label,**group_stats(members),
                                median_rgb_fg_minus_bg=round(median(diffs),5) if members else None,
                                nonpositive_rgb=sum(d<=0 for d in diffs)))
        for seed, selections in plans.items():
            for a,b in WINDOWS:
                steps = [[k for k in batch if k in keys] for batch in selections[(a-1)*21:b*21]]
                counts = Counter(k for batch in steps for k in batch)
                record = dict(level=q,seed=seed,first=a,last=b)
                slots = [len({rows[k]["source"] for k in batch}) for batch in steps]
                windows.append(dict(**record,steps=len(steps),active=sum(bool(s) for s in steps),rois=sum(counts.values()),
                                    n_slots=sum(slots),peak_n=max(slots),peak_roi=max(map(len,steps)),
                                    **group_stats([rows[k] for k in counts])))
                for name in prior.CLASSES:
                    selected = [k for k in counts if rows[k]["label"]==name]
                    classes.append(dict(**record,label=name,rois=sum(counts[k] for k in selected),
                                        **group_stats([rows[k] for k in selected])))
    return quality,windows,classes


def execute(root, out, public):
    value = roster(root)
    plans = {seed:selection(root/prior.ROUND,seed,value["rows"]) for seed in REPLAY}
    quality,windows,classes = report(value,plans)
    require(not out.exists() and out.resolve()==out and out.parent==root/"pcss-phase7-20261215"
            and out.name.startswith("a03") and not public.exists() and public.resolve()==public
            and public.parent==prior.ROOT/"results/pcss_phase7" and public.name=="a03","Fresh scoped outputs")
    out.mkdir()
    receipt = write_json_exclusive(out/"QUALIFICATION.json",value)
    doc = dict(status="PASS_A03_HISTORICAL_BINDINGS",schema=value["schema"],inputs=value["inputs"],
               identity=receipt["sha256"],rows_sha256=value["rows_sha256"],decision_changes=0,
               q2="candidate_only_pending_local_mask",formal_updates=0,TEST=0,
               historical_receipts={str(s):row[1] for s,row in PINS.items()},
               risks=dict(Counter(y for r in value["rows"].values() for y in r["risk"].split("+") if y)),
               selected={str(seed):digest(rows) for seed,rows in plans.items()})
    public.mkdir(parents=True)
    for name,items in (("levels",quality),("windows",windows),("windows_by_class",classes)):
        prior.output(public/(name+".csv"),items)
        doc[name+"_sha256"] = sha256(public/(name+".csv"))
    write_json_exclusive(public/"AUDIT.json",doc)
    write_json_exclusive(out/"AUDIT.json",doc)
    print(doc["status"],doc["identity"],doc["rows_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    execute(args.root.absolute(),args.out.absolute(),prior.ROOT/"results/pcss_phase7/a03")
