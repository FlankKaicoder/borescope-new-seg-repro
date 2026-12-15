"""Validate B03 exported snapshots; prepare private queues only. No label editing or training."""
from collections import Counter, defaultdict
import argparse
from datetime import datetime
from pathlib import Path
from hashlib import sha256
import csv
import json
import re

from build import Archive, CLASSES, HERE, SEAL, SEED, require

OPTIONS = {
    "quality": {"Q1", "Q2", "Q3", "Q4"}, "difficulty": {"D1", "D2", "D3", "UNKNOWN"},
    "action": {"KEEP", "EXPERT_PENDING", "RELABEL_CANDIDATE", "EXCLUDE_CANDIDATE"},
    "completeness": {"UNKNOWN", "COMPLETE", "MISSING"},
    "issue": {"UNKNOWN", "NONE", "CLASS", "EDGE", "SPLIT", "MISS", "BLOCK", "SOURCE", "OTHER"},
    "supcon": {"UNREVIEWED", "ACCEPT", "HOLD"}, "pcss": {"UNREVIEWED", "ACCEPT", "HOLD"},
}


def no_duplicate_keys(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, "Duplicated JSON key")
        result[k] = v
    return result


def validate(doc, frames):
    """Check that observations are bound to known frames, and verdicts to frozen V1 ordinals."""
    require(doc["schema"] == "pcss.b03.v1" and doc["pin"] == SEAL, "Foreign review identity")
    for k, row in doc["observations"].items():
        require(k in frames and row["id"] == k and row["reviewer"].strip()
                and len(row["observation"]) <= 1200 and isinstance(row["observation"], str), "Observation binding")
        require(datetime.fromisoformat(row["time"]).tzinfo, "Expected UTC time")
    for k, row in doc["records"].items():
        f = frames[row["frame"]]
        require(f["id"] in doc["observations"] and type(row["ordinal"]) is int
                and 0 <= row["ordinal"] < len(f["rois"]), "Frame key")
        r = f["rois"][row["ordinal"]]
        require(row["id"] == k == r["id"] and row["group"] == f["group"]
                and all(row[name] in choices for name, choices in OPTIONS.items())
                and row["reviewer"].strip() and len(row["reviewer"]) <= 40
                and row["note"].strip() and len(row["note"]) <= 2000
                and (r["pair"] or row["pcss"] == "UNREVIEWED")
                and (row["action"] != "KEEP" or row["quality"] in {"Q1", "Q2"}), "Invalid decision")
        require(datetime.fromisoformat(row["time"]).tzinfo, "Expected UTC time")


def read_returns(paths, frames):
    rows, files = defaultdict(list), {}
    for p in paths:
        require(p.is_file() and p.resolve(strict=True) == p.absolute()
                and re.fullmatch(r"B03_decisions_[\w.() -]+\.json", p.name)
                and p.stat().st_size < 32 * 1024 * 1024, "Expected a local B03 return JSON")
        body = p.read_bytes()
        doc = json.loads(body.decode("utf-8-sig"), object_pairs_hook=no_duplicate_keys)
        validate(doc, frames)
        digest = sha256(body).hexdigest()
        files[digest] = len(doc["records"])
        for k, row in doc["records"].items():
            if row not in rows[k]:
                rows[k].append(row)
    return rows, files


def verdict(alternatives):
    if not alternatives:
        return "UNREVIEWED"
    if len(alternatives) != 1:
        return "RECONCILE"
    x = alternatives[0]
    if x["action"] in {"RELABEL_CANDIDATE", "EXCLUDE_CANDIDATE"}:
        return x["action"]
    if x["action"] == "EXPERT_PENDING" or x["quality"] in {"Q3", "Q4"} or x["completeness"] == "MISSING":
        return "EXPERT_PENDING"
    return "KEEP_OPINION"


def output_csv(path, rows, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def output_json(path, content):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(content, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


def aggregate(frames, rows):
    opinions, screens, strata = [], [], []
    for f in frames.values():
        base = dict(frame=f["id"], split=f["split"], group=f["group"], queues="|".join(f["queues"]))
        items = []
        for r in f["rois"]:
            alternatives = rows.get(r["id"], [])
            reviewed = alternatives[0] if len(alternatives) == 1 else {}
            item = dict(**base, case=r["id"], label=r["label"], size=r["size"], level=r["level"],
                        tags="|".join(r["tags"]), pair=r["pairState"], risk=r["risk"], decision=verdict(alternatives),
                        **{k: reviewed.get(k, "") for k in OPTIONS})
            opinions.append(item)
            items.append(item)
        unresolved = sum(x["decision"] == "UNREVIEWED" for x in items)
        present = [x for x in items if x["decision"] != "UNREVIEWED"]
        core = all(x["decision"] == "KEEP_OPINION" and x["completeness"] == "COMPLETE" for x in items)
        status = ("UNREVIEWED" if not present else "PARTIAL" if unresolved else
                  "CORE_CANDIDATE" if core else "REVIEW_REQUIRED")
        screens.append(dict(**base, instances=len(items), unresolved=unresolved, review_status=status,
                            challenge_candidate=core and any(x["difficulty"] == "D3" for x in items),
                            correction_candidate=any(x["decision"] == "RELABEL_CANDIDATE" for x in items)))
        for tag in (*f["queues"], "all"):
            strata.append(dict(**base, stratum=tag, n_images=1, n_instances=len(items)))
    return opinions, screens, strata


def run(archive, page, out, public, returned):
    a = Archive(archive)
    require(page.name == "index.html" and page.resolve(strict=True) == page.absolute(), "Local review page")
    html = page.read_bytes()
    payload = html.decode("utf-8").split("const frames=", 1)[1].split(', pin="', 1)
    require(payload[1].startswith(SEAL), "Station pin")
    frames = {f["id"]: f for f in json.loads(payload[0])}
    queue = {r["case"]: r for r in a.rows("review/expert_queue.csv")}
    require(len(frames) == 822 and len(queue) == sum(len(f["rois"]) for f in frames.values()) == 1562,
            "Audit population")
    for f in frames.values():
        for i, r in enumerate(f["rois"]):
            x = queue[r["id"]]
            require(r["id"] == f["id"] + "_" + str(i) == x["case"] and x["cls"] == r["label"]
                    and x["group"] == f["group"] and f["split"] == x["split"], "Review case mismatch")
    opinions, files = read_returns(returned, frames)
    entries, screens, strata = aggregate(frames, opinions)
    out = out.resolve()
    require(not out.is_relative_to(a.root) and not out.is_relative_to(HERE.parents[2]), "Private outputs only")
    out.mkdir(parents=True, exist_ok=False)
    output_json(out / "records.json", dict(by_case=dict(opinions), returned_sha256=files))
    case_fields, frame_fields = list(entries[0]), list(screens[0])
    output_csv(out / "review_status.csv", entries, case_fields)
    output_csv(out / "frame_status.csv", screens, frame_fields)
    output_csv(out / "frozen_strata.csv", strata, list(strata[0]))
    output_csv(out / "unreviewed.csv", [x for x in entries if x["decision"] == "UNREVIEWED"], case_fields)
    output_csv(out / "followup.csv",
               [x for x in entries if x["decision"] not in ("UNREVIEWED", "KEEP_OPINION")], case_fields)
    output_csv(out / "corrections.csv", [x for x in entries if x["decision"] == "RELABEL_CANDIDATE"], case_fields)
    for s in ("train", "val"):
        output_csv(out / (s + "_core_candidates.csv"),
                   [x for x in screens if x["split"] == s and x["review_status"] == "CORE_CANDIDATE"], frame_fields)
    output_csv(out / "val_challenge_candidates.csv",
               [x for x in screens if x["split"] == "val" and x["challenge_candidate"]], frame_fields)
    for method in ("supcon", "pcss"):
        output_csv(out / (method + "_review.csv"),
                   [x for x in entries if x["split"] == "train" and (method == "supcon" or x["pair"])], case_fields)
    cross = [r for r in a.rows("context/cross_context.csv") if float(r["corr"]) >= .98]
    require(len(cross) == 7, "Source-check population")
    output_csv(out / "source_review.csv", cross, list(cross[0]))
    by_size, by_class = [], []
    for s in ("train", "val"):
        for st in ("all", "first", "priority", "control", "dispute", "source", "pair", "unused"):
            def units(key):
                return {x[key] for x in subset}
            subset = [x for x in entries if x["split"] == s and (st == "all" or st in x["queues"].split("|"))]
            by_size.append(dict(split=s, queue=st, images=len(units("frame")), groups=len(units("group")),
                                all_instances=len(subset), flagged_instances=sum(x["level"] == "review" for x in subset),
                                unreviewed=sum(x["decision"] == "UNREVIEWED" for x in subset)))
            for c in CLASSES:
                part = [x for x in subset if x["label"] == c]
                by_class.append(dict(split=s, queue=st, label=c, images=len({x["frame"] for x in part}),
                                     groups=len({x["group"] for x in part}), instances=len(part),
                                     **{band: sum(x["size"] == band for x in part)
                                        for band in ("tiny", "small", "medium", "large")}))
    summary = dict(phase="6B-B03", population=len(entries), frames=len(screens), seed=SEED,
                   return_files=len(files), known_verdicts=len(opinions), expert_gate="NOT_AUTOMATIC",
                   frame_status=Counter(x["review_status"] for x in screens),
                   decision_status=Counter(x["decision"] for x in entries),
                   reviewed_images_without_residual_gaps=sum(x["review_status"] == "CORE_CANDIDATE" for x in screens),
                   corrected_labels_written=0, changes_to_v1=0, split_changes=0, model_predictions_used=False,
                   review_assets={"original": 822, "instance": 1147, "group": 22, "pair": 497},
                   boundary="TRAIN and VAL only", source_alerts=len(cross), approval="REVIEW_ONLY")
    for folder in [out] + ([public] if public else []):
        if folder != out:
            folder.mkdir(parents=True, exist_ok=True)
        output_json(folder / "summary.json", summary)
        output_csv(folder / "queue_counts.csv", by_size, list(by_size[0]))
        output_csv(folder / "class_by_queue.csv", by_class, list(by_class[0]))
    output_json(out / "receipt.json", dict(station_sha256=sha256(html).hexdigest(), archive_sha256=SEAL,
                                           files={f.name: sha256(f.read_bytes()).hexdigest() for f in out.iterdir()}))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "page", "out", "public"):
        cli.add_argument("--" + key, type=Path, required=key != "public")
    cli.add_argument("--returned", nargs="*", type=Path, default=[])
    a = cli.parse_args()
    run(a.archive, a.page, a.out, a.public, a.returned)
