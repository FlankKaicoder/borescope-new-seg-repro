"""Read-only public Phase 7 evidence matrix. Run with python -B -m scripts.pcss_phase7.matrix.

One row per candidate, primary control, role and endpoint. Missing values are empty.
Sum completed_slot and credited_updates, never repeated per-contrast metadata.
A matched FORMAL01 registry row is mandatory for completion. MISSING means no
public formal result, not a conclusion about training or consumed resources.
Percentages use STANDARD. TP/FP/FN are fixed 0.25 mask counts unless named
box, exact125 (FP at exactly 125 TP), fp93 or fp70 (TP within a VAL FP cap).
Tail6 is the mean of the last six evaluation points. Delta = candidate - control.
No archives, private inputs, images, model states, inference or publication.
"""
import argparse
import csv
import hashlib
import io
import math
import sys
from contextlib import nullcontext
from functools import lru_cache
from statistics import fmean

from . import report
from .a04 import contrast as ct
from .replication import slots
from .storage import scope
from scripts.pcss_phase6b.analysis import common as c

require = c.require
PLAN = slots.X | slots.SLOTS
REGISTRY = ct.PUBLIC.parent/"experiment_registry.csv"
LABELS = {label:label.lower().replace(" ", "_") for label in c.LABELS}
FIELDS = {f"{d}_{k}":f"{d}_{k}" for d in ("mask", "box") for k in ("ap50_95", "ap50", "ap75")}
FIELDS["no_tip_mask_ap50_95"] = "no_tip_mask_ap50_95"
FIELDS.update({v+"_mask_ap50_95":ct.HEAD.get(k, v+"_")+"mask_ap50_95" for k,v in LABELS.items()})
COUNTS = ("mask_tp", "mask_fp", "mask_fn", "box_tp", "box_fp", "box_fn")
OPERATING = tuple(v+"_"+k for v in LABELS.values() for k in ("tp","fp")) + (
    "exact125_fp", "fp93_tp", "fp70_tp", "groups_hit")
HEAD = ("task","pool","name","kind","arm","seed","control","status","registry","registry_status",
        "completed_slot","credited_updates","reason","role","span","first","last","reference","ref_seed",
        "ref_first","ref_last","comparison","mask_group_ci025_pp","mask_group_ci975_pp","valid_group_draws")
TAIL = ("updates","supervision_s","supervision_scope","archive_bytes","receipt","receipt_sha256","done_sha256",
        "decision_sha256","semantic_recovery_bundle","semantic_recovery_commit","semantic_repair_count")
COLUMNS = (*HEAD, *(f"{k}_pct" for k in FIELDS), *COUNTS, *OPERATING,
           *(f"ref_{k}_pct" for k in FIELDS), *("ref_"+k for k in (*COUNTS,*OPERATING)),
           *(f"delta_{k}_pp" for k in FIELDS), *("delta_"+k for k in (*COUNTS,*OPERATING)), *TAIL)


def pin(path):
    return c.sha256(c.safe(path))


def csv_pin(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return hashlib.sha256(buf.getvalue().encode()).hexdigest()


def registered():
    """Only parse the fixed Phase 7 formal IDs. Never resolve paths from the registry."""
    keys = {f"PCSS-P7-{t}-FORMAL01".encode():t for t in PLAN}
    matches = {t:[] for t in PLAN}
    if REGISTRY.is_file():
        with c.safe(REGISTRY).open("rb") as f:
            header = next(csv.reader([next(f).decode("utf-8-sig")]))
            for line in f:
                task = keys.get(line.partition(b",")[0].strip(b'"'))
                if task:
                    rows = csv.DictReader([line.decode("utf-8")], fieldnames=header)
                    matches[task].append(next(rows))
    return matches


def registration(rows, path, sha):
    if not rows:
        return "UNREGISTERED", ""
    if (len(rows) != 1 or not sha or rows[0]["output_dir"] != path or
            rows[0]["data_manifest_sha256"] != sha or not rows[0]["status"] or not rows[0]["end_time"]):
        return "MISMATCH", ""
    state = rows[0]["status"]
    if not state.startswith(("PASS", "COMPLETE", "NEGATIVE", "VERIFIED")):
        return "NONFINAL", state
    return "MATCH", state


def verify_tables(folder, checks, names):
    require(set(checks) == set(names), "Table set")
    for name in names:
        path = folder/(name+".csv")
        require(pin(path) == checks[name]["sha256"], "Table digest")
        with c.safe(path).open(encoding="utf-8-sig", newline="") as f:
            require(sum(1 for _ in csv.reader(f))-1 == checks[name]["rows"] > 0, "Table count")


def upstream(task, doc, folder):
    lease, archive = doc["lease"], doc["archive"]
    require(doc["task"] == task and doc["status"] == "PASS_UPSTREAM_ARCHIVE" and doc["stage"] == "formal"
            and doc["budget"] == slots.BUDGET and doc["seed"] == PLAN[task]["seed"] == 42
            and doc["formal_updates"] == 2000 and doc["VAL"] == doc["TEST"] == 0
            and doc["checkpoints"] == 21 and doc["sessions"] > 0
            and archive["release_allowed"] is False and archive["states"] == (24 if task == "B03P" else 26)
            and archive["members"]-archive["states"] == doc["restored"] > 0
            and lease["status"] == "PASS" and lease["exit"] == 0 and lease["seed"] == "42"
            and lease["job"].startswith((task.lower()+"_formal",task.lower()+"_resume"))
            and 0 < lease["elapsed_ns"] <= lease["total_ns"] <= 162000*10**9, "Upstream receipt")
    require(all(scope.is_sha(doc[k]) for k in ("source","policy","prefix","gate","decision","claim","final_state"))
            and all(scope.is_sha(archive[k]) for k in ("index","inventory"))
            and all(a["bytes"] > 0 and a["members"] > 0 and scope.is_sha(a["sha256"]) and
                    scope.is_sha(a["receipt_sha256"]) for a in (archive,doc["log_archive"])), "Upstream archive")
    require(doc["tables"] == {"windows.csv":pin(folder/"windows.csv")}, "Update table hash")
    windows = ct.run.csv_rows(folder/"windows.csv")
    require([(w["task"],int(w["start"]),int(w["end"])) for w in windows] ==
            [(task,i-99,i) for i in range(100,2001,100)] and all(math.isfinite(float(w["loss"])) for w in windows),
            "Missing upstream steps")
    return [dict(updates=2000, supervision_s=lease["elapsed_ns"]/1e9,
                 supervision_scope="FINAL_SESSION" if doc["sessions"] > 1 else "FORMAL",
                 archive_bytes=archive["bytes"], done_sha256=doc["source"])]


def recovery_metadata(task, doc, archive):
    extension = scope.recovery(task,doc)
    protected = archive["protection"]
    if extension is None:
        require("semantic_boundaries" not in protected and "semantic_repair" not in doc, "Unexpected repair")
        return {}
    from .architectures.estimate import SMALL_JOBS,small_history
    require(doc["source"] == extension["parent_bundle"] and doc["source_commit"] == extension["parent_commit"]
            and doc["policy"] == scope.SMALL_POLICY and tuple(doc["jobs"]) == SMALL_JOBS
            and protected["semantic_boundaries"] == [145,150], "Wrong B04 source")
    detail = doc["semantic_repair"]
    applied = detail["applied_steps"]
    require(applied and applied[0] == 3072 and all(type(i) is int and i <= 4200 for i in applied)
            and sorted(set(applied)) == applied and detail["claim_sha256"] == scope.SMALL_CLAIM
            and detail["extension_sha256"] == scope.digest(scope.encoded(extension))
            and all(scope.is_sha(detail[k]) for k in ("steps_sha256","epochs_sha256")), "Invalid repair summary")
    jobs = []
    for path in sorted((ct.PUBLIC/"resources").glob("batch[0-9][0-9][0-9].csv")):
        for row in report.rows(path):
            if row["job"].startswith(("b04_formal","b04_resume")):
                jobs.append(dict(row, **{k:int(row[k]) for k in ("elapsed_ns","total_ns","exit")}))
    history = small_history(sorted(jobs,key=lambda j:j["total_ns"]),extension)
    require(history == detail["jobs"] and doc["supervision_s"] == sum(j["elapsed_ns"] for j in history)/1e9,
            "Cross-package supervision does not reconcile")
    return dict(semantic_recovery_bundle=extension["bundle"], semantic_recovery_commit=extension["code_commit"],
                semantic_repair_count=len(applied))


def downstream(task, doc, folder):
    spec = PLAN[task]
    n = scope.horizon(task)
    require(doc["status"] == "COMPLETE" and doc["task"] == task and doc["assignment"] == spec
            and doc["effective_updates"] == n*21 and doc["val_passes"] == 4*n//5
            and doc["TEST"] == doc["amp_skips"] == 0 and doc["jobs"]
            and all(j.startswith((task.lower()+"_formal",task.lower()+"_resume")) for j in doc["jobs"])
            and 0 < doc["supervision_s"] <= 162000
            and all(scope.is_sha(doc[k]) for k in ("done","source","policy","archive")), "Formal receipt")
    archive = report.verify_public(folder, task)
    protected = archive["protection"]
    require(archive["archive_sha256"] == doc["archive"] and archive["done_sha256"] == doc["done"]
            and archive["members"] == len(scope.names(task)) and archive["archive_bytes"] > 0
            and archive["non_weight_readback"] == archive["members"]-len(scope.points(task))
            and scope.is_sha(archive["receipt_sha256"]) and scope.is_sha(archive["sessions"])
            and protected["initial"] == 0 and protected["last"] == {r:n for r in c.ROLES}
            and protected["recovery"] == [n-5,n] and archive["cpu_sample_epochs"] == scope.samples(protected),
            "Restore or archive binding")
    replay = c.read(folder/"REPLAY.json")
    require(replay["inputs"] == [task] and replay["split"] == "VAL" and replay["val"] == ct.run.val.VAL_FILES_SHA
            and replay["evaluator"] == ct.run.val.EVALUATOR_SHA256 and replay["sizes"]["native"] == 4*n//5
            and replay["sizes"]["aps"] == 36*n//5 and replay["sizes"]["identities"] == 2*n//5, "VAL replay")
    require(doc["endpoints"] == pin(folder/"endpoints.csv") ==
            csv_pin(report.endpoints(folder, task, protected["best"], n)), "Endpoint table")
    proof = dict(seed=spec["seed"], horizon=n, sealed_best=protected["best"], done=doc["done"],
                 pin=archive["replay_sha256"])
    # trajectory reads only A04 public tables. Its first argument is unused for public projection.
    model = ct.trajectory(ct.PUBLIC, task, proof)
    model["metadata"] = dict(updates=n*21, supervision_s=doc["supervision_s"], supervision_scope="FORMAL",
                             archive_bytes=archive["archive_bytes"], done_sha256=doc["done"],
                             **recovery_metadata(task,doc,archive))
    if task == "B02":
        official = c.read(folder/"U32.json")
        require(official["status"] == "PASS_U32_FULL_BUDGET" and official["candidate"] == doc["done"]
                and official["reference"] == ct.run.P6["T02"][1] and official["updates_each"] == n*21
                and official["TEST"] == 0 and official["evaluator"] == replay["evaluator"], "U32 receipt")
    if task in ("S01","S02","S03","S04","D01","D03"):
        aux = folder.parent/"aux01"
        ledger = c.read(aux/"AUDIT.json")
        require(ledger["status"] == "PASS_AUX_LEDGER" and ledger["task"] == task and
                ledger["sources"][task]["done"] == doc["done"] and ledger["protocol"] == slots.BUDGET,
                "Auxiliary audit")
        names = ["resources","periods","val_delta"]
        if task in ("D01","D03"):
            names.append("exposure")
        verify_tables(aux, ledger["tables"], names)
    return model


def operating_values(model, role, epoch, op, side):
    result = {}
    points = model["points"]
    fixed = points.get((role, epoch, "fixed"))
    if fixed is None:
        require(model["task"] in ct.run.P5 and not op, "Missing fixed point")
        return result
    require(float(fixed["conf_ge"]) == .25, "Fixed threshold")
    for klass in ("burn","corrosion"):
        result[klass+"_fp"] = int(fixed[klass+"_fp"])
    nearest = points[role,epoch,"nearest_125"]
    if int(nearest["mask_tp"]) == 125:
        result["exact125_fp"] = int(nearest["mask_fp"])
    for limit in (93,70):
        point = points[role,epoch,f"max_tp_fp_le_{limit}"]
        require(int(point["mask_fp"]) <= limit, "Broken FP constraint")
        result[f"fp{limit}_tp"] = int(point["mask_tp"])
    strata = model["strata"]
    result["groups_hit"] = int(strata[role,epoch,"all"]["groups_hit"])
    for label,key in LABELS.items():
        result[key+"_tp"] = int(strata[role,epoch,label]["tp"])
    require(sum(result[key+"_tp"] for key in LABELS.values()) == int(fixed["mask_tp"]), "TP class sum")
    if op:
        require(set(op) == {"all", *LABELS} and
                all(float(r[side+"_threshold"]) == .25 and int(r[side+"_epoch"]) == epoch for r in op.values())
                and int(op["all"][side+"_groups_hit"]) == result["groups_hit"], "Fixed pair alignment")
        for k in ("tp","fp"):
            require(sum(int(op[label][side+"_"+k]) for label in LABELS) ==
                    int(op["all"][side+"_"+k]) == int(fixed["mask_"+k]), "Fixed class sum")
            for label,key in LABELS.items():
                name = key+"_"+k
                value = int(op[label][side+"_"+k])
                require(result.get(name,value) == value >= 0, "Point counts disagree")
                result[name] = value
    return result


def endpoint(model, row, op, side):
    first, last = row[side+"_first"], row[side+"_final"]
    role = row["role"]
    data = [model["values"][role,i] for i in range(first,last+1,5)]
    values = {col:100*fmean(item[field] for item in data)
              for col,field in FIELDS.items() if all(field in item for item in data)}
    values.update({key:fmean(item[key] for item in data) for key in COUNTS})
    if row["span"] != "tail6":
        values.update(operating_values(model, role, first, op, side))
    return values


def paired_row(row, base, model, operating, intervals):
    role, span = row["role"], row["span"]
    ref = base["task"]
    op = operating.get((ref,role,span), {})
    result = dict(role=role, span={"best":"Best","last":"Last","tail6":"Tail6"}[span],
                  first=row["new_first"], last=row["new_final"], ref_first=row["ref_first"],
                  ref_last=row["ref_final"], reference=ref, ref_seed=base["seed"])
    flags = []
    if base["seed"] != model["seed"]:
        flags.append("SEED_MISMATCH")
    if base["horizon"] != model["horizon"]:
        flags.append("UNEQUAL_HORIZON")
    if ref in ct.run.P5:
        flags.append("P5_MASTER_BEST_SAMPLES_ONLY")
    result["comparison"] = "|".join(flags) or "SAME_SEED_HORIZON"
    a = endpoint(base,row,op,"ref")
    b = endpoint(model,row,op,"new")
    for key in (*FIELDS,*COUNTS,*OPERATING):
        name = key+("_pct" if key in FIELDS else "")
        if key in b:
            result[name] = b[key]
        if key in a:
            result["ref_"+name] = a[key]
        if key in a and key in b:
            result["delta_"+key+("_pp" if key in FIELDS else "")] = b[key]-a[key]
    if span != "tail6" and (ref not in ct.run.P5 or (role == "MASTER" and span == "best") or op):
        pair = (f"{ref}_{role}_{row['ref_final']:03d}", f"{model['task']}_{role}_{row['new_final']:03d}", span)
        ci = intervals[pair]
        require(op and int(ci["draws"]) == 2000 and 0 < int(ci["valid"]) <= 2000
                and -100 <= float(ci["q025_pp"]) <= float(ci["q975_pp"]) <= 100 and
                abs(float(ci["observed_pp"])-result["delta_mask_ap50_95_pp"]) < 1e-9, "Bootstrap observed delta")
        result.update(mask_group_ci025_pp=float(ci["q025_pp"]), mask_group_ci975_pp=float(ci["q975_pp"]),
                      valid_group_draws=int(ci["valid"]))
    return result


def enrich(model):
    pub,_ = ct.archive_paths(ct.PUBLIC,model["task"])
    model["strata"] = {(r["role"],int(r["epoch"]),r["label"]):r for r in ct.run.csv_rows(pub/"strata.csv")
                       if r["task"] == model["task"] and r["point"] == "fixed" and r["size"] == "all"}
    return model


def comparison(task, doc, folder, model, load):
    path = folder/"CONTRAST.json"
    require(doc["contrast"] == pin(path), "Contrast digest")
    proof = c.read(path)
    refs = ct.design(task,None)
    require(proof["status"] == "PASS_CONTRAST" and proof["task"] == task and proof["split"] == "VAL"
            and proof["TEST"] == 0 and not proof["historical_check"] and not proof["replication_authorized"]
            and proof["pins"] == ct.PINS and proof["schedule"] == model["horizon"]
            and proof["gt"] == c.GT_SHA and proof["groups"] == 89 and proof["draws"] == ct.bs.N
            and proof["bootstrap_seed"] == ct.bs.SEED and proof["references"] == refs
            and [v["reference"] for v in proof["review"]] == refs and set(proof["sources"]) == {task,*refs},
            "Wrong comparison")
    verify_tables(folder, proof["tables"], ("metrics","summary","operating","paired","changes"))
    operating, intervals = {}, {}
    for r in ct.run.csv_rows(folder/"operating.csv"):
        if r["point"] == "fixed" and r["size"] == "all":
            group = operating.setdefault((r["reference"],r["role"],r["span"]), {})
            require(r["label"] not in group and r["candidate"] == task, "Duplicate operating row")
            group[r["label"]] = r
    for r in ct.run.csv_rows(folder/"paired.csv"):
        if (r["domain"],r["label"],r["metric"]) == ("mask","macro7","AP50_95"):
            key = r["reference"],r["candidate"],r["span"]
            require(key not in intervals, "Duplicate group interval")
            intervals[key] = r
    arms = {task:model, **{ref:load(ref) for ref in refs}}
    for key, arm in arms.items():
        source = proof["sources"][key]
        require(all(source[k] == arm[k] for k in ("pin","done","best","seed","horizon"))
                and (scope.is_sha(source["order"]) or key in ct.HIST), "Unverified comparator")
    rows, metrics, summary = [], [], []
    for ref in refs:
        full, short = ct.contrasts(arms[ref],model)
        metrics.extend(full)
        summary.extend(short)
        rows.extend(paired_row(r,arms[ref],model,operating,intervals) for r in short if r["span"] != "same_epoch")
    require(len(rows) == 6*len(refs) and all(csv_pin(series) == proof["tables"][name]["sha256"]
            for name,series in (("metrics",metrics),("summary",summary))), "Contrast does not reproduce")
    return rows


def matrix():
    """Read a fresh immutable view on each invocation. A missing arm cannot authorize a dependent contrast."""
    registry = registered()

    @lru_cache(None)
    def load(task):
        if task in ct.HIST:
            return enrich(ct.trajectory(ct.PUBLIC,task,ct.frozen(ct.PUBLIC,task)))
        folder = ct.PUBLIC/task.lower()/"formal01"
        doc = c.read(folder/"RESULT.json")
        return enrich(downstream(task,doc,folder))

    def reference(task):
        if task not in ct.HIST:
            home = ct.PUBLIC/task.lower()
            path = home/"formal01/RESULT.json"
            require(registration(registry[task], path.relative_to(c.BASE).as_posix(), pin(path))[0] == "MATCH",
                    "Control is not registered")
            doc = c.read(path)
            proof = home/"contrast01/CONTRAST.json"
            require(doc["contrast"] == pin(proof), "Missing control contrast")
            check = c.read(proof)
            require(check["task"] == task and check["status"] == "PASS_CONTRAST" and
                    check["sources"][task]["done"] == doc["done"], "Wrong control result")
            verify_tables(proof.parent,check["tables"],("metrics","summary","operating","paired","changes"))
        return load(task)

    for task,spec in PLAN.items():
        pre = spec["kind"] == "P2000"
        folder = ct.PUBLIC/task.lower()/"formal01"
        path = folder/("AUDIT.json" if pre else "RESULT.json")
        receipt = path.relative_to(c.BASE).as_posix()
        common = dict(task=task, pool="X" if task in slots.X else "CONDITIONAL",
                      **{k:spec[k] for k in ("name","kind","arm","seed","control")},
                      decision_sha256=slots.PINS.get(task,slots.BUDGET), receipt=receipt,
                      status="MISSING", registry="UNREGISTERED", completed_slot=0, credited_updates=0)
        stage = "RECEIPT"
        try:
            sha = pin(path) if path.exists() else None
            reg,state = registration(registry[task],receipt,sha)
            common.update(registry=reg,registry_status=state)
            if not sha:
                common.update(status="INCOMPLETE" if folder.exists() or registry[task] else "MISSING",
                              reason="NO_FORMAL_RECEIPT")
                yield common
                continue
            common["receipt_sha256"] = sha
            if reg in ("NONFINAL", "MISMATCH"):
                common.update(status="INCOMPLETE" if reg == "NONFINAL" else "INVALID", reason="REGISTRY_"+reg)
                yield common
                continue
            doc = c.read(path)
            if pre:
                stage = "UPSTREAM"
                detail = upstream(task, doc,folder)
            else:
                stage = "FORMAL"
                model = load(task)
                stage = "COMPARISON"
                context = nullcontext()
                if task in slots.SLOTS:
                    from .replication.eval import activate
                    context = activate(spec)
                with context:
                    detail = comparison(task,doc,folder.parent/"contrast01",model,reference)
                detail[0].update(model["metadata"])
            stage = "FINAL_RECEIPT"
            require(pin(path) == sha, "Receipt changed")
            complete = reg == "MATCH"
            common.update(status="COMPLETE" if complete else "VERIFIED_UNREGISTERED")
            if complete:
                detail[0].update(completed_slot=1, credited_updates=detail[0]["updates"])
            for row in detail:
                yield common | row
        except (OSError, KeyError, IndexError, TypeError, AttributeError, ValueError, RuntimeError,
                csv.Error, ArithmeticError) as exc:
            common.update(status="INCOMPLETE" if isinstance(exc, FileNotFoundError) else "INVALID",
                          reason=stage+"_"+type(exc).__name__)
            yield common


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in matrix():
        writer.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in row.items()})


if __name__ == "__main__":
    main()
