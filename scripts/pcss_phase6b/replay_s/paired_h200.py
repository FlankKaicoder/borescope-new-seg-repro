"""Join the exact A0 and S TRAIN schedules. Emit only counts and cryptographic digests."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.pcss_phase6b.b02.history import table as csv_out
from scripts.pcss_phase6b.b04.evidence import COVERAGE, GEOM, PACK, ROUND, SEEDS, checked, frozen, table
from scripts.pcss_phase6b.b04.audit import read_shard
from tools.exp18.common import digest, require, write_json_exclusive
from tools.pcss_phase4.replay_common import trace_signatures
from .checks import PROOFS
from .ledger import read_member, read_manifest, verified

FIELDS = ("step","epoch","images","raw_targets","ordered_sources_sha256")
FLAGS = ("filtered","candidates","roi","n","active")


def _historical(root, seed):
    out = {}
    audit = Path(__file__).resolve().parents[3]/"results/pcss_phase6b/b04"/f"a0_seed{seed}"/"audit.json"
    expected = json.loads(audit.read_bytes())["source"]["shard_pass_sha256"]
    for i in range(1,5):
        shard, _, pin = read_shard(root/ROUND/"b04/bridge",seed,i)
        require(expected[str(i)]==pin, "A0 candidate identities")
        for row in shard:
            require(row["step"] not in out, "A0 overlap")
            out[row["step"]] = row
    require(sorted(out)==list(range(1,4201)), "A0 bridge coverage")
    for old in frozen(root,seed):
        native = old["native"]
        b = out.pop(native["step"])
        if seed==42:
            traces = old["traces"]
            hsv = digest([trace_signatures(t)[1] for t in traces])
            geometry = digest([trace_signatures(t)[0] for t in traces])
            matching, trace = old["matching"]["sha256"], digest([t["trace_sha256"] for t in traces])
            slots = len(old["N_replay"])
            require(b["historical"]==[c["polygon_id"] for c in old["matching"]["selected_candidates"]]
                    and b["candidate_digest"]==digest(old["matching"]["candidates"]), "Historical Seed42")
        else:
            aux = old["auxiliary"]
            hsv, geometry, trace = old["hsv_sha256"], old["geometry_sha256"], old["trace_sha256"]
            matching, slots = aux["matching_sha256"], aux["normal_images"]
            require(b["historical"]==[c["polygon_id"] for c in aux["true_pairs"]]
                    and b["target"]==aux["roi_target_sha256"], "Historical Seed142")
        require(native["augmented_tensors_sha256"]==b["native"] and b["matching"]==matching and b["trace"]==trace,
                "Historic TRAIN step mismatch")
        yield native, hsv, geometry, dict(b,slots=slots)
    require(not out, "Unconsumed historical rows")


def _record(native,b04,lookup,ids):
    members = b04["candidates"]
    cells = {k:x for k,*x in members}
    chosen = set(b04["historical"])
    require(len(cells)==len(members) and chosen<=cells.keys() and len(chosen)==len(b04["historical"])
            and len({cells[k][0] for k in chosen})==b04["slots"]
            and all(lookup[k]["image_id"]==ids[x[0]] and x[1]>0 and len(x[-1])==64 for k,x in cells.items()),
            "Candidate, A or N source mismatch")
    return dict(images=native["images"], raw=native["raw_targets"], augmented=native["augmented_targets"],
                filtered=native["raw_targets"]-native["augmented_targets"], candidates=len(cells),
                roi=len(chosen), n=b04["slots"], active=int(bool(chosen)))


def joined(root, merged, pin):
    header = read_manifest(merged,pin)
    seed = header["seed"]
    require(header["recipe"]=="S" and header["configuration"]["matching"]["seed"]==seed, "Unpaired recipe")
    a0 = _historical(root,seed)
    previous = json.loads(verified(root/ROUND/"replay_s",f"rs_s_{seed}_proof01.json",PROOFS["S",seed]).read_bytes())
    probe, = [r for r in previous if r["mode"]=="baseline"]
    require(probe["manifest"] in header["shards"], "Initial E1 shard differs")
    geos = table(root/COVERAGE/"analysis-r3/train_geometry_exposures.csv", GEOM)
    targets = Counter(x["image_id"] for x in geos)
    lookup = {x["polygon_id"]:x for x in geos if x["trusted"]=="True"}
    require(len(geos)==1266 and len(targets)==668 and len(lookup)==521, "TRAIN catalogue")
    clock, identical, joint, records = [], [], [], []
    maxima = {tag:{"roi":(0,0),"n":(0,0)} for tag in ("A0","S")}
    changes = Counter()
    selected = {"A0":set(),"S":set()}
    for entry in header["epochs"]:
        epoch = entry["epoch"]
        rows = read_member(merged,header,entry)
        require(set(s[0] for r in rows for s in r["slots"])==targets.keys(), "TRAIN source set")
        totals = {"A0":Counter(),"S":Counter()}
        common = Counter()
        seen = {key:set() for key in totals}
        for i,row in enumerate(rows):
            old, hsv, geometry, baseline = next(a0)
            current, revised = row["native"],row["b04"]
            ids = [s[0] for s in row["slots"]]
            require(all(old[k]==current[k] for k in FIELDS) and row["hsv_sha256"]==hsv
                    and sum(targets[k] for k in ids)==current["raw_targets"], "Unpaired A order, population or HSV")
            if epoch==1:
                ref = probe["rows"][i]
                require([revised[k] for k in ("step","native","trace","target","slots")]
                        ==[ref[k] for k in ("step","native","trace","target","slots")]
                        and len(revised["historical"])==ref["roi"], "Preview drift")
            changes["geometry_changed"] += int(geometry!=row["geometry_sha256"])
            changes["input_changed"] += int(current["augmented_tensors_sha256"]!=old["augmented_tensors_sha256"])
            clock.append([current["step"],current["ordered_sources_sha256"],hsv])
            identical.append([current["augmented_tensors_sha256"],row["trace_sha256"]])
            joint.append([row["b04_sha256"],digest(row["candidate_rows"])])
            for tag,native,b in (("A0",old,baseline),("S",current,revised)):
                rec = _record(native,b,lookup,ids)
                keys = {x[0] for x in b["candidates"]}
                require(seen[tag].isdisjoint(keys), "Repeated candidate in a TRAIN epoch")
                seen[tag].update(keys)
                selected[tag].update(b["historical"])
                totals[tag].update(rec)
                for k,v in maxima[tag].items():
                    if rec[k]>v[0]:
                        maxima[tag][k]=(rec[k],current["step"])
            common["same_selected"] += len(set(baseline["historical"]) & set(revised["historical"]))
            common["same_candidates"] += len({x[0] for x in baseline["candidates"]} & {x[0] for x in revised["candidates"]})
            common["same_active"] += int(bool(baseline["slots"]) and bool(revised["slots"]))
        rec = totals["S"]
        require(rec["n"]==entry["n_images"] and all(rec[k]==entry[k] for k in ("augmented","candidates","roi")),
                "Merged exposure counts")
        for tag in totals:
            require(totals[tag]["images"]==668 and totals[tag]["raw"]==1266, "TRAIN epoch")
        records.append(dict(seed=seed,epoch=epoch,**{f"{tag}_{k}":v for tag in totals for k,v in totals[tag].items()},**common))
    require(next(a0,None) is None and len(clock)==len(identical)==len(joint)==4200, "Missing A0 or S steps")
    all_rows = Counter()
    for record in records:
        all_rows.update({k:v for k,v in record.items() if k not in ("epoch","seed")})
    require((all_rows["A0_candidates"],all_rows["A0_roi"],all_rows["A0_n"],all_rows["A0_active"],
             len(selected["A0"]))==SEEDS[seed], "Historical totals")
    signs = {k:dict(decreased=sum(r["S_"+k]<r["A0_"+k] for r in records),
                    increased=sum(r["S_"+k]>r["A0_"+k] for r in records)) for k in FLAGS}
    result = dict(scope="TRAIN_ONLY", seed=seed, recipe="S", epochs=200, steps=len(clock), guard=header["guard"],
        source_manifest_sha256=pin, recipe_sha256=header["recipe_sha256"], historical_archive_sha256=PACK[seed][1],
        preview_manifest_sha256=probe["manifest"], shards=header["shards"], paired_order_hsv_sha256=digest(clock),
        native_sha256=digest(identical), candidate_bindings_sha256=digest(joint), counts=all_rows,
        member_bytes=sum(r["bytes"] for r in header["epochs"]), peaks=maxima, changes=changes, epoch_signs=signs,
        unique={tag:len(keys) for tag,keys in selected.items()}, common_unique=len(selected["A0"]&selected["S"]),
        selection="historical matching separately applied to A0 and S, before B04 reassignment")
    return result,records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp18",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",required=True)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    result,rows = joined(args.exp18.absolute(),args.root.absolute(),args.manifest)
    print(json.dumps(result,sort_keys=True))
    if args.out:
        args.out.mkdir(exist_ok=False)
        csv_out(args.out/"epochs.csv",rows)
        write_json_exclusive(args.out/"PASS.json",result)


if __name__=="__main__":
    main()
