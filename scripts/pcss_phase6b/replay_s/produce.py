"""Seal bounded TRAIN-only replay shards. Verify the same A batch with J0, J1 and PCSS."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .ledger import RECIPES, SEEDS, read_epoch, read_manifest, save_epoch, seal
from .runtime import check_original, native_batches, prepare, projected, references, worker

BASE = Path("/root/p6final_20261214")


def fresh(path):
    out = path.absolute()
    require(out.resolve() == out and out.parent == BASE and out.name.startswith("rs_"), "Fresh replay root required")
    out.mkdir(exist_ok=False)
    return out


def check_environment(seed):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("PYTHONHASHSEED") == str(seed),
            "Supply CPU environment and seed-specific PYTHONHASHSEED")


def freeze(args):
    import resource
    check_environment(args.seed)
    require(1 <= args.start <= args.end <= 200 and 1 <= args.stride <= 8, "Epoch domain")
    out = fresh(args.out)
    (out / "epochs").mkdir()
    members = []
    with worker(out, args.seed, args.recipe, auxiliary=True) as state:
        write_json_exclusive(out / "BINDINGS.json", state.header)
        for epoch in range(args.start-1, args.end, args.stride):
            require(shutil.disk_usage(out).free > 2*1024**3, "Reserve")
            start = time.monotonic()
            refs = references(state, epoch)
            rows = []
            for i, batch, proof in native_batches(state, epoch):
                prep = prepare(state, batch, epoch, i, False)
                row = projected(state, proof, prep)
                check_original(row, refs[i], args.seed, args.recipe)
                rows.append(row)
                del prep, batch
            require(not state.assets.decodes["N"], "Unexpected N materialization while freezing geometry")
            entry = save_epoch(out, state.header, rows, epoch)
            members.append(entry)
            print(json.dumps(dict(**entry, seconds=round(time.monotonic()-start,2),
                  rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)), flush=True)
            del rows, refs
    pin = seal(out, state.header, members, state.guard.events)
    print("SEALED", pin, flush=True)


def merge(args):
    """Collect independent valid shards without modifying or renaming any old member."""
    out = fresh(args.out)
    (out / "epochs").mkdir()
    template, done, members, ancestry = None, set(), [], []
    for root, pin in args.shard:
        root = Path(root).absolute()
        require(root.parent == BASE and root.name.startswith("rs_"), "Unexpected source")
        header = read_manifest(root, pin, full=False)
        signature = {k:v for k,v in header.items() if k not in ("epochs","status","guard","shards")}
        template = template or signature
        require(template == signature, "Mismatched shard bindings")
        ancestry.append(pin)
        for item in header["epochs"]:
            epoch = item["epoch"]-1
            require(epoch not in done, "Overlapping shard")
            rows = read_epoch(root, pin, epoch)
            receipt = save_epoch(out, template, rows, epoch)
            require(receipt["rows_sha256"] == item["rows_sha256"], "Shard changed")
            members.append(receipt)
            done.add(epoch)
    require(done == set(range(200)), "Missing H200 coverage")
    pin = seal(out, dict(**template, shards=ancestry), members, header["guard"])
    print("SEALED", pin, flush=True)


def plan_rows(plan, plan_sha, epoch, header, manifest):
    from scripts.pcss_phase6b.b04.adapter import read_plan_epoch
    require(header["status"] == "SEALED_H200", "Reassignment requires a complete source ledger")
    rows = read_plan_epoch(plan, plan_sha, epoch)
    require(all(r["source_manifest_sha256"] == manifest and all(r[k] == header[k]
                for k in ("recipe","seed","recipe_sha256")) for r in rows), "Wrong plan bindings")
    return rows


def packets(state, root, manifest, epoch, mode, *, plan=None, plan_sha=None):
    """Yield exactly 21 CPU raw packets. Epoch zero-based, mode native/baseline/identity/strict."""
    from tools.exp18.formal_v2_cache import check_normal_tensors
    from tools.pcss_phase4.replay_common import auxiliary_part
    from tools.pcss_phase5.packets import prepared_packet
    from scripts.pcss_phase6b.b04.adapter import identity_row, rebind_batch

    require(mode in ("native","baseline","identity","strict")
            and (mode == "strict") == bool(plan and plan_sha)
            and (mode != "identity" or epoch == 0), "Replay mode")
    header = read_manifest(root, manifest, full=False)
    require(all(v == header[k] for k,v in state.header.items()), "Replay implementation or parameters differ")
    rows = read_epoch(root, manifest, epoch)
    plans = plan_rows(plan, plan_sha, epoch, header, manifest) if mode == "strict" else [None]*21
    refs = references(state, epoch) if mode != "strict" else [None]*21
    for i, batch, proof in native_batches(state, epoch):
        row, ref = rows[i], refs[i]
        require(all(row[k] == v for k,v in proof.items()), "Native A or trace differs")
        raw = dict(schema="PHASE6B_CPU_RAW_V1", native=row["native"], manifest_sha256=manifest, mode=mode,
                   row_sha256=digest(row), trace_sha256=row["trace_sha256"], plan_sha256=plan_sha)
        if mode == "native":
            raw["batch"] = batch
        else:
            prep = prepare(state, batch, epoch, i, mode == "baseline")
            if mode == "baseline":
                require(prep.plan.sha256 == row["b04"]["matching"]
                        and digest([c.to_dict() for c in prep.collection.candidates]) == row["b04"]["candidate_digest"],
                        "PCSS baseline candidate or selection drift")
            else:
                target = plans[i] if mode == "strict" else identity_row(
                    row["b04"], state.recipe, header["recipe_sha256"], manifest, prepared=prep)
                require(target["step"] == row["native"]["step"] and target["b04_sha256"] == row["b04_sha256"],
                        "Plan step or geometry")
                prep = rebind_batch(state.context, prep, target, seed=state.seed, epoch=epoch, batch_index=i,
                                    assets=state.assets, geometry=state.geometry)
            check_normal_tensors(prep)
            selected = [r.class_id for r in prep.plan.selected_candidates]
            raw.update(prepared=prep, matching_sha256=prep.plan.sha256,
                       frozen_exposure_by_class={str(k):selected.count(k) for k in range(7)})
            packet, _ = prepared_packet(raw, "pcss", state.context.index)
            details = auxiliary_part(prep, packet)
            if mode in ("baseline","identity"):
                require(details["roi_target_sha256"] == row["b04"]["target"]
                        and details["normal_images"] == row["b04"]["slots"]
                        and [q["polygon_id"] for q in details["true_pairs"]] == row["b04"]["historical"],
                        "Baseline PCSS target or slot differs")
                historical = {**details, "matching_sha256":row["b04"]["matching"]}
                check_original(row, ref, state.seed, state.recipe, decoded=historical)
            raw["auxiliary_evidence"] = details
            del packet, prep
        yield raw
        del batch, raw


def verify(args):
    header = read_manifest(args.root, args.manifest, full=False)
    check_environment(header["seed"])
    require(1 <= args.epoch <= 200, "Epoch")
    out = fresh(args.out)
    index = []
    start = time.monotonic()
    with worker(out, header["seed"], header["recipe"], auxiliary=args.mode != "native") as state:
        from tools.pcss_phase5.packets import prepared_packet
        for raw in packets(state, args.root, args.manifest, args.epoch-1, args.mode,
                           plan=args.plan, plan_sha=args.plan_sha):
            if args.mode == "native":
                for arm in ("j0","j1"):
                    packet, _ = prepared_packet(raw, arm, state.context.index)
                    require(packet["evidence"]["replay_trace_sha256"] == raw["trace_sha256"]
                            and packet["auxiliary"] is None and (packet["regions"] is None) == (arm == "j0"),
                            "Native J0/J1 packet")
                    del packet
            info = raw.get("auxiliary_evidence", {})
            index.append(dict(step=raw["native"]["step"], native=raw["native"]["augmented_tensors_sha256"],
                              trace=raw["trace_sha256"], n=info.get("n_replay_sha256"),
                              target=info.get("roi_target_sha256"), roi=info.get("matched_roi_count",0),
                              slots=info.get("normal_images",0)))
            del raw
        require(len(index) == 21 and (args.mode != "native" or not state.assets.decodes["N"]), "Epoch replay")
    summary = dict(recipe=header["recipe"], seed=header["seed"], epoch=args.epoch, manifest=args.manifest,
                   mode=args.mode, steps=len(index), seconds=round(time.monotonic()-start,2),
                   native_digest=digest([[r["native"],r["trace"]] for r in index]),
                   auxiliary_digest=digest([[r["target"],r["n"],r["roi"],r["slots"]] for r in index]),
                   roi=sum(r["roi"] for r in index), slots=sum(r["slots"] for r in index), guard=dict(state.guard.events))
    write_json_exclusive(out / "VERIFIED.json", dict(**summary, rows=index))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--seed", type=int, choices=SEEDS, required=True)
    f.add_argument("--recipe", choices=RECIPES, required=True)
    f.add_argument("--start", type=int, default=1)
    f.add_argument("--end", type=int, default=1)
    f.add_argument("--stride", type=int, default=1)
    f.set_defaults(action=freeze)
    m = sub.add_parser("merge")
    m.add_argument("--shard", nargs=2, action="append", required=True, metavar=("ROOT","SHA256"))
    m.set_defaults(action=merge)
    v = sub.add_parser("verify")
    v.add_argument("--root", type=Path, required=True)
    v.add_argument("--manifest", required=True)
    v.add_argument("--epoch", type=int, default=1)
    v.add_argument("--mode", choices=("native","baseline","identity","strict"), required=True)
    v.add_argument("--plan", type=Path)
    v.add_argument("--plan-sha")
    v.set_defaults(action=verify)
    for cmd in (f,m,v):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
