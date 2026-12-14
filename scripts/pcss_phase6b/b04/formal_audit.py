"""Offline A0 PCSS provenance. Self-check only reads sealed TRAIN metadata and writes nothing."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import re

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.pairing import CandidateExposure
from scripts.pcss_phase6b.analysis import fairness
from scripts.pcss_phase6b.dense import fairness as dense_fairness
from scripts.pcss_phase6b.p00.archive import exclusion, guarded, load_bytes
from scripts.pcss_phase6b.replay_s import strict_receipts
from scripts.pcss_phase6b.replay_s.ledger import read_manifest, read_member
from scripts.pcss_phase6b.replay_s.produce import plan_rows
from scripts.pcss_phase6b.rotation import scope, transfer
from .adapter import TruePlan
from .audit import OUTPUT, report
from .build_plan import bind_native
from .evidence import (AUX, CATALOGUE, CLASSES, COVERAGE, GEOM, KEYS, PAIRS, REVIEW, ROOT, ROUND, SIZES,
                       TRAIN, WEIGHTS, checked, frozen, opinion, output, pin_set, table)
from .schedule import bind_candidate_plan, exposures

CHECKS = {42: "f49e79488c6fac27af2f38e53d1834c9de8ab67445664cfb1c011c65dc0a7eba",
          142: "1fe5318d0ce7faf3bb7a37cd1f97f3f5060087c0c1a71b79aed6249ad494cc03"}
EXPECTED = {42: "985683b09759b2b863f3c7016bae13e7b58055c6a2d37fbd41b3a9ed651c5e00",
            142: "74536f0a4d9b5058c5161809d23582097bf7e0d87ff1f584807c963faa3e234e"}
SCREEN_CSV = "f6b5320da5320fa39f6930f91daabb0167a27bab893026d0b85a14d4e319482f"
FIELDS = ("matching_sha256", "n_replay_sha256", "roi_target_sha256")
HEADS = {"native": "yolo26n-seg", "dense": dense_fairness.ARCH}
VARIABLE = {"a_row", "a_slot", "augmentation_sha256", "mask_sha256", "p3_cells",
            "native_post_format_ordinal", "has_real_crossgroup_B"}


def safe_dir(path):
    p = Path(path).absolute()
    require(not any(exclusion(x) == "protected" or x.lower() in {"val","validation"} for x in p.parts),
            "Only metadata directories are permitted")
    guarded(p, True)
    return p


def source_json(path, pin, *, crlf=False):
    """Git text checkout only. Private inputs always require their exact original bytes."""
    raw = load_bytes(path).replace(b"\r\n", b"\n")
    if crlf:
        raw = raw.replace(b"\n", b"\r\n")
    require(hashlib.sha256(raw).hexdigest() == pin, "Source text changed")
    return json.loads(raw)


def review_empty(work):
    folder = safe_dir(work/"b03/returns")
    require(not any(folder.iterdir()), "B03 review changed. Recheck eligibility before attributing these plans")


def cohort(root):
    work = root/ROUND
    review_empty(work)
    # Read the pinned numeric screen, never the rendered diagnostic panels.
    rows = table(root/COVERAGE/"analysis-r3/train_geometry_exposures.csv", GEOM)
    sources = defaultdict(list)
    for r in rows:
        sources[r["image_id"]].append(r)
    roster = {r["polygon_id"]: r for r in rows if r["trusted"] == "True"}
    flags = table(work/"b04/source02/screen.csv", SCREEN_CSV)
    require(len(rows) == 1266 and len(sources) == 668 and len(roster) == 521 and pin_set(roster) == KEYS
            and len(flags) == len({f["polygon"] for f in flags}) == 73, "TRAIN roster")
    for x in roster.values():
        x["risk"] = ""
        require(x["class_name"] == CLASSES[int(x["class_id"])] and x["band"] in SIZES, "Class or scale")
    for f in flags:
        require(roster[f["polygon"]]["n_sha256"] == f["n_sha256"], "Screen changed")
        roster[f["polygon"]]["risk"] = f["risk"]
    states = opinion(roster, work/"b03/baseline/pcss_review.csv", REVIEW)
    require(set(states.values()) == {"UNREVIEWED"} and sum(bool(r["risk"]) for r in roster.values()) == 51,
            "Only the original frozen screening snapshot is supported")
    return roster, sources, states


def original_42(raw, row, picked, static):
    """Full native pool order determines every strict N row, including unpaired neighbours."""
    b = row["b04"]
    old = raw["matching"]
    require(raw["native"] == row["native"] and digest(raw["traces"]) == row["compact_traces_sha256"]
            and old["sha256"] == b["matching"] and digest(old["candidates"]) == b["candidate_digest"]
            and [x["polygon_id"] for x in old["selected_candidates"]] == b["historical"], "Seed42 reference")
    pool = raw["coverage"]["native_region_rows"]
    require([p["row_index"] for p in pool] == list(range(len(pool)))
            and all(p["p3_cells"] > 0 for p in pool), "Invalid A pool")
    candidates = {}
    for x, (k, a, slot, ordinal, mask, identity) in zip(old["candidates"], row["candidate_rows"], strict=True):
        require(digest(x) == identity and x["polygon_id"] == pool[a]["polygon_id"] == k
                and x["a_slot"] == slot == pool[a]["slot"] and x["a_row"] == a
                and x["native_post_format_ordinal"] == ordinal and x["mask_sha256"] == mask,
                "Seed42 candidate identity")
        invariant = {key: v for key, v in x.items() if key not in VARIABLE}
        require(static.setdefault(k, invariant) == invariant, "A static TRAIN descriptor changed")
        candidates[k] = x

    def indices(keys):
        slots = {candidates[k]["a_slot"] for k in keys}
        remap = {p["polygon_id"]: n for n, p in enumerate(x for x in pool if x["slot"] in slots)}
        return [remap[k] for k in keys]

    require(indices(b["historical"]) == old["n_rows"], "Seed42 historical sparse N order")
    return ([CandidateExposure.from_mapping(candidates[k]) for k in picked], indices(picked),
            digest(raw["N_replay"]), False)


def sparse_142(picked, old, refs, old_slots, new_slots, sizes):
    """Only use unique offsets. Never enumerate possible row maps or consult a target hash."""
    # A pool rows are in source-slot order. The old positions anchor the compacted pool.
    # Within a slot all intervening A rows survive this compaction, even non-candidates.
    anchors, known = {}, defaultdict(list)
    for k, (a, slot, ordinal, _, _) in refs.items():
        known[slot].append((a, ordinal))
        if k in old:
            require(anchors.setdefault(slot, old[k]-a) == old[k]-a, "Inconsistent sparse row offset")
    require(set(anchors) == old_slots, "Missing historical anchor")
    # A source with M labels can only lose rows. Its candidate positions give a lower bound.
    widths = {}
    for slot, values in known.items():
        span = max(v[0] for v in values)-min(v[0] for v in values)+1
        require(span <= sizes[slot], "Native slot capacity")
        if span == sizes[slot]:
            widths[slot] = span
    result = []
    for k in picked:
        a, slot, ordinal, _, _ = refs[k]
        if slot in anchors:
            delta = {s for s in old_slots ^ new_slots if s < slot}
            if not delta <= widths.keys():
                return None
            n = a + anchors[slot] + sum(widths[s] * (1 if s in new_slots else -1) for s in delta)
        else:
            earlier = {s for s in new_slots if s < slot}
            start = next((index for index, j in known[slot] if j == 0), None)
            if start is None or not earlier <= widths.keys():
                return None
            n = sum(widths[s] for s in earlier) + a - start
        result.append(n)
    require(sorted(set(result)) == result and all(n >= 0 for n in result), "Invalid compact row ordering")
    return result


def original_142(raw, row, picked, static, sources):
    """Compact Seed142 lacks all A pool neighbours. Infer only facts forced by TRAIN metadata."""
    b, aux = row["b04"], raw["auxiliary"]
    require(all(row[k] == raw[k] for k in ("native","trace_sha256","geometry_sha256","hsv_sha256","compact_traces_sha256"))
            and aux["matching_sha256"] == b["matching"] and aux["roi_target_sha256"] == b["target"]
            and [p["polygon_id"] for p in aux["true_pairs"]] == b["historical"], "Seed142 reference")
    refs = {k: v for k, *v in row["candidate_rows"]}
    old = {p["polygon_id"]: p["donor_n_row"] for p in aux["true_pairs"]}
    old_slots = {refs[k][1] for k in old}
    new_slots = {refs[k][1] for k in picked}
    sizes = [len(sources[sid]) for sid, _ in row["slots"]]
    require(sum(sizes) == row["native"]["raw_targets"] and all(sizes), "Source totals")
    for p in aux["true_pairs"]:
        k = p["polygon_id"]
        require(p["a_slot"] == refs[k][1] and p["native_ordinal"] == refs[k][2]
                and p["n_sha256"] == static[k]["n_sha256"] and p["has_supervision"], "True pair")
    p3 = {c[0]: c[2] for c in b["candidates"]}
    candidates = []
    for k in picked:
        a, slot, ordinal, mask, identity = refs[k]
        sid, trace = row["slots"][slot]
        base = static[k]
        require(sid == base["source_id"], "Source identity")
        # has_real_crossgroup_B is metadata of the original collection, not an actual B donor.
        present = any(static[q]["class_id"] == base["class_id"] and static[q]["group_id"] != base["group_id"]
                      for q in refs)
        possible = any(int(x["class_id"]) == base["class_id"] and x["group"] != base["group_id"]
                       for owner, _ in row["slots"] for x in sources[owner])
        if not present and possible:
            continue
        item = CandidateExposure(**base, a_row=a, a_slot=slot, native_post_format_ordinal=ordinal, p3_cells=p3[k],
                                 mask_sha256=mask, augmentation_sha256=trace, has_real_crossgroup_B=present)
        require(item.identity_sha256 == identity, "Seed142 static descriptor or candidate changed")
        candidates.append(item)
    rows = sparse_142(picked, old, refs, old_slots, new_slots, sizes)
    return candidates, rows, aux["n_replay_sha256"], len(candidates) != len(picked)


def expected(row, rule, raw, static, sources, roster):
    b, s = row["b04"], row["seed"]
    picked = rule["selected"]
    batch = bind_native(row, roster, s)
    cells = batch.cells
    keys = set(picked)
    old_slots = {cells[k].slot for k in batch.original}
    new_slots = {cells[k].slot for k in picked}
    classes = Counter(int(roster[k]["class_id"]) for k in picked)
    require(rule["b04_sha256"] == row["b04_sha256"] and rule["step"] == b["step"]
            and [k for k in cells if k in keys] == picked
            and [cells[k].target for k in picked] == rule["target_sha256"]
            and [classes[i] for i in range(7)] == rule["classes"] and classes[5] == 0
            and len(old_slots) == len(new_slots) == b["slots"], "Unbound step selection")
    if s == 42:
        candidates, n_rows, prior_n, missing = original_42(raw, row, picked, static)
    else:
        candidates, n_rows, prior_n, missing = original_142(raw, row, picked, static, sources)
    match = None
    if not missing and n_rows is not None:
        epoch, index = divmod(batch.step-1, 21)
        choice = TruePlan(tuple(candidates), digest(rule), epoch, index)
        bound = choice.bind_n_rows(dict(zip(choice.a_rows, n_rows, strict=True)))
        require(list(bound.selected_a_slots) == sorted(new_slots), "Sparse N slot mismatch")
        match = bound.sha256
    target = b["target"] if picked == b["historical"] else (cells[picked[0]].target if len(picked) == 1 else None)
    n_pin = prior_n if new_slots == old_slots else None
    return batch, dict(step=batch.step, native_batch_sha256=batch.native, trace_sha256=batch.trace,
                       class_exposures=[classes[c] for c in AUX], normal_images=len(new_slots),
                       matching_sha256=match, roi_target_sha256=target, n_replay_sha256=n_pin,
                       unresolved_n_rows=n_rows is None, unresolved_descriptor=missing,
                       prior_matching_sha256=b["matching"], prior_n_sha256=prior_n)


def compare(actual, ref):
    step = ref["step"]
    require(all(actual[k] == ref[k] for k in ("step","native_batch_sha256","trace_sha256",
                                               "class_exposures","normal_images")), f"TRAIN identity at U{step}")
    for k in FIELDS:
        require(isinstance(actual[k], str) and re.fullmatch("[0-9a-f]{64}", actual[k])
                and (ref[k] is None or actual[k] == ref[k]), f"{k} evidence at U{step}")
    require(actual["matching_sha256"] != ref["prior_matching_sha256"]
            and (ref["n_replay_sha256"] is not None or actual["n_replay_sha256"] != ref["prior_n_sha256"]),
            f"Historical binding reused at U{step}")


def histories(root, seed, roster, sources, states, static):
    """Yield the expected identity of every step before reading any formal artifact."""
    work = root/ROUND
    checks = source_json(OUTPUT/f"a0_native_{seed}/CHECKED.json", CHECKS[seed])
    info = json.loads(checked(work/f"b04/a0_seed{seed}_01/VERIFIED.json", checks["verified_sha256"]))
    ledger = work/f"b02/rs_a0_{seed}_merged01"
    plan = work/f"b04/a0_seed{seed}_01/plan"
    header = read_manifest(ledger, info["source_manifest_sha256"])
    require(header["recipe"] == info["recipe"] == "A0" and header["seed"] == info["seed"] == seed
            and info["manifest_sha256"] == checks["plan_manifest_sha256"]
            and info["native_sha256"] == TRAIN and info["catalogue_sha256"] == CATALOGUE
            and info["quality_sha256"] == PAIRS and info["review_sha256"] == REVIEW and info["floor"] == 9,
            "Only pinned strict A0 plans are supported")
    original = frozen(root, seed)
    batches, plan_keys, refs = [], [], []
    for e, entry in enumerate(header["epochs"]):
        plans = plan_rows(plan, info["manifest_sha256"], e, header, info["source_manifest_sha256"])
        for row, rule in zip(read_member(ledger, header, entry), plans, strict=True):
            b, ref = expected(row, rule, next(original), static, sources, roster)
            batches.append(b)
            plan_keys.append(rule["selected"])
            refs.append(ref)
    require(next(original, None) is None and set(static) == set(roster) and len(refs) == 4200
            and digest([(x.native,x.trace) for x in batches]) == checks["native_batches_and_traces_sha256"]
            and bind_candidate_plan(batches, plan_keys, roster, states, "strict", seed,
                                    header["recipe_sha256"], CATALOGUE, REVIEW) == info["schedule_sha256"],
            "Incomplete TRAIN binding")
    require(digest(refs) == EXPECTED[seed], "Independent reference changed")
    return dict(seed=seed, refs=refs, batches=batches, selected=plan_keys, info=info,
                code=header["code"], proof=checks, private=plan.parent)


def provenance(bundle):
    """Count evidence at the step, ROI and N-image levels separately."""
    refs = bundle["refs"]
    modes = {key: [r for r in refs if r[key] is not None] for key in FIELDS}
    modes["all_three"] = [r for r in refs if all(r[k] is not None for k in FIELDS)]
    modes["all_planned"] = refs
    counts = {name: dict(steps=len(rows), active_steps=sum(r["normal_images"] > 0 for r in rows),
                         rois=sum(sum(r["class_exposures"]) for r in rows),
                         slots=sum(r["normal_images"] for r in rows)) for name, rows in modes.items()}
    return dict(seed=bundle["seed"], available_comparisons=counts,
                unresolved_n_row_steps=sum(r["unresolved_n_rows"] for r in refs),
                unresolved_descriptor_steps=sum(r["unresolved_descriptor"] for r in refs),
                expected_digest=digest(refs))


def selfcheck(bundle):
    # Mutate only an in-memory comparison fixture. There is no simulated formal journal or result.
    ref = next(r for r in bundle["refs"] if r["normal_images"] and all(r[k] for k in FIELDS))
    compare(ref, ref)
    for key in (*FIELDS,"step","normal_images","trace_sha256","native_batch_sha256","class_exposures"):
        bad = dict(ref)
        bad[key] = "0"*64 if isinstance(ref[key], str) else []
        try:
            compare(bad, ref)
        except ValueError:
            continue
        raise ValueError("Negative control accepted")
    require(sparse_142(["new"], {"old": 0}, {"new":(2,1,1,"",""), "old":(0,0,0,"","")},
                       {0}, {1}, [1,2]) is None, "Ambiguous new row was guessed")


def audit_steps(head, start, policy, done, steps, refs):
    """Check one head in isolation. Keep the CPU replay projection independent of the loss schema."""
    b = start["bindings"]
    require(head in HEADS and policy["architecture"] == HEADS[head] and b["prediction_view"] == "one_to_many"
            and start["arm"] == "pcss" and start["recipe"] == "A0", "Unexpected J2 architecture, recipe or view")
    tags = (start, policy["config"], b)
    if head == "native":
        require(all("objective" not in item for item in tags) and "architecture" not in b
                and "end2end" not in start, "Dense binding in native J2")
        context = nullcontext()
    else:
        require(all(item.get("objective") == dense_fairness.OBJECTIVE for item in tags)
                and b.get("architecture") == HEADS[head] and start.get("end2end") is False,
                "Missing independent Dense J2 policy")
        # The wrapper temporarily sets gains() for the shared training validator.
        # No collect(), evaluation or L1 check is called from this exposure-only entry point.
        context = dense_fairness.dense_context({}, {})
    actual, triplets = [], []
    with context:
        protocol = fairness.protocol(start, policy, done)
        scope.verify_clock(steps, False, policy, done)
        for line, ref in zip(steps.splitlines(), refs, strict=True):
            row = json.loads(line)
            fairness.training(row, ref["step"], start)
            if head == "native":
                dense_fairness.dual_parts(row, ref["step"])
            compare(row, ref)
            actual.append([row[k] for k in strict_receipts.KEYS])
            triplets.append([row[k] for k in FIELDS])
    strict_receipts.verify_rows(actual, 1, 4200)
    return dict(head=head, architecture=HEADS[head], protocol_sha256=protocol, budget_steps_checked=len(actual),
                rows_sha256=digest(actual), logged_triplets_sha256=digest(triplets))


def formal_inputs(bundle, archive, recovered, receipt_sha, *, head):
    """Authenticate the four TRAIN inputs to the independently pinned Windows inventory."""
    archive, recovered = safe_dir(archive), safe_dir(recovered)
    receipt = json.loads(checked(archive/transfer.RECEIPT, receipt_sha))
    plan = json.loads(checked(archive/transfer.PLAN, receipt["remote_inventory_sha256"]))
    record = json.loads(load_bytes(recovered/"RECOVERY.json"))
    task = record["task"]
    scope.inventory_check(plan, task, "pcss")
    seed, info = bundle["seed"], bundle["info"]
    require(receipt["status"] == "VERIFIED" and receipt["schema"] == scope.SCHEMA and receipt["stage"] == "formal"
            and receipt["archive"] == scope.ARCHIVE and receipt["npz_crc_checked"] == 80
            and receipt["server_base"] == plan["base"] and plan["seed"] == seed
            and receipt["member_count"] == len(plan["members"]) and receipt["checkpoint_pt_members"] == 41
            and record["status"] == "PASS" and record["files"] == 525 and record["arm"] == "pcss"
            and record["archive_sha256"] == receipt["sha256"] and record["receipt_sha256"] == receipt_sha
            and record["checkpoint_files_extracted"] == 0, "Arm archive or recovery mismatch")
    index = {m["relative"]: m for m in plan["members"]}

    def fetch(name):
        raw = checked(recovered/name, index[name]["sha256"])
        require(len(raw) == index[name]["bytes"], "Recovered TRAIN member length mismatch")
        return raw

    start, done, policy = (json.loads(fetch(n)) for n in ("START.json", "DONE.json", "POLICY.json"))
    bind = start["bindings"]
    require(done["status"] == "TRAIN_COMPLETE" and done["effective_updates"] == 4200
            and done["amp_skips"] == done["TEST"] == 0 and done["val_passes"] == 160
            and done["seed"] == start["seed"] == bind["seed"] == seed and task == policy["task"]
            and done["arm"] == start["arm"] == bind["arm_id"] == "pcss"
            and done["stage"] == start["stage"] == bind["stage"] == "formal"
            and record["done_sha256"] == index["DONE.json"]["sha256"]
            and done["start_sha256"] == index["START.json"]["sha256"]
            and done["steps_sha256"] == index["steps.jsonl"]["sha256"]
            and done["policy_sha256"] == bind["approval_sha256"] == digest(policy)
            and start["config_sha256"] == bind["config_sha256"] == digest(policy["config"])
            and policy["plan_sha"] == info["manifest_sha256"] and policy["manifest"] == info["source_manifest_sha256"]
            and policy["recipe_sha256"] == info["recipe_sha256"] and start["recipe"] == "A0"
            and policy["native_sha256"] == bundle["proof"]["native_batches_and_traces_sha256"],
            "Formal PCSS identity")
    for name in ("adapter.py","bridge.py"):
        require(policy["implementation"]["modules"]["scripts/pcss_phase6b/b04/"+name] == bundle["code"][name],
                "Strict supplier differs from frozen ledger")
    measured = audit_steps(head, start, policy, done, fetch("steps.jsonl"), bundle["refs"])
    return dict(task=task, seed=seed, receipt_sha256=receipt_sha, steps_sha256=done["steps_sha256"],
                done_sha256=record["done_sha256"], policy_sha256=done["policy_sha256"], **measured,
                plan_sha256=info["manifest_sha256"], native_sha256=info["source_manifest_sha256"])


def summarized(b, roster):
    seed, info = b["seed"], b["info"]
    rows, plan, refs = b["batches"], b["selected"], b["refs"]
    prior = [row.original for row in rows]
    capacity = exposures([list(row.cells) for row in rows])
    weights = source_json(ROOT/"results/pcss_v04/class_weights_20261129/weights.json",
                          WEIGHTS, crlf=True)["weights_by_class"]
    old_tables = table(b["private"]/"by_class_scale.csv", info["strata_sha256"])
    old_totals = table(b["private"]/"budgets.csv", info["budgets_sha256"])
    matches = [keys if ref["matching_sha256"] is not None else []
               for keys, ref in zip(plan, refs, strict=True)]
    joint = [keys if all(ref[k] is not None for k in FIELDS) else []
             for keys, ref in zip(plan, refs, strict=True)]
    totals, levels, sets = [], [], {}
    for mode, keys in (("historical", prior), ("strict", plan), ("strict_matching_subset", matches),
                       ("strict_three_digest_subset", joint)):
        total, layers, counts = report(seed, mode, rows, roster, keys, capacity, weights, 9)
        if mode in ("historical", "strict"):
            stringify = lambda x: {k: str(v) for k, v in x.items()}
            require([stringify(v) for v in layers] == [r for r in old_tables if r["schedule"] == mode]
                    and [stringify(total)] == [r for r in old_totals if r["schedule"] == mode],
                    "Pinned class or scale totals differ")
        totals.append(total)
        levels.extend(layers)
        sets[mode] = counts

    def ids(keys):
        return {roster[k]["image_id"] for k in keys}

    def groups(keys):
        return {roster[k]["group"] for k in keys}

    stats = Counter()
    flagged = {k for k, x in roster.items() if x["risk"]}
    risk_images = ids(flagged)
    for baseline, chosen in zip(prior, plan, strict=True):
        a, z = set(baseline), set(chosen)
        require(a & flagged == z & flagged, "Moved flagged ROI")
        before, after = ids(a), ids(z)
        stats.update(edited_steps=int(a != z), new_roi=len(z-a), retired_roi=len(a-z),
                     changed_N_steps=int(before != after), new_N_slots=len(after-before),
                     retired_N_slots=len(before-after), newly_used_groups_by_step=len(groups(z)-groups(a)),
                     retired_groups_by_step=len(groups(a)-groups(z)),
                     added_roi_on_flagged_images=sum(roster[k]["image_id"] in risk_images for k in z-a),
                     new_N_slots_on_flagged_images=len((after-before) & risk_images),
                     retired_N_slots_on_flagged_images=len((before-after) & risk_images))
    require(stats["edited_steps"] == info["changes"]["edited_steps"]
            and stats["new_roi"] == stats["retired_roi"] == info["changes"]["added"]
            and stats["new_N_slots"] == stats["retired_N_slots"], "Source exchange balance")
    return dict(seed=seed, totals=totals, levels=levels, sets=sets, source_changes=dict(stats))


def across(summaries, roster):
    """Counts only. No raw IDs or stable pseudonyms leave the audit."""
    profiles = []
    for mode in summaries[0]["sets"]:
        for label in (*CLASSES, "all"):
            for size in (*SIZES, "all"):
                scope_keys = {k for k, x in roster.items() if label in (x["class_name"],"all")
                              and size in (x["band"],"all")}
                counts = [s["sets"][mode] for s in summaries]
                support = [scope_keys & c.keys() for c in counts]
                group_counts = []
                for c, used in zip(counts, support, strict=True):
                    bins = Counter()
                    for k in used:
                        bins[roster[k]["group"]] += c[k]
                    group_counts.append(bins)
                groups = [set(g) for g in group_counts]
                pooled = sum(group_counts, Counter())
                weights = sorted(pooled.values(), reverse=True)
                n = sum(weights)
                profiles.append(dict(schedule=mode, label=label, size=size, seed_count=len(summaries),
                    common_instances=len(set.intersection(*support)), union_instances=len(set.union(*support)),
                    common_groups=len(set.intersection(*groups)), union_groups=len(set.union(*groups)),
                    pooled_exposures=n, top_group_pct=round(100*weights[0]/n, 4) if n else "",
                    top5_groups_pct=round(100*sum(weights[:5])/n, 4) if n else "",
                    effective_groups=round(n*n/sum(x*x for x in weights), 3) if n else 0,
                    outside_top_group=n-(weights[0] if n else 0)))
    return profiles


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exp18", type=Path, required=True)
    cli.add_argument("--arm", nargs=4, action="append", metavar=("SEED","ARCHIVE","RECOVERED","VERIFIED_SHA256"))
    cli.add_argument("--head", choices=tuple(HEADS), default="native",
                     help="One architecture for every --arm. Dense-only requires explicit selection.")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    root = safe_dir(args.exp18)
    require(args.arm or args.head == "native", "TRAIN metadata self-check has no head or formal journal")
    require(root.name == "exp18" and bool(args.arm) == bool(args.out), "Use no outputs for metadata self-check")
    selected = {int(s):(a,r,p) for s,a,r,p in args.arm or ()}
    require(len(selected) == len(args.arm or ()) and set(selected) <= CHECKS.keys()
            and all(scope.is_sha(v[2]) for v in selected.values()), "One receipt per requested A0 seed")
    if args.out:
        out = args.out.absolute()
        require(not out.exists() and not out.is_symlink() and out.parent == OUTPUT
                and re.fullmatch("a0_formal_[a-z0-9_]+", out.name), "Use a fresh aggregate release directory")
        safe_dir(OUTPUT)
    else:
        print("TRAIN_METADATA_SELF_CHECK_ONLY", flush=True)
    roster, sources, states = cohort(root)
    static, bundles, summaries, evidence = {}, [], [], []
    # Seed42 carries the invariant descriptors required to read compact Seed142 records.
    for seed in CHECKS:
        if seed == 142 and selected and seed not in selected:
            continue
        b = histories(root, seed, roster, sources, states, static)
        selfcheck(b)
        if selected and seed not in selected:
            continue
        summaries.append(summarized(b, roster))
        evidence.append(provenance(b))
        bundles.append(b)
        print("METADATA_ONLY", json.dumps(evidence[-1]), flush=True)
    pooled = across(summaries, roster)
    if len(summaries) == 2:
        all_strict, = [r for r in pooled if r["schedule"] == "strict" and r["label"] == r["size"] == "all"]
        require((all_strict["common_instances"], all_strict["union_instances"], all_strict["common_groups"],
                 all_strict["union_groups"], all_strict["pooled_exposures"]) == (519,520,327,327,45055),
                "Joint A0 cohort changed")
    review_empty(root/ROUND)
    if not selected:
        print("SELF_CHECK_ONLY", "formal_journals=0", "writes=0", flush=True)
        return
    # No log content is available while expected identities or strata are being generated.
    logs = [formal_inputs(b, *selected[b["seed"]], head=args.head) for b in bundles]
    require(len(set(r["task"] for r in logs)) == len(logs)
            and len(set(r["protocol_sha256"] for r in logs)) == 1, "Incompatible formal arms")
    review_empty(root/ROUND)
    out.mkdir()
    tables = {"budgets.csv":[r for s in summaries for r in s["totals"]],
              "class_scale.csv":[r for s in summaries for r in s["levels"]],
              "group_concentration.csv":pooled,
              "source_changes.csv":[dict(seed=s["seed"],**s["source_changes"]) for s in summaries]}
    for name, rows in tables.items():
        output(out/name, rows)
    receipt = dict(status="BUDGET_MATCH_PARTIAL_STATIC_PROVENANCE", scope="A0_FORMAL_PCSS_TRAIN",
                   head=args.head, architecture=HEADS[args.head], rows_keys=list(strict_receipts.KEYS),
                   full_byte_replay_proven=False, group_membership_basis="pinned strict plan",
                   review_sha256=REVIEW, review_status="UNREVIEWED", metadata=evidence, logs=logs,
                   tables={n:sha256(out/n) for n in tables}, script_sha256=sha256(__file__))
    write_json_exclusive(out/"AUDIT.json", receipt)
    print(receipt["status"])


if __name__ == "__main__":
    main()
