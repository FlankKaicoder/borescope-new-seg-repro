"""Explicit Dense-only Phase 6 H200 fairness. Windows, no training, inference, images or PT reads."""
import argparse
from contextlib import contextmanager
from hashlib import sha256 as hasher
import json
import math
from pathlib import Path
import re
from unittest.mock import patch

from scripts.pcss_phase6b.analysis import fairness as native, historical_control as historical
from scripts.pcss_phase6b.analysis.common import ARMS, BASE, digest, outdir, read, require, safe, save_json, sha256
from scripts.pcss_phase6b.p00.archive import exclusion
from .adapter import ARCH, OBJECTIVE, ONE, clock

SHA = native.pilot.is_sha
BASE_TRAIN = native.training
BASE_COLLECT = native.collect
EXTRA = {"j0":0, "j1":4, "pcss":8}
DENSE_FILES = ("dense/adapter.py", "dense/worker.py", "b06/export.py")
SEED_FIELDS = ("seed", "decoder_seed", "recipe", "prefix", "initial_projection_sha256", "initial_decoder_sha256",
               "initial_decoder_p3_sha256", "supcon_weight", "pcss_weight", "proto_fp32", "semantic_precision",
               "post_native_cpu_rng_sha256", "coco_sha256")


def omitted():
    """Segment26 has three scales. cv3 uses two depthwise/pointwise pairs per scale."""
    names = []
    for branch in ONE:
        for level in range(3):
            stem = branch + str(level) + "."
            blocks = ("0.0", "0.1", "1.0", "1.1") if "cv3." in branch else ("0", "1")
            for block in blocks:
                names.extend(stem+block+"."+k for k in ("conv.weight","bn.bias","bn.weight",
                                                        "bn.running_mean","bn.running_var","bn.num_batches_tracked"))
            names.extend((stem+"2.weight", stem+"2.bias"))
    require(len(set(names)) == len(names) == 162, "Unexpected removed topology")
    return sorted(names)


REMOVED = digest(omitted())


def checked_path(path):
    path = Path(path).absolute()
    require(".." not in path.parts and not any(exclusion(p) == "protected" for p in path.parts),
            "Unexpected evidence path")
    return safe(path)


def _code(policy):
    code = policy["implementation"]
    names = native.KEY_CODE + ("engine/worker.py", "engine/prefetch.py")
    if policy["config"]["prefix"]:
        names += ("distill/prefix.py","b05/probe_backbones.py")
    modules = {k:code["modules"]["scripts/pcss_phase6b/"+k] for k in names}
    modules.update(runtime=code["runtime"], evaluation=code["modules"]["scripts/pcss_phase6/evaluation/replay.py"])
    require(all(SHA(h) for h in modules.values()), "Missing common source identity")
    return modules


def _dense_code(policy):
    # Bind the exact implementation used for this audit, ignoring only Windows checkout newline translation.
    modules = policy["implementation"]["modules"]
    pins = {}
    for key in DENSE_FILES:
        relative = "scripts/pcss_phase6b/"+key
        pins[key] = hasher((BASE/relative).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        require(modules[relative] == pins[key], "Dense adapter, worker or view selection changed")
    return pins


def protocol(start, policy, done):
    """Keep the native H200 invariants, but check the actual independent dense policy, E000 and optimizer."""
    b, cfg, arm, seed = start["bindings"], policy["config"], start["arm"], start["seed"]
    require(arm in ARMS and seed in (42,142) and b["objective"] == cfg["objective"] == start["objective"] == OBJECTIVE
            and b["architecture"] == policy["architecture"] == ARCH and start["end2end"] is False
            and b["prediction_view"] == "one_to_many" and policy["schedule"] == "H200" and policy["workers"] == 5
            and policy["task"] == b["execution_id"] and re.fullmatch(r"T0[1-8]", policy["task"])
            and policy["arm"] == arm and b["source_sha256"] == digest(policy["implementation"])
            and b["code_commit"] == policy["code_commit"] == start["code_commit"]
            and b["approval_sha256"] == digest(policy) == done["policy_sha256"]
            and b["config_sha256"] == start["config_sha256"] == digest(cfg)
            and b["replay_summary_sha256"] == policy["manifest"] and b["plan_sha256"] == policy["plan_sha"]
            and (policy["plan"] and SHA(policy["plan_sha"]) if arm == "pcss" else
                 policy["plan"] is None and policy["plan_sha"] is None)
            and all(SHA(policy[k]) for k in ("manifest","native_sha256","recipe_sha256","environment","decision_sha256")),
            "Not an independent Dense-only task, implementation or policy")
    require(seed == cfg["seed"] == cfg["decoder_seed"] == start["decoder_seed"]
            and cfg["recipe"] == start["recipe"] in ("A0","S") and cfg["test_authorized"] is False
            and cfg["formal_h200_authorized"] is True and tuple(cfg["arms_serial"]) == ARMS
            and cfg["schedule_epochs"] == cfg["epochs_per_arm"] == 200 and cfg["effective_updates_per_arm"] == 4200
            and (cfg["batch_size"],cfg["last_batch_size"],cfg["batches_per_epoch"],cfg["native_images_per_epoch"],
                 cfg["imgsz"]) == (32,28,21,668,640) and cfg["val_epochs"] == list(range(5,201,5))
            and tuple(cfg["val_jobs"]) == native.pilot.JOBS and cfg["primary_view"] == "one_to_many"
            and (cfg["optimizer"],cfg["clip_global_norm"],cfg["amp_dtype"],cfg["amp_initial_scale"]) ==
                ("AdamW",10,"float16",1) and start["proto_fp32"] is cfg["proto_fp32"] is True
            and start["semantic_precision"] == cfg["semantic_precision"] == native.p5.SEMANTIC_FP32_POLICY
            and start["coco_sha256"] == cfg["coco_sha256"] == native.p5.COCO_SHA256
            and cfg["class_weights_sha256"] == native.p5.CLASS_WEIGHTS_SHA256, "H200 protocol mismatch")
    e0 = start["e0_checkpoint"]
    native.pilot.validate_checkpoint(e0, None, epoch=0, verify_binary=False)
    expected = dict(arm=arm, supcon=8, pcss=start["pcss_weight"], proto_fp32=True,
                    semantic_precision=start["semantic_precision"], objective=OBJECTIVE, end2end=False)
    require(e0["policy_sha256"] == digest(expected) and e0["criterion_state_sha256"] == digest(clock(0)),
            "Dense E000 loss, head or policy")
    prefix = start["prefix"]
    require((prefix is None) == (cfg["prefix"] is None) == start["from_fresh_coco"]
            and (prefix is None or (prefix["retained_other_tensors"] is True and prefix["transferred_keys"] > 0
                 and prefix["transfer_sha256"] == cfg["prefix"]["sha256"] and all(SHA(prefix[k]) for k in
                 ("prefix_sha256","source_prefix_sha256","transfer_sha256")))), "Inconsistent prefix")
    opt = start["native_adamw_signature_sha256"]
    groups = start["adamw_group_parameter_tensors"]
    require(e0["role_state_sha256"]["MASTER"] == e0["role_state_sha256"]["EMA"] ==
            start["shared_sha256"] == start["initial_model_state_sha256"] != start["reference_e0_sha256"]
            and start["removed_keys_sha256"] == REMOVED and start["removed_tensors"] == 162
            and start["reference_projection_sha256"] == start["initial_projection_sha256"]
            and start["post_seed_rng_sha256"] == start["post_native_cpu_rng_sha256"]
            and SHA(opt) and opt != native.ADAMW_NATIVE and all(SHA(start[k]) for k in ("reference_e0_sha256",
                "initial_native_state_sha256","initial_native_sha256","post_native_cpu_rng_sha256","adamw_signature_sha256"))
            and set(groups) == {"weight","bn","bias"} and all(type(n) is int and n > 0 for n in groups.values())
            and sum(groups.values()) == 352 + EXTRA[arm]
            and (arm != "j0" or (start["initial_native_state_sha256"] == start["shared_sha256"]
                 and start["adamw_signature_sha256"] == opt)), "Shared E000, omitted head or Dense AdamW")
    require((SHA(start["initial_projection_sha256"]) if arm != "j0" else start["initial_projection_sha256"] is None)
            and (SHA(start["initial_decoder_sha256"]) if arm == "pcss" else start["initial_decoder_sha256"] is None)
            and start["initial_decoder_p3_sha256"] is None
            and start["auxiliary_state_tensors"] == dict(projection=0 if arm == "j0" else 4, decoder=4 if arm == "pcss" else 0)
            and start["supcon_weight"] == (0 if arm == "j0" else 8) and cfg["supcon"] == 8
            and start["pcss_weight"] == cfg["arms"][arm]["proto_weight"] == (24 if arm == "pcss" else 0)
            and [cfg[k] for k in native.BUDGET] == [done["actual_class_exposures"], done["normal_slots"], done["active"]]
            and (0 < done["active"] <= 4200 if arm == "pcss" else not done["active"]), "Auxiliary policy or exposure")
    if seed == 42:
        require((prefix or arm != "j0" or start["reference_e0_sha256"] == native.NATIVE_42)
                and start["post_seed_rng_sha256"] == native.POST_NATIVE_42
                and start["initial_projection_sha256"] == (None if arm == "j0" else native.PROJECTION_42)
                and start["initial_decoder_sha256"] == (native.DECODER_42 if arm == "pcss" else None),
                "Seed42 initialization drift")
    common = {k:v for k,v in cfg.items() if k not in (*native.BUDGET, "seed","decoder_seed","prefix",
              "historical_exp18_checkout","environment","coco_path","class_weights_path")}
    # Each added two-layer projection or decoder contributes two weights, two biases and no BN.
    baseline = {k:n-(0 if k=="bn" else EXTRA[arm]//2) for k,n in groups.items()}
    require(min(baseline.values()) > 0, "Impossible auxiliary AdamW groups")
    return digest(dict(configuration=common, prefix=prefix, environment=policy["environment"], workers=policy["workers"],
                       code=_code(policy), dense_code=_dense_code(policy), optimizer=opt, base_groups=baseline,
                       architecture=ARCH))


def training(row, i, start):
    require(digest(row["criterion"]) == digest(clock((i-1)//21))
            and set(row["native_loss_parts"]) == set(native.p5.NATIVE_LOSS_NAMES)
            and all(math.isfinite(v) for v in row["native_loss_parts"].values()),
            f"Dense gain, TAL, clock or native loss keys at U{i}")
    return BASE_TRAIN(row, i, start)


def dual_parts(row, i):
    parts = row["native_loss_parts"]
    branches = ("o2m", "o2o")
    names = native.p5.NATIVE_LOSS_NAMES
    expected = set(names) | {f"{b}_{k}" for b in branches for k in (*names,"weight","loss")}
    gains = native.gains((i-1)//21)
    require(set(parts) == expected and all(math.isfinite(x) for x in parts.values())
            and all(math.isclose(parts[f"{b}_weight"], gains[b], rel_tol=1e-6) for b in branches)
            and all(parts[k] == parts[f"o2o_{k}"] for k in names), f"Native dual loss records at U{i}")


def check_l1(doc, record, first):
    s, p = record["start"], record["policy"]
    arm = s["arm"]
    required = {*SEED_FIELDS, "initial_native_state_sha256", "initial_native_sha256", "initial_model_state_sha256",
                "native_adamw_signature_sha256", "adamw_signature_sha256", "adamw_group_parameter_tensors",
                "auxiliary_state_tensors", "objective", "end2end", "reference_e0_sha256", "reference_projection_sha256",
                "shared_sha256", "removed_keys_sha256", "removed_tensors", "post_seed_rng_sha256"}
    init = doc["initial"]
    require(doc["status"] == "PASS_L1_ZERO_UPDATE" and doc["objective"] == OBJECTIVE and doc["restored"] is True
            and doc["formal_training_approved"] is False and doc["optimizer_steps"] == doc["VAL"] == doc["TEST"] == 0
            and doc["seed"] == s["seed"] and doc["recipe"] == s["recipe"] and doc["arm"] == arm and SHA(doc["E000"])
            and required <= init.keys() and all(s[k] == v for k,v in init.items()), "Unmatched Dense L1 proof")
    expected = dict(shared=682+EXTRA[arm], removed=162, output_equal=True)
    require(doc["dense_parity"] == dict(MASTER=expected, EMA=expected), "Unexpected E000 dense parity")
    probes = doc["train_probes"]
    steps = {1,13,21}
    if arm == "pcss":
        active = [r["step"] for r in first if r["active_rois"]]
        require(active, "No active PCSS input in first epoch")
        steps.add(active[0])
    require([r["source_step"] for r in probes] == sorted(steps)
            and doc["actual_TAL_anchors"] == [8400]*len(steps), "L1 sample or TAL evidence")
    for probe in probes:
        row = first[probe["source_step"]-1]
        diagnostic = probe["gradient_diagnostic"]
        require(probe["arm"] == arm and probe["optimizer_updates"] == probe["ema_updates"] == 0
                and digest(probe["criterion"]) == digest(clock(0))
                and probe["master_before_and_after_sha256"] == s["shared_sha256"]
                and probe["active_rois"] == row["active_rois"]
                and probe["train_identity"] == {k:row[k] for k in ("native_batch_sha256","trace_sha256",*native.PAIRS)}
                and diagnostic["amp_scale"] == 1 and diagnostic["loss_weights"] == row["loss_weights"]
                and set(diagnostic["domains"]) == {"p3","proto_cv2"}, "L1 probe mismatch")
    if "native_manifest" in doc:
        mapping=doc["optimizer_mapping"]
        require(doc["native_manifest"]==p["manifest"] and doc["plan_sha"]==p["plan_sha"]
                and doc["source_bundle"]==p["implementation"]["bundle"]
                and doc["dense_adamw"]==s["native_adamw_signature_sha256"]
                and doc["native_adamw"]==native.ADAMW_NATIVE
                and mapping["removed_parameters"]==90 and mapping["removed_keys"]==omitted()
                and SHA(mapping["reference_order"]) and SHA(mapping["retained_order"]), "Unbound Dense L1")
    if "manifest" in doc:
        require(doc["manifest"] == p["manifest"] and doc.get("plan_sha") == p["plan_sha"], "L1 replay mismatch")
    if "removed_keys" in doc:
        require(doc["removed_keys"] == omitted(), "Unexpected L1 omitted tensors")


@contextmanager
def dense_context(l1, collected):
    """Single-process audit only. Preserve the native module unchanged on exit, including exceptions."""
    require(native.collect is BASE_COLLECT and native.training is BASE_TRAIN, "Conflicting fairness context")
    def collect(root, arm, pin):
        require(SHA(pin) and arm not in collected, "Exactly one verified archive per arm")
        record = BASE_COLLECT(root, arm, pin)
        s = record["start"]
        evidence = l1.get((s["seed"],arm))
        if evidence:
            path, h = evidence
            require(sha256(path) == h, "Independent L1 digest mismatch")
            with safe(root/"steps.jsonl").open("rb") as stream:
                first = [json.loads(next(stream)) for _ in range(21)]
            check_l1(read(path), record, first)
        record["report"].update(l1_sha256=evidence[1] if evidence else None, removed_keys_sha256=REMOVED,
                                reference_e0_sha256=s["reference_e0_sha256"], removed_state_tensors=162,
                                native_adamw_sha256=s["native_adamw_signature_sha256"])
        collected[arm] = record
        return record
    with patch.multiple(native, protocol=protocol, training=training, gains=clock, collect=collect):
        yield


def _contrast(candidate, anchor):
    s, p = candidate["start"], candidate["policy"]
    require(s["seed"] == 42 and s["arm"] == "j0" and s["reference_e0_sha256"] == anchor["native_e0"]
            and s["initial_native_state_sha256"] != anchor["native_e0"]
            and s["native_adamw_signature_sha256"] != anchor["adamw"] == native.ADAMW_NATIVE
            and candidate["evaluation"] == anchor["evaluation"] and p["native_sha256"] == anchor["input"]
            and p["environment"] == anchor["environment"] and p["implementation"]["runtime"] == anchor["runtime"]
            and candidate["report"]["done_sha256"] != anchor["done"], "Changed baseline, input, view or head")
    return dict(control=anchor["kind"], control_done_sha256=anchor["done"], control_e0_sha256=anchor["native_e0"],
                dense=candidate["report"], recipe=s["recipe"], seed=42, prefix=s["prefix"]["transfer_sha256"]
                if s["prefix"] else None, native_inputs=p["native_sha256"], evaluation=candidate["evaluation"],
                native_trainable_tensors=442, dense_trainable_tensors=352, shared_state_tensors=682,
                removed_state_tensors=162, native_clock=[native.gains(i) for i in (0,199,200)],
                dense_clock=[clock(i) for i in (0,199,200)], view="one_to_many")


def phase6(candidate, control):
    s, p = candidate["start"], candidate["policy"]
    ref, rule = control["start"], control["policy"]
    config = {k:v for k,v in p["config"].items() if k != "objective"}
    require(ref["arm"] == "j0" and rule["task"] != p["task"] and all(ref[k] == s[k] for k in SEED_FIELDS)
            and all(candidate["report"][k] != control["report"][k] for k in ("receipt_sha256","archive_sha256"))
            and rule["config"] == config and _code(rule) == _code(p)
            and all(rule[k] == p[k] for k in ("recipe_sha256","manifest","workers"))
            and control["clock"] == candidate["clock"] and sum(ref["adamw_group_parameter_tensors"].values()) == 442
            and all(ref["adamw_group_parameter_tensors"][k]-s["adamw_group_parameter_tensors"][k] == n
                    for k,n in (("weight",33),("bn",24),("bias",33))), "Native/Dense J0 mismatch")
    result = _contrast(candidate, dict(kind="PHASE6_NATIVE", native_e0=ref["initial_model_state_sha256"],
                    adamw=ref["native_adamw_signature_sha256"], environment=rule["environment"],
                    evaluation=control["evaluation"], runtime=rule["implementation"]["runtime"],
                    input=rule["native_sha256"], done=control["report"]["done_sha256"]))
    return dict(result, native=control["report"])


def historical_j0(candidate, exp18):
    s, p = candidate["start"], candidate["policy"]
    require(s["recipe"] == "A0" and s["seed"] == 42 and s["prefix"] is None
            and p["manifest"] == historical.r3.PINS_A0[42], "R3 applies only to native A0 COCO Seed42")
    pairs = [v[:2] for v in candidate["clock"]]
    old = historical.history(exp18, pairs)
    profile = {k:v for k,v in p["config"].items() if k != "objective"}
    require(digest(historical.r3.base_protocol(profile)) == old["profile_sha256"]
            and historical.r3.critical_modules(p) == old["phase6_control_modules_sha256"]
            and s["post_native_cpu_rng_sha256"] == native.POST_NATIVE_42, "A0 native implementation or RNG changed")
    return _contrast(candidate, dict(kind="R3_A0_ORIGINAL", native_e0=old["initial_native_sha256"],
                    adamw=old["adamw_sha256"], environment=old["environment_sha256"],
                    evaluation=old["evaluation"], runtime=old["runtime_sha256"],
                    input=old["native_and_trace_sha256"], done=old["done_sha256"]))


def pair_ledger(candidate, ledger):
    s, p = candidate["start"], candidate["policy"]
    h = native.read_manifest(ledger,p["manifest"])
    cfg = h["configuration"]
    require(h["seed"] == s["seed"] == cfg["matching"]["seed"] == 42 and h["recipe"] == s["recipe"]
            and h["recipe_sha256"] == p["recipe_sha256"] and cfg["runtime_config_sha256"] == native.data.RUNTIME_CONFIG_SHA256
            and (cfg["batch"],cfg["workers"],cfg["imgsz"],cfg["horizon"],cfg["mask_ratio"],cfg["overlap_mask"],
                 cfg["nbs"]) == (32,2,640,200,4,True,32) and cfg["native_sha256"] == native.data.NATIVE_IDENTITY_SHA256
            and cfg["catalogue_sha256"] == native.data.MANIFEST_SHA256 and cfg["train_list_sha256"] == native.data.TRAIN_LIST_SHA256
            and cfg["augmentation"] == {**native.data.AUGMENTATION, "scale":.2 if h["recipe"] == "S" else .5},
            "Changed underlying TRAIN data or recipe")
    rows = ([r["native"]["augmented_tensors_sha256"], r["trace_sha256"]]
            for entry in h["epochs"] for r in native.read_member(ledger,h,entry))
    require(list(rows) == [v[:2] for v in candidate["clock"]], "J0 differs from frozen TRAIN replay")


def combined(groups, used):
    report = native.combined(groups)
    require({g["seed"] for g in groups} == ({42} if len(groups) == 1 else {42,142}), "Expected Seed42 first")
    arms = [a for g in groups for a in g["arms"]]
    require(all(len({a[k] for a in arms}) == len(arms) for k in ("receipt_sha256","done_sha256","archive_sha256"))
            and all(a["native_adamw_sha256"] == arms[0]["native_adamw_sha256"] for a in arms)
            and all(a["removed_keys_sha256"] == REMOVED for a in arms), "Reused archive or head mismatch")
    report.update(status="PASS_DENSE_H200_FAIRNESS", objective=OBJECTIVE, architecture=ARCH,
                  l1_checked_arms=len(used), formal_arms=len(arms), val_deep_reduction_included=False)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pair", nargs=2, type=Path, metavar=("DENSE_J0","TRAIN_LEDGER"))
    mode.add_argument("--trio", nargs=5, action="append", type=Path, metavar=("J0","J1","PCSS","TRAIN_LEDGER","PLAN"))
    cli.add_argument("--receipt-sha", nargs="+", action="append", required=True)
    ctrl = cli.add_mutually_exclusive_group(required=True)
    ctrl.add_argument("--native-j0", type=Path)
    ctrl.add_argument("--r3-exp18", type=Path)
    cli.add_argument("--native-sha")
    cli.add_argument("--l1", action="append", nargs=2, required=True, metavar=("L1_JSON","SHA256"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    sets = [args.pair] if args.pair else args.trio
    require(1 <= len(sets) == len(args.receipt_sha) <= 2 and all(len(p) == (1 if args.pair else 3)
            and all(SHA(k) for k in p) for p in args.receipt_sha), "Each Dense arm needs its VERIFIED.json SHA")
    require((args.r3_exp18 and not args.native_sha) or (args.native_j0 and SHA(args.native_sha)), "Native receipt SHA")
    dirs = [[checked_path(p) for p in group] for group in sets]
    control = checked_path(args.native_j0 or args.r3_exp18)
    dest = args.out.absolute()
    checked = {}
    for name, pin in args.l1:
        path = checked_path(name)
        require(path.name == "L1.json" and SHA(pin) and sha256(path) == pin, "Independent L1 pin required")
        doc = read(path)
        key = (doc["seed"],doc["arm"])
        require(key not in checked, "Duplicate L1")
        checked[key] = (path,pin)
    require((42,"j0") in checked and not dest.exists() and not any(exclusion(p) == "protected" for p in dest.parts)
            and not any(dest.is_relative_to(root) for root in [control, *[p for g in dirs for p in g],
                    *[p.parent for p,_ in checked.values()]]), "Need Seed42 J0 L1 and separate new output")
    groups, seen, candidates = [], set(), {}
    for roots, pins in zip(dirs,args.receipt_sha,strict=True):
        records = {}
        with dense_context(checked, records):
            if args.pair:
                candidate = native.collect(roots[0],"j0",pins[0])
                pair_ledger(candidate,roots[1])
            else:
                groups.append(native.trio(roots,pins))
        seed = records["j0"]["start"]["seed"]
        require(seed not in candidates, "Duplicate seed")
        candidates[seed] = records["j0"]
        seen.update((seed,arm) for arm in records)
    require(42 in candidates and checked.keys() <= seen, "Unmatched L1 or missing Seed42 Dense J0")
    candidate = candidates[42]
    if args.native_j0:
        original = native.collect(control,"j0",args.native_sha)
        i = 0
        with safe(control/"steps.jsonl").open("rb") as stream:
            for i,line in enumerate(stream,1):
                dual_parts(json.loads(line),i)
        require(i == 4200, "Incomplete dual loss clock")
        require(all(a[k] != original["report"][k] for g in groups for a in g["arms"]
                    for k in ("task","receipt_sha256","archive_sha256","done_sha256")), "Control evidence reused")
        contrast = phase6(candidate, original)
    else:
        contrast = historical_j0(candidate, control)
    report = combined(groups,checked) if groups else dict(status="PASS_DENSE_J0_CONTRAST_ONLY",
                    objective=OBJECTIVE, architecture=ARCH, val_deep_reduction_included=False)
    report["seed42_j0_contrast"] = contrast
    report["receipt_hashes_resupplied"] = True
    save_json(outdir(dest)/"FAIRNESS.json",report)
    print(report["status"])


if __name__ == "__main__":
    main()
