"""B02 optimizer sensitivity and B04 SupCon L1 probes. Does not produce a trainable checkpoint."""
import argparse
import copy
import json
import os
from pathlib import Path
from unittest.mock import patch

from tools.exp18.common import require, sha256
from .extra import PINS
from .history import json_out, roster, table

ROOT = Path("/root/p5h200_y26_seed42_20261210_r3")
FIXTURES = "c43a9201fdd34b08b3d5c61fc808ca31cdb41eccb30c8c5ef4d4fb160ed8fe0e"
WEIGHTS = {
    "j0": (200, "c5ca6d581bfdc42136dba78fb3f0b49391e7bd03d5b837e94271c987dd6bdac0",
           "6e70a43948c151c79d0310396dda0950d6a6ab9d5ebb2decf535ad9829617f6f"),
    "j1": (195, "215189574c7aae72db01e4bc4601d93e4aa5b9854e1d0b767ffe53bd3ea6f684",
           "57f36277f5b813fd7df0c4780f426a4f7db8a8b8023c3dac838a1bd839759333"),
}
PRIMARY = (13, 21, 355, 2060)
PROBES = (*PRIMARY, 2129)
FEATURES = (*PROBES, 106, 9, 15)


def train_io(out):
    from tools.exp18.guards import TrainOnlyGuard
    from tools.pcss_v04.pilot_run import PilotIO

    class Restricted(PilotIO):
        def __init__(self):
            self.root = out
            self.train = self.cpu = TrainOnlyGuard((out,), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
            self.active = False

        def _read(self, value):
            self.train.check_read(value)

    return Restricted()


def load(step, extra, manifest, index, arm):
    import torch
    from tools.pcss_phase5.packets import load_fixture, prepared_packet
    if step in PINS:
        row = manifest["files"][str(step)]
        src = extra / f"U{step:04d}.packet"
        require(src.resolve(strict=True) == src and sha256(src) == row["sha256"] and src.stat().st_size == row["bytes"],
                "Additional packet digest")
        raw = torch.load(src, map_location="cpu", weights_only=False)
        pin = PINS[step][0]
        require(raw["matching_sha256"] == PINS[step][1], "Additional matching pin")
    else:
        require(step in FEATURES and sha256(ROOT / "FIXTURES.json") == FIXTURES, "Phase5 fixtures")
        raw = load_fixture(ROOT, step)
        pin = json.loads((ROOT / "FIXTURES.json").read_bytes())["steps"][str(step)]["native_batch_sha256"]
    packet, _ = prepared_packet(raw, arm, index)
    require(packet["evidence"]["native_batch_sha256"] == pin and packet["source_step"] == step, "TRAIN identity")
    return packet


def master(adapter, arm):
    import torch
    from tools.exp18.checkpoint import optimizer_names, state_hash
    from tools.pcss_phase5 import runtime
    epoch, file_pin, state_pin = WEIGHTS[arm]
    path = ROOT / f"formal/{arm}/checkpoints/E{epoch:03d}.pt"
    require(path.resolve(strict=True) == path and sha256(path) == file_pin, "MASTER bytes")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved["schema"] == runtime.SCHEMA and saved["policy"] == runtime._policy(adapter.model)
            and (saved["epoch"], saved["step"]) == (epoch, epoch * 21)
            and state_hash(saved["state"]) == saved["role_state_sha256"]["MASTER"] == state_pin
            and saved["optimizer_names"] == optimizer_names(adapter.model, adapter.optimizer),
            "MASTER or optimizer identity")
    adapter.model.load_state_dict(saved["state"], strict=True)
    for name, value in saved["criterion"].items():
        setattr(adapter.model.criterion, name, value)
    runtime.criterion_state(adapter.model, epoch)
    return saved["optimizer"]


def sensitivity(adapter, moments, step, source, pre, post):
    """An identical clipped gradient is applied once to each new independent set of leaf parameters."""
    import torch
    from tools.pcss_phase5.runtime import DOMAINS
    from tools.exp18.schedule import point

    src = adapter.optimizer.param_groups
    named = dict(adapter.model.named_parameters())
    require([g["param_group"] for g in src] == ["weight", "bn", "bias"] and
            all(p.grad is not None and torch.isfinite(p.grad).all() for p in named.values()), "Gradient coverage")
    trials = [("adamw", .01, False), ("adamw", .0015, False), ("sgd", .01, False)]
    if moments is not None:
        trials.extend(("adamw", rate, True) for rate in (.01, .0015, point(4200)["lr"][0]))
    keys = {id(v): k for k, v in named.items()}
    output = []
    for method, lr, carry in trials:
        cloned = {name: torch.nn.Parameter(p.detach().clone()) for name, p in named.items()}
        groups = [{"params": [cloned[keys[id(v)]] for v in g["params"]],
                   "weight_decay": g["weight_decay"]} for g in src]
        if method == "adamw":
            opt = torch.optim.AdamW(groups, lr=lr, betas=(.937, .999), eps=1e-8)
        else:
            opt = torch.optim.SGD(groups, lr=lr, momentum=.937, nesterov=True)
        if carry:
            opt.load_state_dict(copy.deepcopy(moments))
            require(len(opt.state) == len(named) and all(int(v["step"]) == 4200 for v in opt.state.values()),
                    "Expected completed 4,200-step AdamW moments")
            for group in opt.param_groups:
                group["lr"] = lr
        for name, value in cloned.items():
            value.grad = named[name].grad.detach().clone()
        require(all(g["lr"] == lr for g in opt.param_groups) and
                [g["weight_decay"] for g in opt.param_groups] == [.0005, 0., 0.], "Probe hyperparameters")
        opt.step()
        require(all(torch.isfinite(p).all() for p in cloned.values()), "Non-finite parameter update")
        for domain in ("joint", "backbone", "p3", "proto_cv2", "native_semseg"):
            members = [k for k in named if domain == "joint" or k.startswith(DOMAINS[domain])]
            p = torch.cat([named[k].detach().flatten() for k in members])
            g = torch.cat([named[k].grad.detach().flatten() for k in members])
            delta = torch.cat([cloned[k].detach().flatten() for k in members]) - p
            magnitude, baseline = float(delta.double().norm()), float(p.double().norm())
            cosine = torch.nn.functional.cosine_similarity(-g.double(), delta.double(), dim=0)
            output.append(dict(source=source, step=step, optimizer=method, rate=lr,
                             moment_steps=4200 if carry else 0, domain=domain, preclip=pre[domain], postclip=post[domain],
                             parameter_l2=baseline, delta_l2=magnitude, relative=magnitude / baseline,
                             max_delta=float(delta.abs().max()), cosine_to_descent=float(cosine)))
        del opt, groups, cloned
    return output


def probe(adapter, config, packet, moments, step, source):
    import torch
    from tools.exp18.checkpoint import state_hash, _tree, _rng_for_safe_pickle, _restore_rng
    from tools.pcss_phase5 import runtime
    model = adapter.model
    arm = model._phase5_arm
    base = state_hash(_tree(model.state_dict(), native=True))
    criterion = runtime.criterion_state(model, model.criterion.updates)
    snapshot = [(b, b.detach().clone()) for b in model.buffers()]
    rng = _rng_for_safe_pickle(native=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    batch, regions, aux, identity, classes, active, _ = runtime._batch(
        torch, packet, arm, [0]*6, packet["replay_evidence"]["native"]["images"])
    require(not active and not adapter.optimizer.state, "Probe inherited active route or optimizer")
    with adapter.precision as precision, runtime._autograd_context(True), torch.enable_grad():
        precision.begin_step(step)
        result, branch, total, weights = runtime._forward(torch, adapter, batch, regions, aux, arm, config, False, classes)
        precision.forward_receipt(expect_normal=False)
        vjps = runtime._component_vjps(torch, adapter, result, branch, weights, 1.,
                                      names=["backbone", "p3", "proto_cv2", "native_semseg"])
        # Unit scaling matches the Phase5 initial AMP scale. No scaler, EMA or scheduler clock advances.
        total.backward()
        precision.backward_receipt(scale=1.)
        pre = runtime._training_norms(torch, model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        post = runtime._training_norms(torch, model)
    evidence = dict(step=step, source=source, native=identity["native_batch_sha256"], loss=float(total.detach()),
                    amp_scale=1., criterion=criterion, gradients=vjps, precision=precision.evidence,
                    preclip=pre, postclip=post, peak_allocated=torch.cuda.max_memory_allocated(),
                    supcon=float(result["supcon"].detach()), state_before=base)
    del result, branch, total, batch
    changes = sensitivity(adapter, moments, step, source, pre, post) if arm == "j0" else []
    adapter.optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        for b, saved in snapshot:
            b.copy_(saved)
    _restore_rng(rng)
    require(state_hash(_tree(model.state_dict(), native=True)) == base and not adapter.optimizer.state
            and all(p.grad is None for p in model.parameters()) and adapter.ema.updates == 0
            and criterion == runtime.criterion_state(model, criterion["updates"]), "L1 probe changed MASTER")
    return changes, evidence


def features(adapter, packet, index, lookup, step):
    """Compare frozen descriptors from the same P3 by changing only the spatial weights."""
    import numpy as np
    import cv2
    import torch
    import torch.nn.functional as F
    from tools.exp15.regions import pair_masks, project_regions, supervised_contrast
    from tools.pcss_v04.train_packets import _full_polygons
    from .continuous import weigh

    batch, regions = packet["native_batch"], packet["regions"]
    model = adapter.model.eval()
    masks = batch["masks"].cuda()
    feature = []
    with torch.inference_mode():
        hook = model.model[16].register_forward_hook(lambda _, _in, x: feature.append(x.detach().float()))
        try:
            model(batch["img"].cuda().float().div_(255.))
        finally:
            hook.remove()
        current, = feature
        require(tuple(current.shape) == (len(masks), 64, 80, 80), "P3")
        expected = project_regions(current, masks, regions, model.region_projection)
        positive, negative, active = regions.pairs()
        values, weights, alternative = [], [], []
        for slot, trace in enumerate(batch["j2_replay"]):
            sid = index.source_for_image(trace.im_file)
            polygons = _full_polygons(trace, index.train[sid], (640, 640))
            overlaps = np.zeros((640, 640), np.uint16)
            raster = {}
            for target in trace.native_target_rows:
                pid = target["polygon_id"]
                raster[pid] = cv2.fillPoly(np.zeros_like(overlaps, dtype=np.uint8),
                    [polygons[pid].astype(np.int32)], 1)
                overlaps += raster[pid]
            for j, target in enumerate(trace.native_target_rows):
                idx = len(values)
                pid = target["polygon_id"]
                label, band = lookup[pid]
                require(int(regions.slots[idx]) == slot and int(regions.ordinals[idx]) == j, "P3 row order")
                later = [polygons[row["polygon_id"]] for row in trace.native_target_rows[j+1:]]
                p, q, info = weigh(trace.native_masks[0] == j + 1, polygons[pid], later)
                _, _, separate = weigh(trace.native_masks[0] == j + 1, polygons[pid])
                info["area_independent"] = separate["area_cont"]
                info["tv_independent"] = separate["tv"]
                require(info["area_cont"] <= info["area_independent"] + 1e-5, "Exclusive area exceeds full Polygon")
                require(int(regions.cells[idx]) == info["cells"], "P3 cell disagreement")
                weights.append(p.ravel())
                alternative.append(q.ravel())
                width, height = np.ptp(polygons[pid], axis=0)
                ratio = float(max(width, height) / max(min(width, height), 1e-9))
                values.append(dict(step=step, slot=slot, polygon=pid, label=label, band=band,
                       aspect=ratio, overlap=int(np.any((overlaps > 1) & (raster[pid] > 0))), **info,
                       active=0, active_cont=0, positives=0, negatives=0, positives_cont=0, negatives_cont=0,
                       feature_cos=None, embedding_cos=None, positive_delta=None, negative_delta=None))
        keep = regions.cells > 0
        keep_c = np.array([x["cells_cont"] > 0 for x in values])
        pos, neg, act = pair_masks(regions.classes[keep_c], regions.groups[keep_c])
        for idx, k in enumerate(np.flatnonzero(keep_c)):
            values[k].update(active_cont=int(act[idx]), positives_cont=int(pos[idx].sum()), negatives_cont=int(neg[idx].sum()))
        sl = torch.as_tensor(regions.slots[keep], device="cuda")
        spatial = current.flatten(2).transpose(1, 2)[sl]
        before, after = [torch.bmm(torch.as_tensor(np.asarray(ws)[keep], device="cuda", dtype=torch.float32)[:, None],
                                   spatial).squeeze(1) for ws in (weights, alternative)]
        normal = [F.normalize(model.region_projection(x), dim=1) for x in (before, after)]
        max_delta = float((expected-normal[0]).abs().max())
        require(torch.allclose(normal[0], expected, atol=1.e-5, rtol=1.e-5), "Native project_regions replication")
        both = keep_c[keep]
        cos = F.cosine_similarity(before, after).cpu().numpy()
        projected = F.cosine_similarity(*normal).cpu().numpy()
        difference = ((normal[1] @ normal[1].T) - (normal[0] @ normal[0].T)).cpu().numpy()
        for i, k in enumerate(np.flatnonzero(keep)):
            row = values[k]
            row.update(active=int(active[i]), positives=int(positive[i].sum()), negatives=int(negative[i].sum()))
            if both[i]:
                row.update(feature_cos=float(cos[i]), embedding_cos=float(projected[i]))
                for eligible, col in ((positive[i] & both, "positive_delta"), (negative[i] & both, "negative_delta")):
                    if eligible.any():
                        row[col] = float(difference[i, eligible].mean())
        losses = [float(supervised_contrast(x, regions.classes, regions)) for x in normal] if both.all() else []
        return values, dict(step=step, equal_rows=bool(np.array_equal(keep, keep_c)), native_count=int(keep.sum()),
                            cont_count=int(keep_c.sum()), max_native_embedding_difference=max_delta,
                            same_rows_losses=losses)


def main():
    from tools.pcss_v04.pilot_run import set_scratch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extra", required=True, type=Path)
    parser.add_argument("--extra-sha", required=True)
    parser.add_argument("--part", choices=("all", "j0", "j1"), default="all")
    args = parser.parse_args()
    out, extra = args.out.resolve(), args.extra.resolve(strict=True)
    require(out.parent == extra.parent == Path("/root/p6final_20261214")
            and out.name.startswith("b02_") and extra.name.startswith("b02_extra")
            and os.environ.get("PYTHONHASHSEED") == "42" and os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
            "Unexpected diagnostic environment")
    out.mkdir(exist_ok=False)
    os.chdir(set_scratch(out) / "tmp")
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    guard = train_io(out)
    with guard.scope():
        import torch
        from ultralytics.utils.tal import TaskAlignedAssigner
        from tools.exp18.checkpoint import state_hash, _tree
        from tools.exp18.data import load_runtime_config, release_cpu_memory
        from tools.pcss_v04.train_packets import _train_index
        from tools.pcss_phase5.model import initialize
        from tools.pcss_phase5.run import profile

        require(sha256(extra / "EXTRA.json") == args.extra_sha, "Unverified extra manifest")
        manifest = json.loads((extra / "EXTRA.json").read_bytes())
        require(manifest["split"] == "train" and not any(manifest["scope"].values()), "Unverified CPU scope")
        config = profile()
        index = _train_index()
        labels = Path(load_runtime_config()["release"]).resolve(strict=True) / "dataset/labels/base"
        lookup = {p: (c, b) for rows in roster(index.train.values(), labels).values() for p, c, b in rows}
        original = TaskAlignedAssigner._forward

        def cuda_only(self, scores, *a, **kw):
            require(scores.is_cuda, "TAL CPU fallback")
            return original(self, scores, *a, **kw)

        files = {}
        sources = {"j0": ("coco", "j0"), "j1": ("j1",)}
        with patch.object(TaskAlignedAssigner, "_forward", cuda_only):
            for arm in sources:
                if args.part not in ("all", arm):
                    continue
                changes, observations, values, checks = [], [], [], []
                for source in sources[arm]:
                    adapter, identity = initialize(arm, config)
                    moments = master(adapter, arm) if source != "coco" else None
                    steps = FEATURES if arm == "j1" else PROBES
                    for step in steps:
                        packet = load(step, extra, manifest, index, arm)
                        if arm == "j1":
                            rows, evidence = features(adapter, packet, index, lookup, step)
                            values.extend(rows)
                            checks.append(evidence)
                        if step in PROBES:
                            trials, stats = probe(adapter, config, packet, moments, step, source)
                            observations.append(stats)
                            changes.extend(trials)
                        del packet
                        release_cpu_memory()
                        print(source, step, "verified", flush=True)
                    pin = WEIGHTS[arm][2] if source != "coco" else identity["initial_model_state_sha256"]
                    require(state_hash(_tree(adapter.model.state_dict(), native=True)) == pin, "MASTER changed")
                    del moments, adapter
                    release_cpu_memory()
                    torch.cuda.empty_cache()
                report = out / f"{arm}_diagnostics.json"
                json_out(report, dict(arm=arm, steps=observations, frozen_features=checks))
                result = out / ("isolated_steps.csv" if arm == "j0" else "features.csv")
                table(result, changes if arm == "j0" else values)
                files.update({f.name: sha256(f) for f in (result, report)})
        require(not any(guard.train.events.values()), "Scope violations")
        json_out(out / "GPU.json", dict(scope=dict(guard.train.events), files=files, fixture_sha256=FIXTURES,
                extra_sha256=args.extra_sha, split="train", part=args.part, checkpoints=WEIGHTS,
                sources={name: sha256(Path(__file__).with_name(name)) for name in
                         ("isolation.py", "extra.py", "history.py", "continuous.py")}))
    print("L1 isolation complete", flush=True)


if __name__ == "__main__":
    main()
