"""B05. Frozen teacher, deterministic P4 adaptation. Smoke and formal artifacts are disjoint."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ultralytics
from ultralytics.nn.tasks import SegmentationModel, load_checkpoint

from scripts.pcss_phase6b.b05 import probe as data, probe_backbones as nets
from scripts.pcss_phase6b.distill import prefix
from scripts.pcss_phase6b.distill.prefix import require, tree_hash

SEED, BATCH, STEPS, WARMUP = 42, 32, 2000, 100
FORMAL = data.OUTPUT / "b05_distill_formal_01"
DEVICE = torch.device("cuda:0")


def sha(path):
    with path.open("rb") as f:
        return __import__("hashlib").file_digest(f, "sha256").hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True, indent=2)
        f.flush()
        os.fsync(f.fileno())


def save(path, obj):
    with path.open("xb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    return sha(path)


def verified(path, digest):
    require(path == path.resolve(strict=True) and path.is_file() and sha(path) == digest, "Artifact identity")


def resource(stage, step):
    free = shutil.disk_usage(data.OUTPUT).free
    gpu = torch.cuda.mem_get_info(DEVICE)
    obj = dict(stage=stage, update=step, utc=datetime.now(timezone.utc).isoformat(),
               root_free=free, data_free=shutil.disk_usage("/root/autodl-tmp").free,
               cuda_free=gpu[0], cuda_allocated=torch.cuda.memory_allocated(),
               cuda_peak=torch.cuda.max_memory_allocated(), reserved_peak=torch.cuda.max_memory_reserved())
    print(json.dumps(obj), flush=True)
    require(free > 8 * 2**30, "Preserve disk reserve")
    return obj


def configure():
    require(torch.cuda.is_available() and ultralytics.__version__ == "8.4.117", "Pinned CUDA environment")
    torch.cuda.set_device(DEVICE)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_rng():
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), pos, has_gauss, cached),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(x):
    random.setstate(x["python"])
    kind, keys, pos, gauss, cached = x["numpy"]
    np.random.set_state((kind, np.asarray(keys, np.uint32), pos, gauss, cached))
    torch.set_rng_state(x["cpu"])
    torch.cuda.set_rng_state_all(x["cuda"])
    require(tree_hash(get_rng()) == tree_hash(x), "RNG restore")


def schedule(step):
    require(1 <= step <= STEPS, "Schedule bounds")
    if step <= WARMUP:
        return 1e-4 * step / WARMUP
    return 1e-6 + .5 * (1e-4 - 1e-6) * (1 + math.cos(math.pi * (step-WARMUP)/(STEPS-WARMUP)))


def sample_order():
    # Each consecutive block of 668 contains every source. Defer boundary collisions to later in that pass.
    rng = np.random.default_rng(SEED)
    ids = []
    while len(ids) < STEPS * BATCH:
        seq = rng.permutation(668).tolist()
        tail = set(ids[-(len(ids) % BATCH):]) if len(ids) % BATCH else set()
        if tail:
            n = BATCH - len(tail)
            for i in range(n):
                if seq[i] in tail:
                    j = next(j for j in range(n, len(seq)) if seq[j] not in tail)
                    seq[i], seq[j] = seq[j], seq[i]
        require(len(set(seq)) == 668, "Permutation")
        ids.extend(seq)
    plan = np.asarray(ids[:STEPS*BATCH], np.int64).reshape(STEPS, BATCH)
    counts = np.bincount(plan.ravel())
    require(counts.min() == 95 and counts.max() == 96 and all(len(set(x)) == BATCH for x in plan),
            "TRAIN sampling imbalance")
    return torch.from_numpy(plan)


def valid_grid(s):
    rw, rh, x, y = data.letterbox(*s["source_size"])
    i = np.arange(39)
    anchor = i * 16 + 8.
    left = i * 16 + .5
    right = left + 16
    require(np.array_equal(left + 7.5, anchor), "Sampling phase")
    def axis(start, span):
        return ((anchor - 8 >= start) & (anchor + 8 <= start + span)
                & (left >= start + .5) & (right <= start + span - .5))
    return axis(y, rh)[:, None] & axis(x, rw)[None, :]


def align(student):
    # Bilinear evaluation at teacher patch centres, using only fully supported interpolation stencils.
    t = 7.5/16
    z = student[..., :-1] * (1-t) + student[..., 1:] * t
    return z[:, :, :-1, :] * (1-t) + z[:, :, 1:, :] * t


def geometry_test():
    axis = torch.arange(40, dtype=torch.float32) * 16 + .5
    target = torch.arange(39, dtype=torch.float32) * 16 + 8
    x = torch.stack(torch.meshgrid(axis, axis, indexing="ij"))[None]
    y = torch.stack(torch.meshgrid(target, target, indexing="ij"))[None]
    require(torch.equal(align(x), y), "Ramp alignment test")
    data.coordinate_check()


def precompute():
    rows = data.train_only()
    masks = torch.from_numpy(np.stack([valid_grid(s) for s in rows]))
    support = masks.sum((1, 2))
    require(int(support.min()) > 0, "Missing valid geometry")
    images = torch.from_numpy(np.stack([data.image(s) for s in rows]))
    teacher = nets.backbone("dinov2", data.NANO_DIR, data.INPUTS, DEVICE)
    require(not list(teacher.parameters()) and not teacher.training, "Teacher must be constant")
    def frozen():
        return tree_hash(dict(teacher.named_buffers()))
    initial = frozen()
    # 668 x 384 x 39 x 39 in FP32 RAM. No persistent feature cache.
    targets = torch.empty((668, 384, 39, 39), dtype=torch.float32)
    first_check = {}
    with torch.no_grad():
        for i in range(0, 668, 4):
            rgb = pixels(images[i:i+4])
            y = teacher(rgb)
            require(y.shape == (4, 384, 40, 40) and bool(torch.isfinite(y).all()), "Teacher shape or values")
            if i == 0:
                ref = teacher(rgb[:1], explicit_attention=True)
                cosine = float(F.cosine_similarity(ref.flatten(1), y[:1].flatten(1)))
                require(cosine > .9999, "Teacher attention reference")
                first_check = dict(attention_cosine=cosine, attention_abs_max=float((ref-y[:1]).abs().max()))
            patch = y[:, :, :39, :39]
            require(float(patch.norm(dim=1).min()) > 1e-8, "Degenerate teacher")
            targets[i:i+4] = F.normalize(patch, dim=1).cpu()
    require(initial == frozen(), "Teacher changed")
    del teacher
    identities = dict(teacher_frozen=True, teacher_buffers=initial, target_sha256=tree_hash(targets),
                      images_sha256=tree_hash(images), mask_sha256=tree_hash(masks),
                      valid_patch_count=int(support.sum()), min_per_image=int(support.min()),
                      max_per_image=int(support.max()), **first_check)
    return (images, masks, targets), identities


def pixels(images):
    return images.to(DEVICE).permute(0, 3, 1, 2).contiguous().float() / 255


class Student(nn.Module):
    def __init__(self, arch):
        super().__init__()
        seq = nets.backbone(arch, data.NANO_DIR, data.INPUTS, DEVICE)
        self.model = seq.requires_grad_(True).train()
        self.project = nn.Conv2d(nets.CHANNELS[arch], 384, 1, bias=False).to(DEVICE)
        self.train()
        require(all(p.requires_grad for p in self.parameters()) and len(self.model) == 7, "Student trainability")

    def forward(self, x):
        out = self.project(self.model(x))
        require(out.shape == (BATCH, 384, 40, 40), "Student shape")
        return F.normalize(align(out), dim=1, eps=1e-8)

    def transfer(self):
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if prefix.is_prefix(k)}

def make_student(arch):
    student = Student(arch)
    opt = torch.optim.AdamW(student.parameters(), lr=schedule(1), weight_decay=.01,
                            betas=(.9, .999), eps=1e-8, foreach=False, fused=False)
    return student, opt


def bundle(student, opt, identity, step, plan):
    return dict(protocol=identity, update=step, sample_order=plan, student=student.state_dict(),
                optimizer=opt.state_dict(), rng=get_rng(), next_lr=schedule(step+1) if step < STEPS else None)


def verify_state(student, opt, update, bn0):
    state = student.state_dict()
    for k, v in state.items():
        require(bool(v.isfinite().all()), "Non-finite student or BN")
        if k in bn0:
            require(int(v) == bn0[k] + update, "Unexpected BN counter")
        if k.endswith(".running_var"):
            require(float(v.min()) >= 0, "Negative BN variance")
    if update == 0:
        require(len(opt.state) == 0, "Unexpected initial optimizer moments")
        return
    for p in student.parameters():
        entry = opt.state[p]
        require(int(entry["step"]) == update and bool(entry["exp_avg"].isfinite().all())
                and bool(entry["exp_avg_sq"].isfinite().all()), "Invalid AdamW state")


def checkpoint(out, student, opt, identity, step, plan, bn0):
    resource("checkpoint", step)
    verify_state(student, opt, step, bn0)
    state = bundle(student, opt, identity, step, plan)
    content = tree_hash(state)
    path = out / f"state_{step:04d}.pt"
    digest = save(path, state)
    reloaded = torch.load(path, map_location="cpu", weights_only=True)
    require(tree_hash(reloaded) == content, "Checkpoint round trip")
    write(path.with_suffix(".json"), dict(update=step, file_sha256=digest, content_sha256=content,
                                         bytes=path.stat().st_size, identity_sha256=tree_hash(identity)))
    return digest


def resume(path, digest, identity, plan, bn0, update):
    verified(path, digest)
    meta = json.loads(path.with_suffix(".json").read_text())
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(meta["file_sha256"] == digest and meta["content_sha256"] == tree_hash(state)
            and state["protocol"] == identity and state["update"] == update and update < STEPS
            and state["next_lr"] == schedule(update+1) and torch.equal(plan, state["sample_order"]), "Resume binding")
    student, opt = make_student(identity["arch"])
    student.load_state_dict(state["student"], strict=True)
    opt.load_state_dict(state["optimizer"])
    if update:
        verify_state(student, opt, update, bn0)
    restore_rng(state["rng"])
    require(tree_hash(bundle(student, opt, identity, update, plan)) == meta["content_sha256"],
            "Reloaded state, optimizer, BN or RNG differs")
    return student, opt


def step_once(student, opt, step, plan, cache):
    ims, valids, targets = cache
    indices = plan[step-1]
    lr = schedule(step)
    for group in opt.param_groups:
        group["lr"] = lr
    mask = valids.index_select(0, indices).to(DEVICE)
    y = targets.index_select(0, indices).to(DEVICE)
    x = pixels(ims.index_select(0, indices))
    opt.zero_grad(set_to_none=True)
    outputs = student(x)
    costs = 1 - (outputs*y).sum(1)
    mass = mask.sum((1, 2))
    loss = ((costs*mask).sum((1, 2))/mass).mean()
    require(bool(loss.isfinite()) and -.0001 <= float(loss.detach()) <= 2.0001, "Invalid angular cost")
    loss.backward()
    # Measure both branches without clipping or rescaling.
    def norm(m):
        grads = [p.grad for p in m.parameters()]
        require(grads and all(g is not None for g in grads), "Missing gradient")
        val = float(torch.stack([g.detach().norm() for g in grads]).norm())
        require(math.isfinite(val) and val > 0, "Degenerate or invalid gradient")
        return val
    g0, g1 = norm(student.model), norm(student.project)
    opt.step()
    require(all(int(opt.state[p]["step"]) == step for p in student.parameters()), "Skipped step")
    require(bool(torch.stack([v.detach().isfinite().all() for v in student.state_dict().values()]).all()),
            "Nonfinite post-update")
    return dict(update=step, lr=lr, loss=float(loss.detach()), backbone_grad=g0, projection_grad=g1,
                batch_sha256=tree_hash(indices), valid_points=int(mass.sum()))


def transfer(out, student, arch, source_hash, smoke):
    state = student.transfer()
    changed = tree_hash(state)
    require(changed != source_hash, "Student failed to change")
    obj = dict(format="B05_P4_v1", scope="SMOKE_ONLY" if smoke else "FINAL", arch=arch, seed=SEED,
               updates=3 if smoke else STEPS, prefix_sha256=changed, source_prefix_sha256=source_hash,
               state_dict=state, coco_sha256=nets.PINS[arch][1], teacher_sha256=nets.PINS["dinov2"][1])
    file = out / ("smoke_prefix_only.pt" if smoke else "prefix_final.pt")
    digest = save(file, obj)
    path = nets.verified(data.NANO_DIR if arch == "nano" else data.INPUTS, arch)
    source, _ = load_checkpoint(str(path), device="cpu", fuse=False)
    model = SegmentationModel(deepcopy(source.yaml), ch=3, nc=7, verbose=False)
    model.load(source, verbose=False)
    before = tree_hash(model.state_dict())
    if smoke:
        try:
            prefix.install_prefix(model, file, digest, arch)
        except RuntimeError as err:
            require(str(err) == "Unapproved transfer identity" and before == tree_hash(model.state_dict()),
                    "Unexpected smoke isolation failure")
        else:
            raise RuntimeError("Unexpected public acceptance of smoke artifact")
    proof = prefix._install(model, file, digest, arch, smoke=smoke)
    student.eval()
    graph = nn.Sequential(*list(model.model.children())[:7]).to(DEVICE).eval()
    with torch.no_grad():
        x = torch.linspace(0, 1, 3 * 640 * 640, device=DEVICE).view(1, 3, 640, 640)
        a, b = student.model(x), graph(x)
        require(bool(a.isfinite().all()) and torch.equal(a, b), "Restored graph P4 mismatch")
    return dict(**proof, restored_p4_exact=True, smoke_excluded=smoke)


def protocol(arch, inputs, plan, source):
    files = [Path(__file__), Path(prefix.__file__), Path(nets.__file__), Path(data.__file__)]
    return dict(scope="B05_V1_TRAIN", seed=42, arch=arch, n=668, batch=BATCH, updates=STEPS,
                coco=nets.PINS[arch][1], teacher=nets.PINS["dinov2"][1], train_sha256=data.TRAIN_SHA,
                initial=source, learning_rate=1e-4, final_learning_rate=1e-6, warmup=WARMUP,
                scheduler="linear_then_cosine", optimizer="AdamW", wd=.01, betas=[.9, .999], eps=1e-8,
                precision="FP32", train="student.0..6 with BN and temporary bias-free 1x1 projection",
                sampling="668-permutation stream, collision-free B32", order=tree_hash(plan),
                transform="640 RGB letterbox 114, fixed geometry; teacher 560", offset=7.5,
                masks="complete patch and student bilinear stencil, no automatic OSD removal",
                loss="per-image equal mean of 1-cosine on valid patches",
                ultralytics=ultralytics.__version__, torch=str(torch.__version__), numpy=str(np.__version__),
                cv2=str(cv2.__version__), cuda=str(torch.version.cuda), device=torch.cuda.get_device_name(0),
                code={p.name: sha(p) for p in files}, inputs=inputs)

def gates(args):
    out = args.out
    require(out.parent == data.OUTPUT and out == out.resolve(), "Dedicated run root required")
    if args.mode == "smoke":
        require(re.fullmatch("b05_distill_smoke_[a-z0-9_]+", out.name) and not any(
            (args.gate, args.gate_sha, args.resume, args.resume_sha)), "Smoke must be fresh")
        return None, 0
    require(args.gate and args.gate_sha, "Formal execution requires the verified same-arch smoke summary")
    g = args.gate
    verified(g, args.gate_sha)
    require(g.name == "summary.json" and g.parent.parent == data.OUTPUT
            and g.parent.name.startswith("b05_distill_smoke_"), "Unrecognized gate")
    summary = json.loads(g.read_text())
    require(summary["status"] == "SMOKE_PASS" and summary["resume_exact"] and summary["protocol"]["arch"] == args.arch
            and summary["transfer"]["restored_p4_exact"] and summary["transfer"]["smoke_excluded"],
            "Smoke did not qualify")
    if args.mode == "formal":
        require(out == FORMAL and not args.resume and not args.resume_sha, "Single fresh formal experiment")
        return summary, 0
    path = args.resume
    require(path and args.resume_sha and FORMAL.is_dir() and re.fullmatch("b05_distill_resume_[0-9]+", out.name)
            and re.fullmatch("state_[0-9]{4}.pt", path.name) and path.parent.parent == data.OUTPUT
            and (path.parent == FORMAL or re.fullmatch("b05_distill_resume_[0-9]+", path.parent.name)),
            "Expected interrupted formal run")
    verified(path, args.resume_sha)
    step = int(path.stem.split("_")[-1])
    require(step in range(0, STEPS+1, 100), "Checkpoint boundary")
    require((FORMAL/"gate.sha256").read_text().strip() == args.gate_sha, "Gate binding")
    return summary, step


def latest_formal(anchor, out):
    # Resume from the latest verified state only. Never silently repeat a completed pretrain.
    import fcntl
    handle = (FORMAL/"gate.sha256").open("r")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if anchor is not None:
        dirs = [FORMAL] + [p for p in data.OUTPUT.iterdir() if re.fullmatch("b05_distill_resume_[0-9]+", p.name)]
        states = []
        for directory in dirs:
            require(directory.resolve(strict=True) == directory and not (directory/"summary.json").exists(),
                    "Existing completed run or unsafe resume root")
            for meta in directory.glob("state_????.json"):
                pt = meta.with_suffix(".pt")
                require(meta.resolve(strict=True) == meta, "Unsafe checkpoint manifest")
                info = json.loads(meta.read_text())
                verified(pt, info["file_sha256"])
                states.append((info["update"], pt))
        require(states and max(states)[1] == anchor, "Must resume latest complete checkpoint")
    return handle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "formal", "resume"))
    parser.add_argument("--arch", required=True, choices=("nano", "small"))
    for key in ("out", "gate", "resume"):
        parser.add_argument("--" + key, type=Path, required=key=="out")
    parser.add_argument("--gate-sha")
    parser.add_argument("--resume-sha")
    args = parser.parse_args()
    gate, start = gates(args)
    out = args.out
    smoke = args.mode == "smoke"
    maxstep = 3 if smoke else STEPS
    t0 = time.monotonic()
    configure()
    resource("start", start)
    geometry_test()
    out.mkdir(exist_ok=False)
    if args.mode == "formal":
        with (out/"gate.sha256").open("x") as f:
            f.write(args.gate_sha + "\n")
    lock = latest_formal(args.resume, out) if not smoke else None
    plan = sample_order()
    cache, inputs = precompute()
    resource("teacher_complete", start)
    student, opt = make_student(args.arch)
    source = tree_hash(student.transfer())
    bn0 = {k: int(v) for k, v in student.state_dict().items() if k.endswith(".num_batches_tracked")}
    require(bn0, "Student lacks BN")
    ident = protocol(args.arch, inputs, plan, source)
    ident["initialized_student_sha256"] = tree_hash(student.state_dict())
    write(out/"protocol.json", ident)
    if gate:
        require(gate["protocol"] == ident, "Protocol, code, device, initial state or frozen features differ")
    if args.resume:
        del student, opt
        student, opt = resume(args.resume, args.resume_sha, ident, plan, bn0, start)
    elif not smoke:
        checkpoint(out, student, opt, ident, 0, plan, bn0)
    restore_ok = False
    t1 = time.monotonic()
    last_resource = t1
    with (out/"trace.jsonl").open("x") as trace:
        for step in range(start+1, maxstep+1):
            result = step_once(student, opt, step, plan, cache)
            trace.write(json.dumps(result, allow_nan=False) + "\n")
            trace.flush()
            if smoke or step % 20 == 0:
                print(json.dumps(result), flush=True)
            if (step*BATCH)//668 != ((step-1)*BATCH)//668 or time.monotonic()-last_resource >= 55:
                resource("pass_or_timer", step)
                last_resource = time.monotonic()
            if (smoke and step == 2) or (not smoke and step % 100 == 0):
                digest = checkpoint(out, student, opt, ident, step, plan, bn0)
                if smoke:
                    step2_digest = digest
    torch.cuda.synchronize()
    t2 = time.monotonic()
    verify_state(student, opt, maxstep, bn0)
    state_hash = tree_hash(bundle(student, opt, ident, maxstep, plan))
    if smoke:
        del student, opt
        # Perturb all global RNGs before rebuilding the student and optimizer from the step-2 file.
        random.random()
        np.random.random()
        torch.rand(1)
        torch.rand(1, device=DEVICE)
        student, opt = resume(out/"state_0002.pt", step2_digest, ident, plan, bn0, 2)
        replay = step_once(student, opt, 3, plan, cache)
        verify_state(student, opt, 3, bn0)
        require(result == replay and tree_hash(bundle(student, opt, ident, 3, plan)) == state_hash,
                "Step-3 direct and resumed states differ")
        restore_ok = True
        write(out/"resume_check.json", dict(step=3, state_sha256=state_hash, same_update=True,
                                          checkpoint_sha256=step2_digest, rng_perturbation_restored=True))
    proof = transfer(out, student, args.arch, source, smoke)
    stats = resource("complete", maxstep)
    summary = dict(status="SMOKE_PASS" if smoke else "FORMAL_COMPLETE", protocol=ident,
                   start_update=start, final_update=maxstep, resume_exact=restore_ok if smoke else gate["resume_exact"],
                   reexecuted_smoke_updates=int(smoke), formal_starts=int(args.mode=="formal"),
                   formal_identifier=None if smoke else FORMAL.name, state_sha256=state_hash,
                   setup_seconds=t1-t0, update_loop_seconds=t2-t1, total_seconds=time.monotonic()-t0,
                   resources=stats, transfer=proof, trace_sha256=sha(out/"trace.jsonl"),
                   gate_sha256=args.gate_sha, resumed_sha256=args.resume_sha)
    write(out/"summary.json", summary)
    print(summary["status"], sha(out/"summary.json"), flush=True)
    if lock:
        lock.close()


if __name__ == "__main__":
    main()

