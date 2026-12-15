"""One fused-P3 ViT distillation candidate. No polygon-dependent loss or classification branch."""
from copy import deepcopy
from hashlib import sha256

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import SegmentationModel, load_checkpoint

from scripts.pcss_phase6b.distill import run as old
from scripts.pcss_phase6b.distill.prefix import tree_hash
from tools.exp18.common import require
from . import prefix
from .teacher import VALID, BATCH, BUFFER_SHA, align, teacher, valid_grid


def tensor_hash(value):
    """Byte-identical to P6 tree_hash(Tensor), without a second multi-GiB bytes object."""
    require(value.device.type == "cpu" and value.is_contiguous() and not value.requires_grad, "CPU target buffer")
    result = sha256(f"Tensor:{value.dtype}:{tuple(value.shape)}:".encode())
    result.update(memoryview(value.numpy()).cast("B"))
    result.update(b";")
    return result.hexdigest()


def inspect(network):
    require(len(network) == 17, "P3 requires the full 0..16 ancestry")
    for i, m in enumerate(network):
        expected = {12: [-1, 6], 15: [-1, 4]}.get(i, -1)
        require(m.i == i and m.f == expected, "FPN parents changed")
        if i in (11, 14):
            require(isinstance(m, nn.Upsample) and m.mode == "nearest" and m.scale_factor == 2,
                    "P3 upsampling changed")
    require(network[16].cv2.conv.out_channels == 64, "Expected COCO Nano fused P3")


def p3(network, rgb):
    previous, lateral = rgb, {}
    for i, layer in enumerate(network):
        if layer.f != -1:
            previous = [previous if j == -1 else lateral[j] for j in layer.f]
        previous = layer(previous)
        if i in (4, 6):
            lateral[i] = previous
    require(previous.shape == (len(rgb), 64, 80, 80), "Fused P3 shape")
    return previous


class Student(nn.Module):
    def __init__(self, arch, size):
        super().__init__()
        require(arch == "nano" and size in VALID, "Single authorized P3 architecture")
        source, _ = load_checkpoint(str(old.nets.verified(old.data.NANO_DIR, arch)), device="cpu", fuse=False)
        require(source.model[-1].nc == 80, "COCO student")
        self.size = size
        self.model = nn.Sequential(*list(source.model.children())[:17]).float().to(old.DEVICE)
        inspect(self.model)
        self.model.requires_grad_(True)
        self.project = nn.Conv2d(64, 384, 1, bias=False).to(old.DEVICE)
        self.train()
        require(all(p.requires_grad and p.dtype == torch.float32 for p in self.parameters()), "Student precision")

    def forward(self, x):
        require(x.shape == (32, 3, 640, 640) and x.dtype == torch.float32 and self.training,
                "FP32 B32 input")
        aligned = align(self.project(p3(self.model, x)), self.size)
        return F.normalize(aligned, dim=1, eps=1e-8)

    def transfer(self):
        return {k: v.detach().cpu().clone() for k, v in prefix.state(self).items()}


def precompute(size, plan, *, probe=False):
    """Cache compact teacher targets in RAM. An L1 probe requests only the first batch."""
    rows = old.data.train_only()
    first = plan[0].tolist()
    indices = first if probe else list(range(668))
    selected = [rows[i] for i in indices]
    masks = torch.stack([valid_grid(s, size) for s in selected])
    mass = masks.sum((1, 2))
    require(int(mass.min()) > 0, "No overlap of valid P3 and teacher geometry")
    images = torch.from_numpy(np.stack([old.data.image(s) for s in selected]))
    model = teacher(old.DEVICE)
    n, batch = VALID[size], BATCH[size]
    targets = torch.empty((len(selected), 384, n, n), dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(indices), batch):
            rgb = old.pixels(images[i:i+batch])
            y = model(rgb, size)[:, :, :n, :n]
            require(y.shape == (batch, 384, n, n) and torch.isfinite(y).all() and y.norm(dim=1).min() > 1e-8,
                    "Teacher token failure")
            targets[i:i+batch] = F.normalize(y, dim=1).cpu()
    require(tree_hash(dict(model.named_buffers())) == BUFFER_SHA, "Teacher changed")
    del model
    receipt = dict(teacher_frozen=True, teacher_buffers=BUFFER_SHA, train_images=len(indices),
                   target_sha256=tensor_hash(targets), images_sha256=tensor_hash(images),
                   mask_sha256=tensor_hash(masks), valid_patch_count=int(mass.sum()),
                   min_per_image=int(mass.min()), max_per_image=int(mass.max()), size=size)
    if not probe:
        require(receipt["images_sha256"] == "95aceeae280bd5e2b62ea3c2ebcc6f404a108947b49d662f47c3a76ee106518f",
                "Teacher source population differs from Phase 6")
        if size == 560:
            require(receipt["target_sha256"] == "f9235680137b3c319ecc983f7e55f1f28f7be15c1680131db45062581f6d712d",
                    "560 targets changed from the historical teacher")
    return (images, masks, targets), receipt


def transfer(out, student, source_hash, smoke):
    """Store no projection. Check actual COCO seven-class transfer and real FPN hook equality."""
    state = student.transfer()
    changed = tree_hash(state)
    require(source_hash != changed and not any("project" in k for k in state), "Invalid candidate transfer")
    payload = dict(format=prefix.FORMAT, scope="SMOKE_ONLY" if smoke else "FINAL", task="B03P", seed=42,
                   updates=3 if smoke else 2000, student="nano", teacher_size=student.size, state_dict=state,
                   prefix_sha256=changed, source_prefix_sha256=source_hash, teacher_sha256=prefix.PIN_TEACHER,
                   coco_sha256=prefix.PIN_NANO)
    path = out/("smoke_prefix_only.pt" if smoke else "prefix_final.pt")
    pin = old.save(path, payload)
    original, _ = load_checkpoint(str(old.nets.verified(old.data.NANO_DIR, "nano")), device="cpu", fuse=False)
    graph = SegmentationModel(deepcopy(original.yaml), ch=3, nc=7, verbose=False)
    graph.load(original, verbose=False)
    before = tree_hash(graph.state_dict())
    if smoke:
        try:
            prefix.load(graph, path, pin)
        except ValueError as exc:
            require(str(exc) == "Invalid P3 transfer scope" and before == tree_hash(graph.state_dict()),
                    "Smoke import changed a downstream state")
        else:
            raise RuntimeError("Formal loader accepted a Smoke prefix")
    proof = prefix.load(graph, path, pin, smoke=smoke)
    graph.to(old.DEVICE).eval()
    student.eval()
    seen = []
    hook = graph.model[16].register_forward_hook(lambda _m, _args, out: seen.append(out.detach().clone()))
    try:
        with torch.no_grad():
            x = torch.linspace(0, 1, 3*640*640, device=old.DEVICE).view(1, 3, 640, 640)
            a = p3(student.model, x)
            graph(x)
            require(len(seen) == 1 and torch.isfinite(a).all() and torch.equal(a, seen[0]), "P3 transfer parity")
    finally:
        hook.remove()
    return dict(**proof, restored_p3_exact=True, smoke_excluded=smoke)
