"""Install a validated B05 student prefix into a freshly COCO-initialized YOLO26 model."""
from hashlib import sha256
from pathlib import Path

import torch


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def tree_hash(obj):
    """Hash nested tensor state independent of storage IDs, device and serialization details."""
    h = sha256()

    def walk(x):
        h.update((type(x).__name__ + ":").encode())
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            h.update(f"{t.dtype}:{tuple(t.shape)}:".encode())
            h.update(t.numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=repr):
                walk(k)
                walk(x[k])
        elif isinstance(x, (tuple, list)):
            for y in x:
                walk(y)
        else:
            h.update(repr(x).encode())
        h.update(b";")

    walk(obj)
    return h.hexdigest()


def is_prefix(k):
    return k.startswith(tuple(f"model.{i}." for i in range(7)))


def _install(model, path, digest, arch, *, smoke):
    # Kept independent of the training CLI for downstream replay.
    from scripts.pcss_phase6b.b05.probe_backbones import PINS
    path = Path(path)
    require(arch in ("nano", "small") and path.resolve(strict=True) == path and path.is_file(),
            "Unrecognized B05 transfer source")
    with path.open("rb") as f:
        require(sha256(f.read()).hexdigest() == digest, "Student transfer SHA mismatch")
        f.seek(0)
        data = torch.load(f, map_location="cpu", weights_only=True)
    updates = 3 if smoke else 2000
    require(data["format"] == "B05_P4_v1" and data["updates"] == updates
            and data["scope"] == ("SMOKE_ONLY" if smoke else "FINAL") and data["arch"] == arch
            and data["seed"] == 42 and data["coco_sha256"] == PINS[arch][1]
            and data["teacher_sha256"] == PINS["dinov2"][1], "Unapproved transfer identity")
    require(model.model[-1].nc == 7, "Seven-class downstream model required")
    state = model.state_dict()
    before = {k: v for k, v in state.items() if is_prefix(k)}
    after = data["state_dict"]
    require(len(before) > 0 and set(after) == set(before) and tree_hash(before) == data["source_prefix_sha256"]
            and tree_hash(after) == data["prefix_sha256"], "Prefix topology or initial values differ")
    protected = tree_hash({k: v for k, v in state.items() if not is_prefix(k)})
    for k, v in after.items():
        require(v.dtype == before[k].dtype and v.shape == before[k].shape and bool(v.isfinite().all()),
                "Transfer tensor mismatch")
    with torch.no_grad():
        for k, v in after.items():
            before[k].copy_(v)
    final = model.state_dict()
    require(tree_hash({k: v for k, v in final.items() if is_prefix(k)}) == data["prefix_sha256"]
            and tree_hash({k: v for k, v in final.items() if not is_prefix(k)}) == protected,
            "Downstream install escaped model.0 through model.6")
    return dict(prefix_sha256=data["prefix_sha256"], source_prefix_sha256=data["source_prefix_sha256"],
                transfer_sha256=digest, transferred_keys=len(after), retained_other_tensors=True)


def install_prefix(model, path, digest, arch):
    """Install only a completed 2000-step prefix, before attaching optimizer or EMA."""
    return _install(model, path, digest, arch, smoke=False)

