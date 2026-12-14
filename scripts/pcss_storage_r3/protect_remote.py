"""Read explicit assets only. Reuses the 2026-12-10 identity and SHA-256 checks."""
import base64
from collections import Counter
from datetime import datetime
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import zlib


def guard(event, args):
    if (event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)) or event in {
        "os.remove", "os.rename", "os.mkdir", "os.rmdir", "socket.connect"
    }:
        raise PermissionError("Read-only audit")


def safe_path(name):
    p = Path(name)
    assert p.is_absolute() and p.parts[1] in {"root", "tmp", "usr", "opt"}, name
    assert not set(p.parts).intersection({"..", "dataset", "frozen_val", "损伤训练数据集"}), name
    assert not re.search(r"(?:^|[/_.-])test(?:$|[/_.-])", str(p), re.I), name
    return p


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def stable(v):
    return v.st_dev,v.st_ino,v.st_size,v.st_blocks,v.st_nlink,v.st_mode,v.st_uid,v.st_gid,v.st_mtime_ns,v.st_ctime_ns

def protected_group(name,category):
    p=safe_path(name)
    assert p.resolve(strict=True)==p, str(p)
    v=p.stat()
    assert stat.S_ISDIR(v.st_mode), str(p)
    roots[str(p)]={"category":category,"device":v.st_dev,"inode":v.st_ino,"mode":v.st_mode,"uid":v.st_uid,"gid":v.st_gid}

def read_asset(value,category,expected=None,as_bytes=False,allow_symlink=False,expected_bytes=None):
    path=safe_path(value)
    original=path.lstat()
    real=path.resolve(strict=True)
    safe_path(real)
    assert real==path or allow_symlink, str(path)
    p=str(path)
    if p in assets and not as_bytes:
        row=assets[p]
        assert not expected or row["sha256"]==expected, p
        assert expected_bytes is None or row["bytes"]==expected_bytes, p
        row["categories"]=sorted(set(row["categories"])|{category})
        return None
    flags=os.O_RDONLY|os.O_NOFOLLOW|os.O_NOATIME|os.O_CLOEXEC
    checksum=hashlib.sha256()
    collected=[]
    before=real.lstat()
    with os.fdopen(os.open(real,flags),"rb") as stream:
        assert stat.S_ISREG(before.st_mode) and stable(before)==stable(os.fstat(stream.fileno())),p
        for block in iter(lambda:stream.read(4*2**20),b""):
            checksum.update(block)
            if as_bytes: collected.append(block)
        assert stable(before)==stable(os.fstat(stream.fileno()))==stable(real.lstat()),p
    assert stable(original)==stable(path.lstat()) and path.resolve(strict=True)==real,p
    sha=checksum.hexdigest()
    assert not expected or sha==expected, f"SHA mismatch: {p} {sha}"
    assert expected_bytes is None or expected_bytes==before.st_size,p
    prior=assets.get(p,{}).get("categories",[])
    assets[p]={"sha256":sha,"bytes":before.st_size,"allocated_bytes":before.st_blocks*512,
               "device":before.st_dev,"inode":before.st_ino,"nlink":before.st_nlink,"mtime_ns":before.st_mtime_ns,
               "ctime_ns":before.st_ctime_ns,"uid":before.st_uid,"gid":before.st_gid,"mode":before.st_mode,
               "resolved_path":str(real),"categories":sorted(set(prior)|{category}),
               "link_target":os.readlink(path) if stat.S_ISLNK(original.st_mode) else None}
    return b"".join(collected) if as_bytes else None


def cpu_probe(plan):
    import numpy
    import torch
    source = Path(plan["current"]) / "source"
    sys.path.insert(0, str(source))
    from tools.exp18.checkpoint import state_hash
    from tools.exp18.data import CLASSES

    assert not torch.cuda.is_initialized()
    reports = []
    for row in plan["replay"]:
        arm, epoch = row["arm"], int(row["epoch"])
        owner = source.parent / "formal" / arm
        checkpoint = owner / "checkpoints" / f"E{epoch:03}.pt"
        sidecar = checkpoint.with_suffix(".receipt.json")
        val = owner / "val" / f"validation_{epoch:03}_MASTER_STANDARD.json"
        def read(p):
            return read_asset(p, "phase6b_cpu_bound", assets[str(p)]["sha256"], as_bytes=True)
        receipt = json.loads(read(sidecar))
        bound = json.loads(read(val))
        assert receipt["sha256"] == row["checkpoint_sha256"] == bound["binding"]["checkpoint_sha256"]
        assert bound["evaluation_sha256"] == row["evaluation_sha256"] and bound["binding"]["split"] == "VAL"
        assert bound["binding"]["role"] == "MASTER" and bound["binding"]["prediction_view"] == "one_to_many"
        loaded = torch.load(io.BytesIO(read(checkpoint)), map_location="cpu", weights_only=True)
        assert loaded["schema"] == "PCSS_PHASE5_FULL_CHECKPOINT_V1"
        assert loaded["epoch"] == epoch == receipt["epoch"] and loaded["step"] == receipt["step"]
        assert loaded["role_state_sha256"] == receipt["role_state_sha256"]
        assert tuple(loaded["class_names"][i] for i in range(len(CLASSES))) == CLASSES
        for role, state in (("MASTER", loaded["state"]), ("EMA", loaded["ema"]["state"])):
            assert state_hash(state) == receipt["role_state_sha256"][role]
            assert all(torch.isfinite(t).all() for t in state.values())
        assert receipt["role_state_sha256"]["MASTER"] == row["state_sha256"] == bound["binding"]["evaluation_state_sha256"]
        reports.append(dict(arm=arm, epoch=epoch, tensors=len(loaded["state"]), master=row["state_sha256"],
                            ema=receipt["role_state_sha256"]["EMA"], status="PASS"))
    assert not torch.cuda.is_initialized()
    return reports


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Asset validation requires Python assertions")
    assets, roots = {}, {}
    data = json.loads(zlib.decompress(base64.b64decode(PAYLOAD)))
    tempfile.tempdir = "/tmp"
    sys.addaudithook(guard)
    for p, category in data["roots"].items():
        protected_group(p, category)
    for p, row in data["files"].items():
        read_asset(p, row["category"][0], row["sha256"], expected_bytes=row["bytes"],
                   allow_symlink=row["resolved_path"] != p)
        assert assets[p]["resolved_path"] == row["resolved_path"]
        assets[p]["categories"] = row["category"]
    versions = {dep: importlib.metadata.version(dep) for dep in ("torch", "torchvision", "ultralytics", "numpy", "scipy")}
    assert versions["torch"] == "2.8.0+cu128" and versions["ultralytics"] == "8.4.117"
    models = cpu_probe(data)
    counts = Counter(c for r in assets.values() for c in r["categories"])
    assert counts["p5_failure_packet"] == 42 and counts["p5_protected_checkpoint"] == 14
    summary = dict(status="PASS", files=assets, protected_roots=sorted(roots), protected_roots_stats=roots,
                   cpu_load=models, environment_versions=versions, protected_file_count=len(assets),
                   protected_file_bytes=sum(x["bytes"] for x in assets.values()), category_counts=counts,
                   observed_at=datetime.now().astimezone().isoformat(), protected_endpoint_count=len(data["endpoints"]),
                   snapshot_sha256=digest([assets, roots, models, versions]))
    print(base64.b64encode(zlib.compress(json.dumps(summary).encode(), 3)).decode())
