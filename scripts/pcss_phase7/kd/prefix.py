"""B03P transfer format and strict P3 prefix installation for the downstream B03 arm."""
from pathlib import Path
import json
import re

from scripts.pcss_phase7.stages.inputs import BASE
from tools.exp18.common import digest, require, sha256

HOME = BASE/"B03P"
LAYERS = tuple(f"model.{i}." for i in range(17))
FORMAT = "P7_B03P_FUSED_P3_V1"
ARCH = "nano"
PIN_TEACHER = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
PIN_NANO = "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"


def segment(name):
    return name == "formal" or bool(re.fullmatch("resume[0-9]{2}", name))


def state(model):
    return {k: v for k, v in model.state_dict().items() if k.startswith(LAYERS)}


def load(model, path, expected_sha, *, smoke=False):
    import torch
    from scripts.pcss_phase6b.distill.prefix import tree_hash
    path = Path(path)
    require(path.resolve(strict=True) == path and path.is_file() and sha256(path) == expected_sha,
            "Unverified P3 prefix")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(payload["format"] == FORMAT and payload["task"] == "B03P" and payload["seed"] == 42 and
            payload["student"] == ARCH and payload["teacher_size"] in (560, 1120)
            and payload["teacher_sha256"] == PIN_TEACHER and payload["coco_sha256"] == PIN_NANO
            and payload["scope"] == ("SMOKE_ONLY" if smoke else "FINAL")
            and payload["updates"] == (3 if smoke else 2000), "Invalid P3 transfer scope")
    source, target = payload["state_dict"], state(model)
    require(model.model[-1].nc == 7 and set(source) == set(target) and len(target) > 0 and
            tree_hash(target) == payload["source_prefix_sha256"] and tree_hash(source) == payload["prefix_sha256"],
            "P3 graph, COCO initialization or trained tensors changed")
    for k, v in source.items():
        require(v.shape == target[k].shape and v.dtype == target[k].dtype and torch.isfinite(v).all(),
                "P3 shape, dtype or finiteness")

    def protected():
        return tree_hash({k: v for k, v in model.state_dict().items() if not k.startswith(LAYERS)})

    original = protected()
    with torch.no_grad():
        for k, v in source.items():
            target[k].copy_(v)
    require(tree_hash(state(model)) == payload["prefix_sha256"] and protected() == original,
            "P3 transfer escaped the frozen ancestry")
    return dict(prefix_sha256=payload["prefix_sha256"], source_prefix_sha256=payload["source_prefix_sha256"],
                transfer_sha256=expected_sha, teacher_size=payload["teacher_size"], transferred_keys=len(target),
                protected_sha256=original, retained_other_tensors=True, format=FORMAT)


def binding():
    anchor = HOME/"TRANSFER.json"
    require(anchor.resolve(strict=True) == anchor, "B03P transfer directory")
    link = json.loads(anchor.read_bytes())
    require(segment(link["source"]), "Invalid B03P execution")
    root = HOME/link["source"]
    done, path = root/"DONE.json", root/"prefix_final.pt"
    require(done.resolve(strict=True) == done and sha256(done) == link["receipt_sha256"]
            and path.resolve(strict=True) == path and sha256(path) == link["prefix_sha256"],
            "Missing or changed formal B03P transfer")
    doc = json.loads(done.read_bytes())
    claim = json.loads((HOME/"CLAIM.json").read_bytes())
    require(doc["status"] == "FORMAL_COMPLETE" and doc["task"] == claim["task"] == "B03P"
            and doc["policy_sha256"] == claim["policy_sha256"] and doc["gate"] == claim["gate"]
            and doc["TEST"] == doc["VAL"] == 0 and doc["final_update"] == 2000 and doc["resume_exact"]
            and doc["transfer"]["restored_p3_exact"] and not doc["transfer"]["smoke_excluded"]
            and doc["transfer"]["transfer_sha256"] == link["prefix_sha256"], "Missing final B03P evidence")
    return dict(path=str(path), sha256=link["prefix_sha256"])


def install(cfg):
    """Allow the P6 constructor to apply only a completed, charged B03P prefix."""
    from scripts.pcss_phase6b.engine import initialize as factory
    require(cfg["p7_task"] == "B03" and cfg["seed"] == 42 and cfg["recipe"] == "A0" and
            cfg["prefix"] is None and cfg["coco_sha256"] == PIN_NANO, "Only B03 T02-matched student")
    cfg["prefix"] = binding()
    expected = digest(cfg)
    original = factory._build

    def build(arm, config, transfer):
        from unittest.mock import patch
        from scripts.pcss_phase6b.distill import prefix

        def apply(model, path, pin, arch):
            require(arch == "nano" and binding() == dict(path=path, sha256=pin), "P3 payload binding changed")
            return load(model, path, pin)

        require(arm == "j0" and digest(config) == expected, "B03 branch or policy changed")
        with patch.object(prefix, "install_prefix", apply):
            return original(arm, config, transfer)

    factory._build = build
